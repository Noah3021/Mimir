"""文件快照存储与恢复：按轮次以原始字节备份工作区文件，支持冲突检测、范围还原与过期淘汰。

设计约束：
- 按原始字节（bytes）备份与原子写回，绝不经文本编解码，保证 GBK / UTF-8-SIG / LF / CRLF 100% 字节级无损还原。
- 同一轮内对同一文件的多次修改只记录该轮开始前的最初状态。
- 本轮未发生文件写入（或仅新建文件）时不创建多余空目录。
- 所有还原目标严格限制在 workspace 内，并拦截符号链接越界逃逸。
"""
from __future__ import annotations

import hashlib
import logging
import os
import shutil
import tempfile
import threading
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from langchain_core.messages import BaseMessage, HumanMessage
from rich.table import Table
from rich.text import Text

logger = logging.getLogger(__name__)

DEFAULT_MAX_FILE_BYTES = 5 * 1024 * 1024
DEFAULT_MAX_TURNS_PER_SESSION = 50
REWIND_REMINDER_KEY = "mimir_rewind_reminder"
RewindScope = Literal["both", "files", "conversation"]

REWIND_SCOPE_CHOICES: tuple[tuple[str, RewindScope], ...] = (
    ("同时回退对话与文件（恢复到该轮发送之前）", "both"),
    ("仅回退文件（保留对话，撤销该轮及之后的文件改动）", "files"),
    ("仅回退对话（保留磁盘文件，对话回到该轮之前）", "conversation"),
)

SHELL_UNDO_WARNING = (
    "注意：通过 run_shell 执行命令产生的文件改动不在快照范围内，"
    "如需彻底还原请使用 git status / git checkout 兜底。"
)


class SnapshotError(Exception):
    """快照存储或还原过程中的通用异常。"""


class SnapshotConflictError(SnapshotError):
    """当前磁盘文件在快照后被外部修改/删除/新建，需用户确认后方可覆盖。"""

    def __init__(self, conflicts: Sequence[ConflictInfo]):
        self.conflicts = list(conflicts)
        paths = ", ".join(c.rel_path for c in self.conflicts)
        super().__init__(f"检测到 {len(self.conflicts)} 个文件在快照后被外部改动：{paths}")


@dataclass(frozen=True)
class SnapshotFileRecord:
    """单个文件在某一轮修改前的原始状态及轮末状态摘要。"""

    rel_path: str
    existed: bool
    blob_name: str = ""
    sha256: str = ""
    size_bytes: int = 0
    after_sha256: str = ""
    created_dir: str = ""


@dataclass(frozen=True)
class TurnCheckpoint:
    """单个对话轮次的检查点索引。"""

    session_id: str
    turn_index: int
    user_preview: str
    before_checkpoint_id: str
    after_checkpoint_id: str
    file_count: int
    used_shell: bool = False
    created_at: str = ""


@dataclass(frozen=True)
class ConflictInfo:
    """文件冲突详情：当前磁盘状态与上次快照轮末状态不一致。"""

    rel_path: str
    reason: str
    expected_sha256: str
    actual_sha256: str


@dataclass(frozen=True)
class PlannedFileAction:
    """回退计划中单个文件的目标还原动作。"""

    rel_path: str
    action: Literal["restore", "delete"]
    existed: bool
    source_turn: int
    blob_path: Path | None = None
    orig_sha256: str = ""
    expected_after_sha256: str = ""
    created_dir: str = ""


@dataclass
class RestorePlan:
    """跨一个或多个轮次的合并文件回退计划。"""

    target_turn: int
    affected_turns: list[int] = field(default_factory=list)
    actions: list[PlannedFileAction] = field(default_factory=list)
    conflicts: list[ConflictInfo] = field(default_factory=list)
    used_shell: bool = False

    @property
    def has_changes(self) -> bool:
        return bool(self.actions)


@dataclass
class RestoreResult:
    """实际执行回退计划后的结果摘要。"""

    restored: list[str] = field(default_factory=list)
    deleted: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    used_shell: bool = False


@dataclass
class RewindOutcome:
    """一次 /rewind 执行完成后的结果汇总。"""

    checkpoint: TurnCheckpoint
    scope: RewindScope
    file_result: RestoreResult | None = None
    used_shell: bool = False
    restored_messages: int = 0


def with_rewind_reminder(message: BaseMessage, info: Mapping[str, Sequence[str]]) -> BaseMessage:
    """在下一条用户消息上记录仅回退文件提醒，不改前序历史以保护提示词缓存。"""
    restored = list(dict.fromkeys(str(p) for p in info.get("restored", ()) if str(p)))
    deleted = list(dict.fromkeys(str(p) for p in info.get("deleted", ()) if str(p)))
    if not restored and not deleted:
        return message
    payload = {"restored": restored, "deleted": deleted}
    return message.model_copy(
        update={"additional_kwargs": {**message.additional_kwargs, REWIND_REMINDER_KEY: payload}},
    )


def rewind_reminder_of(message: BaseMessage) -> dict[str, list[str]] | None:
    if not isinstance(message, HumanMessage):
        return None
    val = (message.additional_kwargs or {}).get(REWIND_REMINDER_KEY)
    if not isinstance(val, dict):
        return None
    restored = [str(p) for p in (val.get("restored") or ()) if str(p)]
    deleted = [str(p) for p in (val.get("deleted") or ()) if str(p)]
    if not restored and not deleted:
        return None
    return {"restored": restored, "deleted": deleted}


def render_rewind_reminder(info: Mapping[str, Sequence[str]]) -> str:
    parts: list[str] = []
    restored = list(info.get("restored") or ())
    deleted = list(info.get("deleted") or ())
    if restored:
        parts.append("已还原文件：" + "、".join(restored))
    if deleted:
        parts.append("已删除新建文件：" + "、".join(deleted))
    detail = "；".join(parts)
    text = (
        f"用户已撤销工作区文件修改（{detail}）。"
        "这些文件的磁盘内容已回退到更早版本，你之前记忆中的文件内容可能已过时；"
        "继续修改或引用这些文件前请先重新调用 read_file 确认最新内容。"
    )
    return f"<system-reminder>\n{text}\n</system-reminder>"


def _prepend_reminder(text: str, content: Any) -> Any:
    if isinstance(content, str):
        return f"{text}\n\n{content}"
    return [{"type": "text", "text": text}, *(content or [])]


def inject_rewind_reminders(history: Sequence[BaseMessage]) -> list[BaseMessage]:
    """返回发送用副本：把用户消息上固化的文件撤销提醒渲染为 <system-reminder> 并移除内部字段。"""
    out: list[BaseMessage] = []
    for message in history:
        info = rewind_reminder_of(message)
        if info is not None:
            kwargs = {k: v for k, v in message.additional_kwargs.items() if k != REWIND_REMINDER_KEY}
            message = message.model_copy(
                update={
                    "content": _prepend_reminder(render_rewind_reminder(info), message.content),
                    "additional_kwargs": kwargs,
                },
            )
        out.append(message)
    return out


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def _validate_session_id(session_id: str) -> str:
    sid = session_id.strip()
    if not sid or "/" in sid or "\\" in sid or ".." in sid or sid in (".", ".."):
        raise SnapshotError(f"非法的会话 ID：{session_id!r}")
    return sid


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    """原子写出原始字节，保留已有文件权限位，绝不经文本编解码。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    existed = path.is_file()
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        if existed:
            try:
                shutil.copymode(path, tmp_path)
            except OSError:
                pass
        try:
            os.replace(tmp_path, path)
        except PermissionError as e:
            raise PermissionError(f"无法还原 {path}：文件可能被其他程序占用（{e}）") from e
    finally:
        tmp_path.unlink(missing_ok=True)


def _ensure_safe_target(workspace_root: Path, rel_path: str) -> Path | None:
    """把相对 POSIX 路径映射为工作区内安全绝对路径；若越界或经符号链接逃逸则返回 None。"""
    rel = Path(rel_path)
    if rel.is_absolute() or ".." in rel.parts:
        return None
    candidate = workspace_root / rel
    # 逐级检查已有路径段是否为符号链接（防止通过符号链接写/删工作区外文件）
    cur = workspace_root
    for part in rel.parts:
        cur = cur / part
        if cur.is_symlink():
            return None
        if cur.exists():
            try:
                resolved = cur.resolve()
            except OSError:
                return None
            if not resolved.is_relative_to(workspace_root):
                return None
    try:
        resolved_final = candidate.resolve()
    except OSError:
        return None
    if not resolved_final.is_relative_to(workspace_root):
        return None
    return candidate


def _first_missing_parent_rel(workspace_root: Path, target_path: Path) -> str:
    """找出写入新建文件前尚不存在的最顶层父目录（相对 workspace_root），全部存在时返回空串。"""
    try:
        rel = target_path.relative_to(workspace_root)
    except ValueError:
        return ""
    cur = workspace_root
    for part in rel.parts[:-1]:
        cur = cur / part
        if not cur.exists():
            return cur.relative_to(workspace_root).as_posix()
    return ""


def _cleanup_empty_dirs(workspace_root: Path, deleted_file: Path, created_dir_rel: str) -> None:
    """安全清理本轮新建且删除文件后变空的父目录，绝不删除非空目录或 workspace 自身。"""
    if not created_dir_rel:
        return
    stop_dir = _ensure_safe_target(workspace_root, created_dir_rel)
    if stop_dir is None:
        return
    cur = deleted_file.parent
    while cur != workspace_root and cur.is_relative_to(workspace_root):
        if cur.is_symlink() or not cur.is_dir():
            break
        try:
            next(cur.iterdir())
            break  # 非空，停止向上清理
        except StopIteration:
            pass
        except OSError:
            break
        try:
            cur.rmdir()
        except OSError:
            break
        if cur == stop_dir:
            break
        cur = cur.parent


class TurnSnapshotRecorder:
    """单轮文件快照记录器：写入前捕获原始字节，同一轮同一文件只记首次，轮末汇总最终哈希。"""

    def __init__(
        self,
        store: SnapshotStore,
        session_id: str,
        turn_index: int,
        workspace: Path,
        *,
        enabled: bool = True,
        max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
    ):
        self.store = store
        self.session_id = _validate_session_id(session_id)
        self.turn_index = turn_index
        self.workspace = workspace.resolve()
        self.enabled = enabled
        self.max_file_bytes = max_file_bytes
        self._lock = threading.Lock()
        self._records: dict[str, SnapshotFileRecord] = {}
        self._blob_seq = 0
        self._warnings: list[str] = []
        self._used_shell = False

    @property
    def turn_dir(self) -> Path:
        return self.store.turn_dir(self.session_id, self.turn_index)

    @property
    def warnings(self) -> list[str]:
        with self._lock:
            return list(self._warnings)

    @property
    def used_shell(self) -> bool:
        with self._lock:
            return self._used_shell

    def mark_shell_used(self) -> None:
        with self._lock:
            self._used_shell = True

    def capture(self, path: Path | str) -> SnapshotFileRecord | None:
        """在真正写入磁盘前调用，记录该文件在本轮首次修改前的原始状态。"""
        if not self.enabled:
            return None
        raw_path = Path(path)
        try:
            resolved = raw_path.resolve()
        except OSError as e:
            logger.warning("快照解析路径失败，已跳过 %s：%s", path, e)
            return None
        if not resolved.is_relative_to(self.workspace):
            return None
        rel_path = resolved.relative_to(self.workspace).as_posix()
        if not rel_path or rel_path == ".":
            return None

        with self._lock:
            if rel_path in self._records:
                return self._records[rel_path]
            if resolved.is_file():
                try:
                    size = resolved.stat().st_size
                except OSError as e:
                    msg = f"无法读取文件元数据，跳过快照 {rel_path}：{e}"
                    logger.warning("%s", msg)
                    self._warnings.append(msg)
                    return None
                if size > self.max_file_bytes:
                    msg = f"文件 {rel_path} 过大（{size} 字节，上限 {self.max_file_bytes} 字节），已跳过快照"
                    logger.warning("%s", msg)
                    self._warnings.append(msg)
                    return None
                try:
                    data = resolved.read_bytes()
                except OSError as e:
                    msg = f"无法读取原文件内容，跳过快照 {rel_path}：{e}"
                    logger.warning("%s", msg)
                    self._warnings.append(msg)
                    return None
                digest = sha256_bytes(data)
                self._blob_seq += 1
                blob_name = f"{self._blob_seq:04d}_{digest[:12]}.blob"
                target_dir = self.turn_dir
                target_dir.mkdir(parents=True, exist_ok=True)
                _atomic_write_bytes(target_dir / blob_name, data)
                rec = SnapshotFileRecord(
                    rel_path=rel_path,
                    existed=True,
                    blob_name=blob_name,
                    sha256=digest,
                    size_bytes=len(data),
                )
            else:
                created_dir = _first_missing_parent_rel(self.workspace, resolved)
                rec = SnapshotFileRecord(
                    rel_path=rel_path,
                    existed=False,
                    created_dir=created_dir,
                )
            self._records[rel_path] = rec
            return rec

    def has_files(self) -> bool:
        with self._lock:
            return bool(self._records)

    def finalize(self) -> list[SnapshotFileRecord]:
        """轮末扫描本轮已捕获的文件，补充轮末 sha256 供后续冲突检测，并返回最终记录列表。"""
        with self._lock:
            finalized: list[SnapshotFileRecord] = []
            for rel_path, rec in self._records.items():
                disk_path = _ensure_safe_target(self.workspace, rel_path)
                after_digest = ""
                if disk_path is not None and disk_path.is_file():
                    try:
                        after_digest = sha256_file(disk_path)
                    except OSError:
                        after_digest = ""
                updated = SnapshotFileRecord(
                    rel_path=rec.rel_path,
                    existed=rec.existed,
                    blob_name=rec.blob_name,
                    sha256=rec.sha256,
                    size_bytes=rec.size_bytes,
                    after_sha256=after_digest,
                    created_dir=rec.created_dir,
                )
                self._records[rel_path] = updated
                finalized.append(updated)
            return finalized


class SnapshotStore:
    """磁盘快照存储与还原引擎（受 MIMIR_HOME / snapshots_dir 隔离）。"""

    def __init__(
        self,
        root: Path,
        *,
        enabled: bool = True,
        max_turns_per_session: int = DEFAULT_MAX_TURNS_PER_SESSION,
        max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
    ):
        self.root = root.resolve()
        self.enabled = enabled
        self.max_turns_per_session = max(1, int(max_turns_per_session))
        self.max_file_bytes = max(1, int(max_file_bytes))

    def session_dir(self, session_id: str) -> Path:
        sid = _validate_session_id(session_id)
        p = (self.root / sid).resolve()
        if not p.is_relative_to(self.root):
            raise SnapshotError(f"快照会话目录越界：{session_id!r}")
        return p

    def turn_dir(self, session_id: str, turn_index: int) -> Path:
        if turn_index < 0:
            raise SnapshotError(f"非法的轮次序号：{turn_index}")
        sdir = self.session_dir(session_id)
        p = (sdir / f"{turn_index:04d}").resolve()
        if not p.is_relative_to(sdir):
            raise SnapshotError(f"快照轮次目录越界：{turn_index}")
        return p

    def blob_path(self, session_id: str, turn_index: int, blob_name: str) -> Path:
        if not blob_name or "/" in blob_name or "\\" in blob_name or ".." in blob_name:
            raise SnapshotError(f"非法的快照文件名：{blob_name!r}")
        tdir = self.turn_dir(session_id, turn_index)
        p = (tdir / blob_name).resolve()
        if not p.is_relative_to(tdir):
            raise SnapshotError(f"快照文件路径越界：{blob_name!r}")
        return p

    def new_recorder(self, session_id: str, turn_index: int, workspace: Path) -> TurnSnapshotRecorder:
        return TurnSnapshotRecorder(
            self,
            session_id,
            turn_index,
            workspace,
            enabled=self.enabled,
            max_file_bytes=self.max_file_bytes,
        )

    def build_restore_plan(
        self,
        session_id: str,
        workspace: Path,
        records_by_turn: Sequence[tuple[int, Sequence[SnapshotFileRecord]]],
        *,
        target_turn: int | None = None,
        used_shell: bool = False,
    ) -> RestorePlan:
        """合并 [target_turn..latest] 范围内的多轮快照记录，生成还原动作与冲突清单。

        - 每个文件的还原目标取范围内最早一轮的原始状态（existed=True 还原原字节，existed=False 删除）。
        - 每个文件的冲突检测以范围内最晚一轮记录的 after_sha256 为基准对比当前磁盘态。
        """
        workspace_root = workspace.resolve()
        ordered = sorted(records_by_turn, key=lambda item: item[0])
        if target_turn is None:
            target_turn = ordered[0][0] if ordered else 0
        affected_turns = [t for t, _ in ordered]

        earliest: dict[str, tuple[int, SnapshotFileRecord]] = {}
        latest: dict[str, tuple[int, SnapshotFileRecord]] = {}
        for turn_idx, recs in ordered:
            for rec in recs:
                if rec.rel_path not in earliest:
                    earliest[rec.rel_path] = (turn_idx, rec)
                latest[rec.rel_path] = (turn_idx, rec)

        actions: list[PlannedFileAction] = []
        conflicts: list[ConflictInfo] = []

        for rel_path in sorted(earliest):
            first_turn, first_rec = earliest[rel_path]
            _, last_rec = latest[rel_path]
            action_kind: Literal["restore", "delete"] = "restore" if first_rec.existed else "delete"
            bpath = (
                self.blob_path(session_id, first_turn, first_rec.blob_name)
                if first_rec.existed and first_rec.blob_name
                else None
            )
            actions.append(
                PlannedFileAction(
                    rel_path=rel_path,
                    action=action_kind,
                    existed=first_rec.existed,
                    source_turn=first_turn,
                    blob_path=bpath,
                    orig_sha256=first_rec.sha256,
                    expected_after_sha256=last_rec.after_sha256,
                    created_dir=first_rec.created_dir,
                )
            )

            # 冲突检测：仅当 last_rec 记录了预期轮末哈希（或原本就不应存在）时对比当前磁盘态
            target_path = _ensure_safe_target(workspace_root, rel_path)
            if target_path is None:
                conflicts.append(
                    ConflictInfo(
                        rel_path=rel_path,
                        reason="路径越界或存在指向工作区外的符号链接",
                        expected_sha256=last_rec.after_sha256,
                        actual_sha256="",
                    )
                )
                continue
            disk_exists = target_path.is_file()
            disk_sha = ""
            if disk_exists:
                try:
                    disk_sha = sha256_file(target_path)
                except OSError:
                    disk_sha = ""
            if last_rec.after_sha256:
                if not disk_exists:
                    conflicts.append(
                        ConflictInfo(
                            rel_path=rel_path,
                            reason="文件在快照后已被外部删除",
                            expected_sha256=last_rec.after_sha256,
                            actual_sha256="",
                        )
                    )
                elif disk_sha != last_rec.after_sha256:
                    conflicts.append(
                        ConflictInfo(
                            rel_path=rel_path,
                            reason="文件内容在快照后被外部修改",
                            expected_sha256=last_rec.after_sha256,
                            actual_sha256=disk_sha,
                        )
                    )

        return RestorePlan(
            target_turn=target_turn,
            affected_turns=affected_turns,
            actions=actions,
            conflicts=conflicts,
            used_shell=used_shell,
        )

    def apply_restore_plan(
        self,
        workspace: Path,
        plan: RestorePlan,
        *,
        allow_conflicts: bool = False,
    ) -> RestoreResult:
        """执行回退计划：原始字节原子写回或删除新建文件。"""
        if plan.conflicts and not allow_conflicts:
            raise SnapshotConflictError(plan.conflicts)

        workspace_root = workspace.resolve()
        result = RestoreResult(used_shell=plan.used_shell)

        for item in plan.actions:
            target = _ensure_safe_target(workspace_root, item.rel_path)
            if target is None:
                result.skipped.append(item.rel_path)
                result.warnings.append(f"跳过不安全路径（越界或符号链接）：{item.rel_path}")
                continue

            if item.action == "restore":
                if item.blob_path is None or not item.blob_path.is_file():
                    result.skipped.append(item.rel_path)
                    result.warnings.append(f"快照文件缺失，无法还原：{item.rel_path}")
                    continue
                try:
                    raw = item.blob_path.read_bytes()
                except OSError as e:
                    result.skipped.append(item.rel_path)
                    result.warnings.append(f"读取快照失败，跳过 {item.rel_path}：{e}")
                    continue
                if item.orig_sha256 and sha256_bytes(raw) != item.orig_sha256:
                    result.skipped.append(item.rel_path)
                    result.warnings.append(f"快照校验和不匹配，已跳过以防损坏：{item.rel_path}")
                    continue
                try:
                    _atomic_write_bytes(target, raw)
                except OSError as e:
                    result.skipped.append(item.rel_path)
                    result.warnings.append(f"还原失败，跳过 {item.rel_path}：{e}")
                    continue
                result.restored.append(item.rel_path)
            else:
                if target.is_symlink():
                    result.skipped.append(item.rel_path)
                    result.warnings.append(f"跳过符号链接，不执行删除：{item.rel_path}")
                    continue
                if target.is_file():
                    try:
                        target.unlink()
                    except OSError as e:
                        result.skipped.append(item.rel_path)
                        result.warnings.append(f"删除失败，跳过 {item.rel_path}：{e}")
                        continue
                    _cleanup_empty_dirs(workspace_root, target, item.created_dir)
                    result.deleted.append(item.rel_path)
                else:
                    # 已被外部提前删除：尝试清理可能遗留的空目录，不报错
                    _cleanup_empty_dirs(workspace_root, target, item.created_dir)
                    result.deleted.append(item.rel_path)

        return result

    def delete_turn(self, session_id: str, turn_index: int) -> None:
        """删除单个轮次的磁盘快照目录；若会话目录变空则一并清理。"""
        tdir = self.turn_dir(session_id, turn_index)
        if tdir.is_dir():
            shutil.rmtree(tdir, ignore_errors=True)
        sdir = self.session_dir(session_id)
        if sdir.is_dir():
            try:
                next(sdir.iterdir())
            except StopIteration:
                sdir.rmdir()
            except OSError:
                pass

    def delete_turns(self, session_id: str, turn_indices: Iterable[int]) -> None:
        for idx in turn_indices:
            self.delete_turn(session_id, idx)

    def delete_session(self, session_id: str) -> None:
        """级联删除整个会话的磁盘快照目录。"""
        sdir = self.session_dir(session_id)
        if sdir.is_dir():
            shutil.rmtree(sdir, ignore_errors=True)

    def compute_evicted_turns(self, file_turn_indices: Sequence[int]) -> list[int]:
        """按 max_turns_per_session 计算需要淘汰的最旧含文件轮次列表。"""
        ordered = sorted(set(file_turn_indices))
        excess = len(ordered) - self.max_turns_per_session
        if excess <= 0:
            return []
        return ordered[:excess]


# ====================== CLI / 交互渲染辅助 ======================
def parse_rewind_scope(token: str) -> RewindScope | None:
    low = token.strip().lower()
    if low in ("both", "all", "全部", "双回退", "1"):
        return "both"
    if low in ("files", "file", "文件", "2"):
        return "files"
    if low in ("conversation", "conv", "chat", "对话", "3"):
        return "conversation"
    return None


def _short_preview(text: str, limit: int = 40) -> str:
    clean = " ".join(text.split())
    return clean if len(clean) <= limit else clean[: limit - 1] + "…"


def _short_time(created_at: str) -> str:
    parts = created_at.strip().split()
    return parts[1] if len(parts) >= 2 else (created_at.strip() or "-")


def format_turn_option(cp: TurnCheckpoint) -> str:
    files_part = f"改动 {cp.file_count} 个文件" if cp.file_count else "无文件改动"
    shell_part = " · 含 Shell" if cp.used_shell else ""
    return f"#{cp.turn_index} · {_short_time(cp.created_at)} · {_short_preview(cp.user_preview, 40)} · {files_part}{shell_part}"  # noqa: E501


def render_turns_table(turns: Sequence[TurnCheckpoint]) -> Table:
    table = Table(title="可回退轮次", title_justify="left")
    for col in ("#", "时间", "用户输入", "文件改动"):
        table.add_column(col)
    for cp in turns:
        files_part = f"{cp.file_count} 个文件" if cp.file_count else "无"
        if cp.used_shell:
            files_part += "（含 Shell）"
        table.add_row(str(cp.turn_index), cp.created_at or "-", _short_preview(cp.user_preview, 40), files_part)
    return table


def render_conflicts_lines(conflicts: Sequence[ConflictInfo]) -> list[str]:
    return [f"  - {c.rel_path}：{c.reason}" for c in conflicts]


def render_restore_summary(result: RestoreResult, *, header: str) -> Text:
    out = Text()
    out.append(header, style="green")
    for path in result.restored:
        out.append(f"\n  ↺ 已还原：{path}", style="cyan")
    for path in result.deleted:
        out.append(f"\n  ✕ 已删除新建文件：{path}", style="yellow")
    for path in result.skipped:
        out.append(f"\n  ! 已跳过：{path}", style="red")
    for warning in result.warnings:
        out.append(f"\n  ⚠ {warning}", style="yellow")
    if result.used_shell:
        out.append(f"\n{SHELL_UNDO_WARNING}", style="bold yellow")
    return out
