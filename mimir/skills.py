"""Skills 技能包：多目录发现、保缓存轻量目录快照与 load_skill 按需加载工具。"""
from __future__ import annotations

import logging
import os
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from langchain_core.tools import BaseTool, tool

from .config import SkillsConfig
from .frontmatter import parse_frontmatter
from .tools._common import ToolResult, fail, set_meta

logger = logging.getLogger(__name__)

SkillSource = Literal["user_agents", "user", "project_agents", "project", "extra"]

SKILL_NAME_PATTERN = re.compile(r"^[a-z0-9_-]+$")
CATALOG_DESC_MAX_CHARS = 300
AUX_FILES_LIMIT = 50
_SKIP_WALK_DIRS = frozenset({".git", "__pycache__", ".venv", "node_modules"})

SKILL_SOURCE_LABELS: dict[SkillSource, str] = {
    "user_agents": "用户通用 (.agents)",
    "user": "用户 (.mimir)",
    "project_agents": "项目通用 (.agents)",
    "project": "项目 (.mimir)",
    "extra": "扩展目录",
}


def user_home() -> Path:
    """返回当前用户主目录（用于扫描 ~/.agents/skills；测试可通过 monkeypatch 隔离）。"""
    return Path.home().resolve()


@dataclass(frozen=True)
class SkillSpec:
    name: str
    description: str
    body: str
    root_dir: Path
    skill_file: Path
    source: SkillSource
    user_invocable: bool = True
    auto_invocable: bool = True
    agent: str | None = None
    model: str | None = None
    argument_hint: str = ""


@dataclass
class SkillRegistry:
    skills: dict[str, SkillSpec] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    overridden: list[tuple[str, Path, Path]] = field(default_factory=list)
    disabled: list[tuple[str, Path]] = field(default_factory=list)
    enabled: bool = True

    @property
    def read_dirs(self) -> tuple[Path, ...]:
        """所有已启用技能的根目录，供文件与搜索工具只读放行。"""
        return tuple(dict.fromkeys(spec.root_dir for spec in self.skills.values()))

    def auto_invocable_skills(self) -> list[SkillSpec]:
        return [spec for spec in self.skills.values() if spec.auto_invocable]

    def user_invocable_skills(self) -> list[SkillSpec]:
        return [spec for spec in self.skills.values() if spec.user_invocable]


def _read_bool(metadata: dict[str, Any], keys: Sequence[str], default: bool) -> bool:
    for key in keys:
        if key in metadata:
            val = metadata[key]
            if not isinstance(val, bool):
                raise ValueError(f"{key} 必须为布尔值（true / false）")
            return val
    return default


def _parse_skill(
    metadata: dict[str, Any],
    body: str,
    *,
    default_name: str,
    root_dir: Path,
    skill_file: Path,
    source: SkillSource,
) -> SkillSpec:
    raw_name = metadata.get("name")
    if raw_name is None:
        name = default_name.strip().lower()
    elif isinstance(raw_name, str) and raw_name.strip():
        name = raw_name.strip().lower()
    else:
        raise ValueError("name 必须是非空字符串")
    if not SKILL_NAME_PATTERN.fullmatch(name):
        raise ValueError(f"技能名 {name!r} 无效，仅允许小写字母、数字、-、_")

    raw_desc = metadata.get("description")
    if not isinstance(raw_desc, str) or not raw_desc.strip():
        raise ValueError("description 必须是非空字符串")
    description = " ".join(raw_desc.split())

    body_text = body.strip()
    if not body_text:
        raise ValueError("SKILL.md 正文不能为空")

    user_invocable = _read_bool(metadata, ("user_invocable", "user-invocable"), True)
    if "auto_invocable" in metadata or "auto-invocable" in metadata:
        auto_invocable = _read_bool(metadata, ("auto_invocable", "auto-invocable"), True)
    elif "disable-model-invocation" in metadata or "disable_model_invocation" in metadata:
        auto_invocable = not _read_bool(metadata, ("disable-model-invocation", "disable_model_invocation"), False)
    else:
        auto_invocable = True

    raw_agent = metadata.get("agent")
    if raw_agent is None or raw_agent == "":
        agent = None
    elif isinstance(raw_agent, str) and raw_agent.strip():
        agent = raw_agent.strip()
    else:
        raise ValueError("agent 必须是非空角色名")

    raw_model = metadata.get("model")
    if raw_model is None or raw_model == "":
        model = None
    elif isinstance(raw_model, str) and raw_model.strip():
        model = raw_model.strip()
    else:
        raise ValueError("model 必须是非空模型名")

    raw_hint = metadata.get("argument_hint") if "argument_hint" in metadata else metadata.get("argument-hint")
    if raw_hint is None:
        argument_hint = ""
    elif isinstance(raw_hint, str):
        argument_hint = raw_hint.strip()
    else:
        raise ValueError("argument_hint 必须是字符串")

    return SkillSpec(
        name=name,
        description=description,
        body=body_text,
        root_dir=root_dir.resolve(),
        skill_file=skill_file.resolve(),
        source=source,
        user_invocable=user_invocable,
        auto_invocable=auto_invocable,
        agent=agent,
        model=model,
        argument_hint=argument_hint,
    )


def load_skills(
    workspace: Path,
    home: Path,
    config: SkillsConfig | None = None,
    *,
    user_root: Path | None = None,
) -> SkillRegistry:
    """按 5 层优先级扫描技能目录并合并：

    ~/.agents/skills < ~/.mimir/skills < <workspace>/.agents/skills
    < <workspace>/.mimir/skills < skills.extra_dirs。
    """
    cfg = config or SkillsConfig()
    if not cfg.enabled:
        return SkillRegistry(enabled=False)

    u_home = (user_root.expanduser().resolve() if user_root is not None else user_home())
    scan_roots: list[tuple[Path, SkillSource]] = []
    if cfg.compat_agents_dir:
        scan_roots.append((u_home / ".agents" / "skills", "user_agents"))
    scan_roots.append((home / "skills", "user"))
    if cfg.compat_agents_dir:
        scan_roots.append((workspace / ".agents" / "skills", "project_agents"))
    scan_roots.append((workspace / ".mimir" / "skills", "project"))
    for extra in cfg.extra_dirs:
        scan_roots.append((extra, "extra"))

    discovered: dict[str, SkillSpec] = {}
    warnings: list[str] = []
    overridden: list[tuple[str, Path, Path]] = []

    for scan_dir, source in scan_roots:
        if not scan_dir.is_dir():
            continue
        try:
            entries = sorted(scan_dir.iterdir(), key=lambda p: p.name.lower())
        except OSError as e:
            warning = f"扫描技能目录 {scan_dir.as_posix()} 失败：{e}"
            warnings.append(warning)
            logger.warning("%s", warning)
            continue
        for entry in entries:
            if not entry.is_dir():
                continue
            skill_file = entry / "SKILL.md"
            if not skill_file.is_file():
                continue
            try:
                metadata, body = parse_frontmatter(skill_file.read_text(encoding="utf-8"))
                spec = _parse_skill(
                    metadata, body,
                    default_name=entry.name,
                    root_dir=entry,
                    skill_file=skill_file,
                    source=source,
                )
            except (OSError, UnicodeError, ValueError) as e:
                warning = f"加载技能 {skill_file.as_posix()} 失败：{e}"
                warnings.append(warning)
                logger.warning("%s", warning)
                continue
            prev = discovered.get(spec.name)
            if prev is not None and prev.skill_file != spec.skill_file:
                overridden.append((spec.name, prev.skill_file, spec.skill_file))
            discovered[spec.name] = spec

    disabled_names = {name.strip().lower() for name in cfg.disabled}
    active: dict[str, SkillSpec] = {}
    disabled: list[tuple[str, Path]] = []
    for name in sorted(discovered):
        spec = discovered[name]
        if name in disabled_names:
            disabled.append((name, spec.skill_file))
        else:
            active[name] = spec

    return SkillRegistry(
        skills=active,
        warnings=warnings,
        overridden=overridden,
        disabled=disabled,
        enabled=True,
    )


def _truncate_desc(text: str, limit: int = CATALOG_DESC_MAX_CHARS) -> str:
    if len(text) <= limit:
        return text
    return text[: max(limit - 1, 1)].rstrip() + "…"


def render_skills_catalog(skills: Sequence[SkillSpec]) -> str:
    """把 auto_invocable 技能渲染为紧凑目录，用于首轮 <project-context> 快照。"""
    items = [spec for spec in skills if spec.auto_invocable]
    if not items:
        return ""
    lines = [
        "## 可用技能（Skills）",
        "当用户任务匹配某个技能时，先调用 `load_skill` 工具读取其完整 `SKILL.md` 指引再行动。",
        "",
    ]
    for spec in items:
        lines.append(f"- `{spec.name}`：{_truncate_desc(spec.description)}")
    return "\n".join(lines)


def list_skill_aux_files(
    root_dir: Path,
    skill_file: Path,
    *,
    limit: int = AUX_FILES_LIMIT,
) -> tuple[list[str], int]:
    """列出技能目录下的附属文件相对路径（POSIX 风格），最多返回 limit 项。"""
    root = root_dir.resolve()
    skip_file = skill_file.resolve()
    rel_files: list[str] = []
    try:
        for current, dirs, files in os.walk(root):
            dirs[:] = sorted(d for d in dirs if d not in _SKIP_WALK_DIRS)
            cur_path = Path(current)
            for fname in sorted(files):
                fpath = (cur_path / fname).resolve()
                if fpath == skip_file:
                    continue
                if not fpath.is_relative_to(root):
                    continue
                rel_files.append(fpath.relative_to(root).as_posix())
    except OSError as e:
        logger.warning("枚举技能附属文件 %s 失败：%s", root, e)
    rel_files.sort()
    total = len(rel_files)
    return rel_files[:limit], total


def format_skill_content(spec: SkillSpec, *, body_override: str | None = None) -> str:
    """格式化技能正文、技能根目录及附属文件清单，供 load_skill 与斜杠调用共用。"""
    aux_files, total = list_skill_aux_files(spec.root_dir, spec.skill_file)
    header = [
        f"[skill: {spec.name}]",
        f"技能目录：{spec.root_dir.as_posix()}",
        f"说明：{spec.description}",
    ]
    if aux_files:
        header.append("附属文件（位于技能目录内，可用 read_file / list_directory / glob / grep 只读访问）：")
        for rel in aux_files:
            header.append(f"- {rel}")
        if total > len(aux_files):
            header.append(f"…（共 {total} 个附属文件，仅显示前 {len(aux_files)} 项）")
    else:
        header.append("附属文件：无")
    body = spec.body if body_override is None else body_override
    return "\n".join(header) + "\n\n" + body


def build_skill_tools(registry: SkillRegistry) -> list[BaseTool]:
    """构建只读工具 load_skill；无可用技能时也保持 Schema 恒定。"""

    @tool
    def load_skill(name: str) -> str | ToolResult:
        """按名称读取已安装技能（Skill）的完整 SKILL.md 指引、技能根目录路径与附属文件清单。"""
        key = (name or "").strip().lower()
        if not registry.enabled:
            return fail("Skills 功能当前已禁用。")
        if not registry.skills:
            return fail("当前没有可用的技能。")
        if not key:
            return fail(f"请提供技能名。当前可用技能：{', '.join(registry.skills)}")
        spec = registry.skills.get(key)
        if spec is None:
            return fail(f"找不到技能 '{name}'。当前可用技能：{', '.join(registry.skills)}")
        return format_skill_content(spec)

    set_meta(load_skill, read_only=True)
    return [load_skill]
