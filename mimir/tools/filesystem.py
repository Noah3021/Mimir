"""文件工具：所有路径都被限制在工作目录（workspace）内。

read_file / write_file / edit_file / multi_edit 的公共逻辑：原子写入、换行风格检测、
多处编辑的应用、找不到 old_text 时的最接近位置提示、改动片段展示。
"""
from __future__ import annotations

import difflib
import functools
import os
import shutil
import tempfile
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Annotated

from langchain_core.tools import BaseTool, tool
from pydantic import BaseModel, Field, TypeAdapter, ValidationError

from ..config import ToolsConfig
from ._common import ToolResult, fail, set_meta, truncate_output
from .context import ToolContext

MAX_FILE_BYTES = 5 * 1024 * 1024
SKIP_DIRS = {".git", ".venv", "venv", "node_modules", "__pycache__", ".idea", ".mypy_cache", ".pytest_cache", ".vscode"}

DEFAULT_READ_MAX_LINES = 500
DEFAULT_READ_MAX_LINE_CHARS = 2000

# list_directory：最多列出的总项数（depth > 1 时各层合计）和最大层数
LIST_DIR_MAX_ENTRIES = 300
LIST_DIR_MAX_DEPTH = 3


class PathOutsideWorkspace(PermissionError):
    """路径超出工作目录（可预期的失败）。继承 PermissionError，兼容按 PermissionError 捕获的旧代码。"""


class UnreadableFile(ValueError):
    """文件过大或疑似二进制，无法按文本读写（可预期的失败）。继承 ValueError，兼容旧代码。"""


_EXPECTED_FAILURES = (PathOutsideWorkspace, UnreadableFile)


def _human_size(n: int) -> str:
    size = float(n)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024
    return f"{n} B"


def _read_text(p: Path) -> tuple[str, str]:
    """读取文本文件，返回 (内容, 编码)。依次尝试 utf-8 / gbk。

    只有文件确实以 BOM 开头时才返回 utf-8-sig：编码会原样用于写回，utf-8-sig 写入时会在开头加 BOM。
    """
    text, enc, _ = _read_text_and_bytes(p)
    return text, enc


def _read_text_and_bytes(p: Path) -> tuple[str, str, bytes]:
    """读取文本文件，同时返回原始字节（供 FileTracker 登记，避免重复读取磁盘）。"""
    size = p.stat().st_size
    if size > MAX_FILE_BYTES:
        raise UnreadableFile(f"文件过大（{_human_size(size)}），超过 {_human_size(MAX_FILE_BYTES)} 限制，"
                             f"无法按文本读写；需要查看局部内容时请用 search_files 按关键字定位")
    data = p.read_bytes()
    if b"\x00" in data[:8192]:
        raise UnreadableFile("疑似二进制文件，无法按文本读写")
    for enc in ("utf-8-sig" if data.startswith(b"\xef\xbb\xbf") else "utf-8", "gbk"):
        try:
            return data.decode(enc), enc, data
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace"), "utf-8", data


def _detect_newline(text: str) -> str:
    """以出现较多的那种换行为准。"""
    crlf = text.count("\r\n")
    lf = text.count("\n") - crlf  # text.count("\n") 把 \r\n 里的 \n 也算进去了
    return "\r\n" if crlf > lf else "\n"


def _normalize_to_newline(text: str, target: str) -> str:
    normalized = text.replace("\r\n", "\n")
    return normalized if target == "\n" else normalized.replace("\n", target)


def _encoding_error(text: str, encoding: str, shown: str) -> str | None:
    """检查 text 能否用 encoding 编码；不能时返回给模型的错误文字（可预期的失败，不抛异常）。

    典型场景：原文件是 GBK，新内容里有 emoji 或 GBK 之外的字符。写入前检查，写工具和预览共用。
    """
    try:
        text.encode(encoding)
    except UnicodeEncodeError as e:
        bad = e.object[e.start:e.end]
        line = text.count("\n", 0, e.start) + 1
        return (f"错误：{shown} 的编码是 {encoding}，写入后的文件第 {line} 行的字符 {bad!r} 无法用该编码保存，"
                f"文件未做任何修改。请换成 {encoding} 能表示的字符后重试。")
    return None


def _atomic_write(path: Path, text: str, encoding: str, newline: str = "") -> None:
    """写同目录下的临时文件再 os.replace，避免写到一半崩溃留下半个文件。

    newline 透传给 open()：默认 ""（不做任何换行转换，原样写出 text 中已有的换行符）。
    Windows 上目标文件被其他程序占用时 os.replace 会抛 PermissionError，转成可读的错误信息。

    覆盖已有文件时复制原文件的权限位：tempfile.mkstemp 创建的临时文件在 Unix 上默认
    权限是 0600，os.replace 直接把这个权限带到目标路径，会丢失原文件的可执行位等
    （Windows 的 ACL 不受影响，这一步在 Windows 上是无操作）。新建文件则遵循当前 umask。
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    existed = path.is_file()
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding=encoding, newline=newline) as f:
            f.write(text)
        if existed:
            try:
                shutil.copymode(path, tmp_path)
            except OSError:
                pass  # 权限位复制失败不应阻塞写入本身
        try:
            os.replace(tmp_path, path)
        except PermissionError as e:
            raise PermissionError(f"无法写入 {path}：文件可能被其他程序占用（{e}）") from e
    finally:
        tmp_path.unlink(missing_ok=True)


class EditItem(BaseModel):
    """multi_edit 的单项替换。用 pydantic 模型而不是 dict：字段会写进发给模型的 schema，
    值也会被校验（例如 replace_all 传字符串 "false" 时转成 False，而不是被 bool() 当成 True）。"""
    old_text: str = Field(description="要被替换的原文本，必须与前面各项改完之后的文件内容完全一致（含缩进）")
    new_text: str = Field(description="替换后的新文本")
    replace_all: bool = Field(default=False, description="是否替换所有匹配；False 时要求原文本唯一")


_BOOL = TypeAdapter(bool)


@dataclass
class _Edit:
    old_text: str
    new_text: str
    replace_all: bool = False


_CLOSEST_MATCH_THRESHOLD = 0.6
_CLOSEST_MATCH_MAX_RATIO_CALLS = 200


def _closest_match(text: str, old_text: str) -> str | None:
    """在文件里找和 old_text 最相似的一段（按行滑动窗口），相似度超过 0.6 时返回提示文字。

    autojunk=False：SequenceMatcher 默认对超过 200 字符的序列启用“常见字符当噪声”的启发式，
    空格、数字这些在代码里出现频率很高的字符会被忽略，导致只差缩进的两段代码相似度被压到 0.3 左右，
    提示永远出不来。

    关掉之后 ratio() 很慢，逐个窗口算在 2 万行的文件上要 20 秒（审批预览也走这里）。所以：
    1. 先用滑动的字符计数，对每个窗口 O(该行长度) 地增量算出 quick_ratio（字符多重集交集，是 ratio 的上界）；
    2. 按上界从高到低逐个算真正的 ratio，上界不超过当前最佳值时停下（后面的窗口不可能更好）；
    3. ratio 最多算 _CLOSEST_MATCH_MAX_RATIO_CALLS 次，给大量高度相似的行（生成代码、数据表）兜底。
    """
    old_lines = _split_lines(old_text)
    lines = _split_lines(text)
    n = len(old_lines)
    if n == 0 or len(lines) < n:
        return None
    old_norm = "\n".join(old_lines)  # 和窗口一样用 \n 连接，避免 \r\n 差异拉低相似度
    target = Counter(old_norm)
    lb = len(old_norm)

    win: Counter[str] = Counter()
    inter = 0  # 当前窗口与 old_norm 的字符多重集交集大小

    def update(line: str, sign: int) -> None:
        nonlocal inter
        for ch, k in Counter(line).items():
            before = win[ch]
            after = before + sign * k
            win[ch] = after
            t = target.get(ch, 0)
            inter += min(after, t) - min(before, t)

    update("\n" * (n - 1), 1)  # 窗口内的换行数固定为 n-1
    win_len = n - 1
    for line in lines[:n]:
        update(line, 1)
        win_len += len(line)
    bounds: list[tuple[float, int]] = []
    for start in range(0, len(lines) - n + 1):
        bounds.append((2.0 * inter / (win_len + lb) if win_len + lb else 1.0, start))
        if start + n < len(lines):
            update(lines[start], -1)
            update(lines[start + n], 1)
            win_len += len(lines[start + n]) - len(lines[start])

    bounds.sort(key=lambda b: (-b[0], b[1]))
    sm = difflib.SequenceMatcher(None, autojunk=False)
    sm.set_seq2(old_norm)  # seq2 的预处理会被缓存，每个窗口只需要换 seq1
    best_ratio, best_start = _CLOSEST_MATCH_THRESHOLD, -1
    for bound, start in bounds[:_CLOSEST_MATCH_MAX_RATIO_CALLS]:
        if bound <= best_ratio:
            break
        sm.set_seq1("\n".join(lines[start:start + n]))
        ratio = sm.ratio()
        if ratio > best_ratio:
            best_ratio, best_start = ratio, start
    if best_start < 0:
        return None
    window = lines[best_start:best_start + n]
    snippet = "\n".join(f"{i:>5} | {line}" for i, line in enumerate(window, best_start + 1))
    end_line = best_start + n
    diff = _explain_difference(old_lines, window, best_start + 1)
    diff_part = f"，差异：{diff}" if diff else ""
    return (f"未找到 old_text。最接近的是第 {best_start + 1}-{end_line} 行（相似度 {best_ratio:.0%}）{diff_part}。"
            f"请以 read_file 的原文为准重新提供 old_text：\n{snippet}")


def _describe_indent(ws: str) -> str:
    if not ws:
        return "无缩进"
    if set(ws) == {" "}:
        return f"{len(ws)} 个空格"
    if set(ws) == {"\t"}:
        return f"{len(ws)} 个 tab"
    return f"{len(ws)} 个空白字符（空格和 tab 混用：{ws!r}）"


def _explain_difference(old_lines: list[str], window: list[str], first_line: int) -> str | None:
    """说明 old_text 和最接近的那段原文第一处不同在哪（缩进 / 行尾空白 / 行内空白 / 内容）。

    只报第一处，另外注明一共有几行不同：模型改掉第一处后通常就能看出其余问题，逐行全列太长。
    """
    diffs = [(i, a, b) for i, (a, b) in enumerate(zip(old_lines, window, strict=True), 1) if a != b]
    if not diffs:
        return None
    i, given, actual = diffs[0]
    where = f"old_text 第 {i} 行（文件第 {first_line + i - 1} 行）"
    if given.strip() == actual.strip():
        lead_g = given[:len(given) - len(given.lstrip())]
        lead_a = actual[:len(actual) - len(actual.lstrip())]
        if lead_g != lead_a:
            msg = f"{where}的缩进是{_describe_indent(lead_g)}，文件里是{_describe_indent(lead_a)}"
        else:
            msg = f"{where}的行尾空白不同"
    elif given.split() == actual.split():
        msg = f"{where}行内的空白不同"
    else:
        msg = f"{where}内容不同，文件里是 {actual.strip()[:80]!r}，你提供的是 {given.strip()[:80]!r}"
    if len(diffs) > 1:
        msg += f"（共 {len(diffs)} 行不同）"
    return msg


def _match_positions(text: str, old: str) -> list[int]:
    """返回 old 在 text 中所有不重叠的出现位置（与 str.replace/re.sub 的扫描方式一致）。

    之前的实现每找到一处匹配后用 start = idx + 1 继续找，当 old 自身存在重叠可能
    （例如 old="aa"，text="aaaa"）时会把互相重叠的位置也记录进去（如 [0, 1, 2]）。
    _apply_edits 按这些位置逐个替换时，后一次替换会吃掉前一次刚写入的内容，导致
    replace_all 在这种情况下把文件内容改错。修正为匹配到一处后从其末尾（idx + len(old)）
    继续扫描，确保各 position 之间互不重叠。
    """
    positions = []
    start = 0
    step = max(len(old), 1)
    while True:
        idx = text.find(old, start)
        if idx < 0:
            break
        positions.append(idx)
        start = idx + step
    return positions


def _line_of(text: str, pos: int) -> int:
    return text.count("\n", 0, pos) + 1


def _split_lines(text: str) -> list[str]:
    """按 \n 切分成行（遇到 \r\n 时去掉配对的 \r），不把 \f、\v、  等特殊字符当作换行。

    str.splitlines() 会把这些字符也当作换行，而 _line_of 只数 \n；两者标准不一致时，
    文件里一旦出现这些字符，read_file 显示的行号就会和 _line_of 算出来的行号（出现在
    multi_edit 的『出现了 N 次』提示、改动片段 _snippet、_closest_match 的相近匹配提示里）
    错位，片段也可能截错位置。统一改成只按 \n 切分，与 _line_of 保持一致。
    """
    if not text:
        return []
    lines = text.split("\n")
    if lines[-1] == "":
        lines.pop()
    return [line[:-1] if line.endswith("\r") else line for line in lines]


def _apply_edits(text: str, edits: list[_Edit]) -> tuple[str, list[tuple[int, int]]] | ToolResult:
    """在内存里按顺序应用多处替换，返回 (新文本, 每处改动所在的行区间) 或失败时的 ToolResult。

    第 k 项的 old_text 在前 k-1 项改完之后的文本里匹配（与 Claude Code 的 MultiEdit 语义一致）。
    任一项失败时整体不写入（调用方不应使用返回的旧文本）。

    行号计算：每处改动先记录成当前文本里的字符偏移量 [start, end)，每次实际替换后立即对所有
    已记录的偏移量做位移修正（后面的编辑项改变了前面的行数，或同一项 replace_all 替换了多处
    时，都会互相影响），全部编辑做完后再用最终文本把偏移量统一换算成行号，确保返回的行号
    始终对应最终文本，不会因为中间发生过的插入/删除而错位。
    """
    markers: list[list[int]] = []  # 每项 [start, end)，随着每次替换实时保持与 text 同步

    def adjust_for_replacement(pos: int, old_len: int, new_len: int) -> None:
        delta = new_len - old_len
        for m in markers:
            if m[0] >= pos + old_len:
                m[0] += delta
                m[1] += delta

    for i, e in enumerate(edits, 1):
        if not e.old_text:
            return fail(f"第 {i} 项失败：old_text 不能为空，文件未做任何修改")
        if e.old_text == e.new_text:
            return fail(f"第 {i} 项失败：old_text 与 new_text 相同，文件未做任何修改")
        old = e.old_text
        positions = _match_positions(text, old)
        if not positions and "\r\n" in text:  # 兼容 Windows 换行
            old = e.old_text.replace("\r\n", "\n").replace("\n", "\r\n")
            positions = _match_positions(text, old)
        if not positions:
            hint = _closest_match(text, e.old_text)
            msg = hint or "未找到 old_text，请先 read_file 确认原文（注意空格与缩进）"
            return fail(f"第 {i} 项失败：{msg}，文件未做任何修改")
        # new_text 统一按当前文件（本次编辑前的文本）检测到的换行风格归一化，不论上面走的是
        # 直接匹配还是 \r\n 兼容分支：旧代码只在兼容分支里转换 new_text，导致 old_text 本身就
        # 直接匹配成功时（常见于单行替换），new_text 里的裸 \n 会原样写进 CRLF 文件，混入换行风格。
        new = _normalize_to_newline(e.new_text, _detect_newline(text))
        if len(positions) > 1 and not e.replace_all:
            line_list = ", ".join(str(_line_of(text, p)) for p in positions)
            return fail(f"第 {i} 项失败：old_text 出现了 {len(positions)} 次（第 {line_list} 行），"
                        f"请提供更多上下文使其唯一，或设置 replace_all=true，文件未做任何修改")
        targets = positions if e.replace_all else positions[:1]

        old_len, new_len = len(old), len(new)
        delta = new_len - old_len
        shift = 0
        for p in targets:
            p_adj = p + shift
            adjust_for_replacement(p_adj, old_len, new_len)
            text = text[:p_adj] + new + text[p_adj + old_len:]
            markers.append([p_adj, p_adj + new_len])
            shift += delta

    spans = []
    for start, end in markers:
        start_line = _line_of(text, start)
        end_line = _line_of(text, max(start, end - 1)) if end > start else start_line
        spans.append((start_line, end_line))
    return text, spans


def _snippet(text: str, spans: list[tuple[int, int]], context: int = 3, max_spans: int = 5) -> str:
    """带行号的改动片段，每处改动前后各 context 行，最多 max_spans 段。"""
    lines = _split_lines(text)
    parts = []
    for start, end in spans[:max_spans]:
        lo = max(1, start - context)
        hi = min(len(lines), end + context)
        chunk = "\n".join(f"{i:>5} | {lines[i - 1]}" for i in range(lo, hi + 1))
        parts.append(chunk)
    out = "\n---\n".join(parts)
    if len(spans) > max_spans:
        out += f"\n...（另有 {len(spans) - max_spans} 处改动未显示）"
    return out


def _diff_counts(old: str, new: str) -> tuple[int, int]:
    """返回 (新增行数, 删除行数)，用于 write_file 覆盖已有文件后的摘要。"""
    diff = difflib.unified_diff(old.splitlines(), new.splitlines(), lineterm="")
    added = removed = 0
    for line in diff:
        if line.startswith("+++") or line.startswith("---"):
            continue
        if line.startswith("+"):
            added += 1
        elif line.startswith("-"):
            removed += 1
    return added, removed


def _unified_diff(path: str, old: str, new: str, max_lines: int = 80) -> str:
    diff_lines = list(difflib.unified_diff(old.splitlines(), new.splitlines(),
                                            fromfile=path, tofile=path, lineterm=""))
    if not diff_lines:
        return "（无变化）"
    if len(diff_lines) > max_lines:
        diff_lines = diff_lines[:max_lines] + [f"...（共 {len(diff_lines)} 行 diff，只显示前 {max_lines} 行）"]
    return "\n".join(diff_lines)


def build_filesystem_tools(
    cfg: ToolsConfig,
    ctx: ToolContext | None = None,
    *,
    extra_read_dirs: Iterable[Path] = (),
) -> list[BaseTool]:
    """extra_read_dirs：工作目录之外只读放行的目录（阶段 3 传入 tools.shell.output_dir，供模型读取
    run_shell 落盘的完整输出）；写工具不放行。"""
    root = cfg.workspace.resolve()
    limit = cfg.max_output_chars
    read_max_lines = getattr(cfg, "read_max_lines", DEFAULT_READ_MAX_LINES)
    read_max_line_chars = getattr(cfg, "read_max_line_chars", DEFAULT_READ_MAX_LINE_CHARS)
    # 不传 ctx 时也要新建一个：否则 FileTracker 的“未读先改 / 读后过期”检查会被整个跳过
    tracker = (ctx if ctx is not None else ToolContext()).files
    read_dirs = [Path(d).expanduser().resolve() for d in extra_read_dirs]

    def resolve(path: str, *, write: bool = False) -> Path:
        p = Path(path or ".").expanduser()
        if not p.is_absolute():
            p = root / p
        p = p.resolve()
        if p.is_relative_to(root):
            return p
        if not write:
            for d in read_dirs:
                if p.is_relative_to(d):
                    return p
        raise PathOutsideWorkspace(f"路径 {path} 超出工作目录 {root}，拒绝访问；只能访问工作目录内的文件")

    def rel(p: Path) -> str:
        """输出给模型的路径：工作目录内用相对路径；只读放行目录里的文件在工作目录外，用绝对路径。"""
        if p.is_relative_to(root):
            return p.relative_to(root).as_posix() or "."
        return p.as_posix()

    def record(p: Path, data: bytes) -> None:
        tracker.record(p, data)

    def check_writable(p: Path) -> str | None:
        return tracker.check_writable(p, display=rel(p))

    def check_writable_preview(p: Path) -> str | None:
        """与 check_writable 逻辑一致，但只做判断、不产生副作用：文件被 touch 但内容未变时，
        check_writable 会顺带把登记的 mtime/size 更新到最新值，这对预览函数是不允许的（见
        set_meta 的约定：preview 必须是纯读取，不能有副作用），改用 is_fresh 代替。"""
        if not tracker.is_tracked(p):
            return f"错误：修改已有文件前请先用 read_file 读取 {rel(p)}。"
        if tracker.is_fresh(p):
            return None
        return f"错误：{rel(p)} 在你读取之后被修改过（可能是用户或其他程序），请重新 read_file 后再改。"

    def suggest_similar(p: Path) -> str:
        try:
            names = [e.name for e in p.parent.iterdir()]
        except OSError:
            return ""
        matches = difflib.get_close_matches(p.name, names, n=3, cutoff=0.5)
        # 目录加上 /，让模型一眼看出该用 list_directory 而不是 read_file（需求文档第 4.1 节第 4 条）
        return "、".join(rel(p.parent / m) + ("/" if (p.parent / m).is_dir() else "") for m in matches)

    # ---------- list_directory ----------
    # 在函数内导入：search.py 在模块顶层导入了本模块，放到顶层会循环导入
    from .search import ignored_dirs

    def list_children(dirpath: Path, show_hidden: bool) -> list[Path]:
        entries = [e for e in dirpath.iterdir() if show_hidden or not e.name.startswith(".")]
        entries.sort(key=lambda e: (not e.is_dir(), e.name.lower()))
        return entries

    def entry_line(e: Path, ignored: set[Path]) -> str:
        if e in ignored:
            return f"[D] {e.name}/  （已被 .gitignore 忽略）"
        try:
            st = e.stat()
            mtime = datetime.fromtimestamp(st.st_mtime).strftime("%Y-%m-%d %H:%M")
        except OSError:
            return f"[?] {e.name}"
        if e.is_dir():
            return f"[D] {e.name}/  {mtime}"
        return f"[F] {e.name}  {_human_size(st.st_size)}  {mtime}"

    @tool
    def list_directory(
        path: Annotated[str, Field(description="目录路径（相对工作目录），默认为工作目录本身")] = ".",
        show_hidden: Annotated[bool, Field(description="是否显示以 . 开头的隐藏文件")] = False,
        depth: Annotated[int, Field(description="列出的层数：1 只列本层；2-3 时以缩进树的形式同时列出子目录的内容（最大 3）")] = 1,  # noqa: E501
        respect_gitignore: Annotated[bool, Field(description="是否遵守 .gitignore：被忽略的目录只显示一行、不展开（只在 git 仓库里生效）")] = True,  # noqa: E501
    ) -> str:
        """列出目录下的文件和子目录（含大小、修改时间）。需要了解多层结构时设置 depth，按文件名找文件请用 glob。"""
        d = resolve(path)
        if not d.is_dir():
            return fail(f"不是目录或不存在：{path}")
        depth = max(1, min(int(depth), LIST_DIR_MAX_DEPTH))
        top = list_children(d, show_hidden)
        # 先按层分配名额（广度优先），再按树的形式输出：总数受 LIST_DIR_MAX_ENTRIES 限制时，
        # 优先保证浅层完整，不会让第一个大目录把名额全部占掉。
        shown: dict[Path, list[Path]] = {d: top[:LIST_DIR_MAX_ENTRIES]}
        total: dict[Path, int] = {d: len(top)}
        budget = LIST_DIR_MAX_ENTRIES - len(shown[d])
        ignored: set[Path] = set()
        level = [d]
        for lvl in range(1, depth + 1):
            level_dirs = [e for parent in level for e in shown[parent] if e.is_dir()]
            if respect_gitignore and level_dirs:
                ignored |= ignored_dirs(root, level_dirs)
            if lvl == depth:
                break
            next_level = []
            for e in level_dirs:
                # 符号链接不展开：可能指向工作目录之外；SKIP_DIRS（.git、node_modules 等）照旧不展开
                if e in ignored or e.name in SKIP_DIRS or e.is_symlink():
                    continue
                try:
                    kids = list_children(e, show_hidden)
                except OSError:
                    continue
                total[e] = len(kids)
                shown[e] = kids[:max(0, budget)]
                budget -= len(shown[e])
                next_level.append(e)
            level = next_level

        lines = [f"目录 {rel(d)}（共 {len(top)} 项）"]

        def render(dirpath: Path, indent: str) -> None:
            for e in shown[dirpath]:
                lines.append(indent + entry_line(e, ignored))
                if e in shown:
                    render(e, indent + "  ")
            rest = total[dirpath] - len(shown[dirpath])
            if rest > 0 and dirpath != d:
                lines.append(f"{indent}…（还有 {rest} 项）")

        render(d, "")
        if len(top) > LIST_DIR_MAX_ENTRIES:
            lines.append("...（仅显示前 300 项）" if depth == 1 else f"…（还有 {len(top) - LIST_DIR_MAX_ENTRIES} 项）")
        return truncate_output("\n".join(lines), limit, keep="head")

    # ---------- read_file ----------
    @tool
    def read_file(
        path: Annotated[str, Field(description="文件路径（相对工作目录）")],
        start_line: Annotated[int, Field(description="起始行号（从 1 开始）")] = 1,
        max_lines: Annotated[int, Field(description="最多读取的行数")] = read_max_lines,
    ) -> str:
        """读取文本文件内容，输出带行号。大文件请配合 start_line 分段读取。修改已有文件前必须先读取。"""
        p = resolve(path)
        if p.is_dir():
            return fail(f"{path} 是目录，请使用 list_directory 查看其内容")
        if not p.is_file():
            suggestion = suggest_similar(p)
            msg = f"文件不存在：{path}"
            if suggestion:
                msg += f"。你是不是要找：{suggestion}？"
            return fail(msg)
        text, enc, data = _read_text_and_bytes(p)
        record(p, data)
        if not text:
            return f"文件 {rel(p)}（{enc}，空文件）（文件为空）"
        lines = _split_lines(text)
        start = max(1, start_line)
        if start > len(lines):
            return fail(f"start_line（{start}）超出文件总行数（{len(lines)}）")
        chunk = lines[start - 1:start - 1 + max(1, max_lines)]
        rendered = []
        for i, line in enumerate(chunk, start):
            if len(line) > read_max_line_chars:
                line = line[:read_max_line_chars] + f"…（该行共 {len(line)} 字符）"
            rendered.append(f"{i:>5} | {line}")

        def header_for(n: int) -> str:
            end = start + n - 1
            header = f"文件 {rel(p)}（{enc}，共 {len(lines)} 行，显示 {start}-{end} 行）"
            if end < len(lines):
                header += f"，后面还有 {len(lines) - end} 行，继续读取请设置 start_line={end + 1}"
            return header

        def render(n: int) -> str:
            return header_for(n) + "\n" + "\n".join(rendered[:n])

        # 原实现每收缩一次 n 就用 render(n) 重新拼接整段输出（O(n^2)：最坏 500 行、每行 2000
        # 字符时，约 500 轮循环每轮拼接近 1MB 文本）。改成预先对每行长度做前缀和，每轮试探只重算
        # header（长度随 n 变化）和一次 O(1) 的前缀和查询，不再重新拼接正文。
        prefix_len = [0] * (len(rendered) + 1)
        for idx, line in enumerate(rendered, 1):
            prefix_len[idx] = prefix_len[idx - 1] + len(line) + 1  # +1 为行间的换行符

        def total_len(n: int) -> int:
            body_len = prefix_len[n] - (1 if n > 0 else 0)  # 最后一行后面没有换行符
            return len(header_for(n)) + 1 + body_len

        n = len(rendered)
        while n > 1 and total_len(n) > limit:
            n -= 1
        return render(n)

    # ---------- write_file ----------
    def _write_file_impl(path: str, content: str, append: bool) -> str:
        p = resolve(path, write=True)
        if p.is_dir():
            return fail(f"目标是目录，无法写入：{path}")
        existed = p.is_file()
        if existed:
            if not append:
                err = check_writable(p)
                if err:
                    return fail(err)
            old_text, enc = _read_text(p)
            newline_style = _detect_newline(old_text)
        else:
            old_text, enc, newline_style = "", "utf-8", "\n"

        # append 不要求先读，但写入后是否可以刷新登记必须在写入前判断：
        # 写入会改变磁盘内容，写入后再判断“新鲜度”已经没有意义（见 FileTracker.is_fresh 的说明）。
        refresh_after_append = append and existed and tracker.is_tracked(p) and tracker.is_fresh(p)

        if append:
            new_text = old_text + _normalize_to_newline(content, newline_style)
            action = "追加"
        elif existed:
            new_text = _normalize_to_newline(content, newline_style)
            action = "覆盖"
        else:
            new_text = content.replace("\r\n", "\n")
            action = "创建"

        err = _encoding_error(new_text, enc, rel(p))
        if err:
            return fail(err)
        try:
            _atomic_write(p, new_text, enc, newline="")
        except PermissionError as e:
            return fail(str(e))
        if append:
            if refresh_after_append:
                record(p, p.read_bytes())
        else:
            record(p, p.read_bytes())

        if action == "创建":
            return f"已创建 {rel(p)}（{len(new_text.splitlines())} 行）"
        if action == "追加":
            return f"已追加 {rel(p)}（写入 {len(content)} 字符）"
        added, removed = _diff_counts(old_text, new_text)
        return f"已覆盖 {rel(p)}（+{added} -{removed} 行）"

    @tool
    def write_file(
        path: Annotated[str, Field(description="文件路径（相对工作目录），不存在的父目录会自动创建")],
        content: Annotated[str, Field(description="要写入的完整内容")],
        append: Annotated[bool, Field(description="True 追加到末尾；False 覆盖整个文件")] = False,
    ) -> str:
        """创建文件或写入内容（默认覆盖）。修改已有文件的局部内容请优先使用 edit_file 或 multi_edit。
        覆盖已有文件前必须先用 read_file 读取过，且文件此后未被外部修改。"""  # noqa: E501
        return _write_file_impl(path, content, append)

    def _write_preview(args: dict) -> str:
        path = str(args.get("path", ""))
        content = str(args.get("content", ""))
        try:
            append = _BOOL.validate_python(args.get("append", False))
        except ValidationError:
            return f"预计会失败：append 不是合法的布尔值：{args.get('append')!r}"
        try:
            p = resolve(path, write=True)
        except PermissionError as e:
            return f"预计会失败：{e}"
        if p.is_dir():
            return "预计会失败：目标是目录，无法写入"
        existed = p.is_file()
        if existed:
            try:
                _, enc = _read_text(p)
            except ValueError as e:
                return f"预计会失败：{e}"
            err = _encoding_error(content, enc, rel(p))
            if err:
                return f"预计会失败：{err}"
        if not existed or append:
            lines = content.splitlines()
            head = f"追加 {len(lines)} 行到 {rel(p)} 末尾" if existed else f"新建 {rel(p)}（{len(lines)} 行）"
            body = "\n".join([head, *lines[:40]])
            if len(lines) > 40:
                body += "\n...（只显示前 40 行）"
            return body
        err = check_writable_preview(p)
        if err:
            return f"预计会失败：{err}"
        try:
            old_text, _ = _read_text(p)
        except ValueError as e:
            return f"预计会失败：{e}"
        return _unified_diff(path, old_text, content)

    # ---------- edit_file / multi_edit ----------
    def _multi_edit_impl(p: Path, rel_str: str, edits: list[_Edit], label: str) -> str:
        if not p.is_file():
            return fail(f"文件不存在：{rel_str}")
        err = check_writable(p)
        if err:
            return fail(err)
        text, enc = _read_text(p)
        result = _apply_edits(text, edits)
        if isinstance(result, ToolResult):
            return result
        new_text, spans = result
        err = _encoding_error(new_text, enc, rel_str)
        if err:
            return fail(err)
        try:
            _atomic_write(p, new_text, enc, newline="")
        except PermissionError as e:
            return fail(str(e))
        record(p, p.read_bytes())
        n = len(spans)
        return f"{label} {rel_str}（共 {n} 处改动）\n{_snippet(new_text, spans)}"

    def _to_edits(raw: list) -> list[_Edit]:
        """工具调用时 LangChain 已按 schema 校验过，传进来的是 EditItem；预览拿到的是模型给的原始 dict，
        这里统一用 EditItem 校验一遍（"false" 这类字符串按 pydantic 规则转成布尔值，非法值抛 ValidationError）。"""
        items = [e if isinstance(e, EditItem) else EditItem.model_validate(e) for e in raw]
        return [_Edit(e.old_text, e.new_text, e.replace_all) for e in items]

    @tool
    def edit_file(
        path: Annotated[str, Field(description="文件路径（相对工作目录）")],
        old_text: Annotated[str, Field(description="要被替换的原文本，必须与文件内容完全一致（含缩进）")],
        new_text: Annotated[str, Field(description="替换后的新文本")],
        replace_all: Annotated[bool, Field(description="是否替换所有匹配；False 时要求原文本唯一")] = False,
    ) -> str:
        """精确替换文件中的一段文本。使用前请先 read_file 确认原文。一次调用改同一文件的多处不连续内容请用 multi_edit。"""  # noqa: E501
        p = resolve(path, write=True)
        return _multi_edit_impl(p, rel(p), [_Edit(old_text, new_text, replace_all)], "已修改")

    @tool
    def multi_edit(
        path: Annotated[str, Field(description="文件路径（相对工作目录）")],
        edits: Annotated[
            list[EditItem],
            Field(description="按顺序的多处替换（最多 50 项）。"
                              "第 k 项的 old_text 在前 k-1 项改完之后的文本里匹配，而不是原文件"),
        ],
    ) -> str:
        """对同一个文件按顺序做多处替换，原子提交：任一项失败则整体不写入，文件保持不变。"""
        if not edits:
            return fail("edits 不能为空")
        if len(edits) > 50:
            return fail("edits 最多 50 项")
        p = resolve(path, write=True)
        return _multi_edit_impl(p, rel(p), _to_edits(edits), "已完成 multi_edit")

    def _edit_preview(path: str, raw_edits: list) -> str:
        try:
            p = resolve(path, write=True)
        except PermissionError as e:
            return f"预计会失败：{e}"
        if not p.is_file():
            return f"预计会失败：文件不存在：{path}"
        err = check_writable_preview(p)
        if err:
            return f"预计会失败：{err}"
        try:
            text, enc = _read_text(p)
        except ValueError as e:
            return f"预计会失败：{e}"
        try:
            edits = _to_edits(raw_edits)
        except ValidationError as e:
            return f"预计会失败：edits 参数不合法：{e.errors()[0].get('msg', e)}"
        result = _apply_edits(text, edits)
        if isinstance(result, ToolResult):
            return f"预计会失败：{result.text}"
        new_text, _ = result
        err = _encoding_error(new_text, enc, rel(p))
        if err:
            return f"预计会失败：{err}"
        return _unified_diff(path, text, new_text)

    def _edit_file_preview(args: dict) -> str:
        return _edit_preview(str(args.get("path", "")), [{
            "old_text": args.get("old_text", ""),
            "new_text": args.get("new_text", ""),
            "replace_all": args.get("replace_all", False),
        }])

    def _multi_edit_preview(args: dict) -> str:
        return _edit_preview(str(args.get("path", "")), list(args.get("edits") or []))

    # ---------- search_files（阶段 2 会移除，替换为 glob / grep） ----------
    from fnmatch import fnmatch

    @tool
    def search_files(
        pattern: Annotated[str, Field(description="文件名通配符，如 *.py、*.md、src/*.txt；默认匹配所有文件")] = "*",
        keyword: Annotated[str, Field(description="可选：在文件内容中搜索的关键字（不区分大小写）")] = "",
        max_results: Annotated[int, Field(description="最多返回的结果数")] = 50,
    ) -> str:
        """在工作目录中按文件名查找文件，或按关键字搜索文件内容（返回 路径:行号: 内容）。"""
        results: list[str] = []
        kw = keyword.lower()
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
            for name in filenames:
                fp = Path(dirpath) / name
                r = rel(fp)
                if not (fnmatch(name, pattern) or fnmatch(r, pattern)
                        or (pattern.startswith("**/") and fnmatch(r, pattern[3:]))):
                    continue
                if not kw:
                    results.append(r)
                else:
                    try:
                        text, _ = _read_text(fp)
                    except (ValueError, OSError):
                        continue
                    for i, line in enumerate(text.splitlines(), 1):
                        if kw in line.lower():
                            results.append(f"{r}:{i}: {line.strip()[:200]}")
                            if len(results) >= max_results:
                                break
                if len(results) >= max_results:
                    break
            if len(results) >= max_results:
                break
        if not results:
            return "没有找到匹配的结果"
        suffix = f"\n...（已达上限 {max_results} 条）" if len(results) >= max_results else ""
        return truncate_output("\n".join(results) + suffix, limit, keep="head")

    tools = [list_directory, read_file, write_file, edit_file, multi_edit, search_files]
    # 路径超出工作目录、文件过大或是二进制属于可预期的失败（需求文档第 3.3 节）：转成“错误：……”的
    # ToolResult 返回给模型，而不是抛异常。在 StructuredTool.func 上包一层，不影响工具的参数 schema。
    for t in tools:
        t.func = _expected_failures_as_result(t.func)

    set_meta(list_directory, read_only=True)
    set_meta(read_file, read_only=True)
    set_meta(write_file, read_only=False, approval_default=True, preview=_write_preview)
    set_meta(edit_file, read_only=False, approval_default=True, preview=_edit_file_preview)
    set_meta(multi_edit, read_only=False, approval_default=True, preview=_multi_edit_preview)
    set_meta(search_files, read_only=True)

    return tools


def _expected_failures_as_result(func):
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except _EXPECTED_FAILURES as e:
            return fail(str(e))
    return wrapper
