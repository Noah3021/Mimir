"""搜索工具：glob、grep，以及 list_directory 用到的文件列表 / .gitignore 判断。

文件列表有三种后端，按顺序选用（需求文档第 4.5 节）：
  1. ripgrep：`rg --files`，自带 gitignore 支持，最快；
  2. git：`git ls-files --cached --others --exclude-standard`；
  3. os.walk + SKIP_DIRS（不认 .gitignore，这是已定的行为）。
三种后端的结果再用同一个 glob 匹配函数过滤，保证行为一致。

grep 有两种后端：ripgrep（`rg --json`）和 Python 实现。两者都把结果解析成同一个中间结构
（GrepOutcome），再交给同一个格式化函数 format_grep，所以输出逐字一致。

模块划分（阶段 2 并行开发时按区块分工，不要改别人区块里的签名）：
  - ripgrep 查找 / 路径工具：已实现
  - 文件列表、gitignore 判断：list_files / _list_files_* / ignored_dirs
  - glob 匹配：expand_braces / glob_match
  - grep：GrepLine / FileHits / GrepOptions / GrepOutcome / FILE_TYPES / grep_python / grep_rg / format_grep
  - 工具定义：build_search_tools
"""
from __future__ import annotations

import functools
import logging
import os
import re
import shutil
import subprocess
import sys
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from typing import Annotated

from langchain_core.tools import BaseTool, tool
from pydantic import Field

from ..config import ToolsConfig
from ._common import fail, set_meta, truncate_output
from .context import ToolContext
from .filesystem import SKIP_DIRS, PathOutsideWorkspace

logger = logging.getLogger(__name__)

# 搜索超过这个时间就中止，返回已有结果并注明不完整（需求文档第 4.6 节）
SEARCH_TIMEOUT = 30
# grep 输出里单行最多保留的字符数：超过时只保留命中位置附近的这么多字符
GREP_LINE_MAX_CHARS = 500
DEFAULT_MAX_RESULTS = 100


# ======================================================================
# ripgrep 查找（任务 1）
# ======================================================================

RipgrepSource = Literal["bundled", "path", "custom"]


def bundled_bin_dir() -> Path | None:
    """PyInstaller 打包的 exe 里随包附带的二进制目录（rg.exe、许可证、版本号文件都放在这里）。

    非打包环境下返回 None。单文件 exe 每次启动都会解压到临时目录，这个路径在进程运行期间不变。
    """
    base = getattr(sys, "_MEIPASS", None)
    return Path(base) / "mimir" / "bin" if base else None


def bundled_ripgrep() -> Path | None:
    """exe 自带的 rg.exe；不存在（非打包环境、或打包时漏了）时返回 None。"""
    d = bundled_bin_dir()
    if d is None:
        return None
    p = d / "rg.exe"
    return p if p.is_file() else None


def locate_ripgrep(setting: str | None) -> tuple[Path | None, RipgrepSource | None]:
    """按 tools.search.ripgrep 的设置查找 ripgrep，返回 (路径, 来源)；找不到或关闭时返回 (None, None)。

    setting：
      - "auto"（默认，None / 空串同此）：exe 自带的 > PATH 里的 rg > 无。
        自带的优先：它的版本和 CI 测过的一致，输出格式有保证。
      - "off"：只用内置的 Python 实现。
      - 其他：当作 rg 的路径（也可以是 PATH 里的命令名）。找不到时打一条警告，退回内置实现。
    """
    s = (setting or "").strip()
    key = s.lower()
    if key == "off":
        return None, None
    if key in ("", "auto"):
        b = bundled_ripgrep()
        if b is not None:
            return b, "bundled"
        w = shutil.which("rg")
        return (Path(w), "path") if w else (None, None)
    p = Path(s).expanduser()
    if p.is_file():
        return p, "custom"
    w = shutil.which(s)
    if w:
        return Path(w), "custom"
    logger.warning("tools.search.ripgrep 指定的 %s 不存在，grep / glob 将使用内置实现", s)
    return None, None


def find_ripgrep(setting: str | None) -> Path | None:
    """locate_ripgrep 的简化版，只返回路径。build_tools 时调用一次，结果存进 ToolContext.rg_path。"""
    return locate_ripgrep(setting)[0]


# ======================================================================
# 路径工具（与 filesystem.py 的 resolve / rel 行为一致）
# ======================================================================

def resolve_read_path(root: Path, path: str, read_dirs: Iterable[Path] = ()) -> Path:
    """把模型给的路径解析成绝对路径，只允许工作目录内（以及只读放行目录内）的路径。

    root 必须是 resolve() 过的绝对路径。超出范围时抛 PathOutsideWorkspace（可预期的失败）。
    """
    p = Path(path or ".").expanduser()
    if not p.is_absolute():
        p = root / p
    p = p.resolve()
    if p.is_relative_to(root):
        return p
    for d in read_dirs:
        if p.is_relative_to(d):
            return p
    raise PathOutsideWorkspace(f"路径 {path} 超出工作目录 {root}，拒绝访问；只能访问工作目录内的文件")


def rel_path(root: Path, p: Path) -> str:
    """输出给模型的路径：工作目录内用 POSIX 风格的相对路径，工作目录外用绝对路径。"""
    if p.is_relative_to(root):
        return p.relative_to(root).as_posix() or "."
    return p.as_posix()


# ======================================================================
# 文件列表、gitignore 判断（任务 2、任务 7）
# ======================================================================

class _BackendFailed(Exception):
    """文件列表后端运行失败（不是超时）：list_files 捕获后换下一个后端。"""


def _run_listing(argv: list[str], cwd: Path, *, timeout: float,
                 stdin: bytes | None = None) -> subprocess.CompletedProcess[bytes]:
    """运行 rg / git 子进程。启动失败（程序不存在、没有权限）抛 _BackendFailed；超时抛 TimeoutExpired。"""
    try:
        return subprocess.run(argv, cwd=cwd, input=stdin, capture_output=True, timeout=timeout,
                              stdin=None if stdin is not None else subprocess.DEVNULL)
    except OSError as e:
        raise _BackendFailed(f"{argv[0]} 无法运行：{e}") from e


def _split_nul(data: bytes) -> list[str]:
    """拆分 NUL 分隔的路径列表。

    用 os.fsdecode 而不是 shell.py 的 _decode：rg 和 git 输出的是文件系统原始字节（Windows 上是
    UTF-8，Linux 上可能是任意字节），fsdecode 在 Linux 上用 surrogateescape，非 UTF-8 的文件名也能
    原样还原成可以打开的路径；_decode 会把整段输出按本地编码重新解码，中文路径可能变成乱码。
    """
    return [os.fsdecode(x) for x in data.split(b"\0") if x]


def _sorted_unique(root: Path, paths: Iterable[Path]) -> list[Path]:
    """去重并按相对 root 的 POSIX 路径排序。"""
    seen: dict[str, Path] = {}
    for p in paths:
        seen.setdefault(rel_path(root, p), p)
    return [seen[k] for k in sorted(seen)]


def list_files(
    root: Path,
    sub: Path,
    *,
    rg_path: Path | None,
    respect_gitignore: bool = True,
    timeout: float = SEARCH_TIMEOUT,
) -> list[Path]:
    """列出 sub 目录（root 或其子目录，已 resolve 的绝对路径）下的所有文件，返回绝对路径。

    后端选择：respect_gitignore 为真时依次尝试 rg（rg_path 不为 None）→ git（root 是 git 仓库）→ os.walk；
    为假时直接用 os.walk。三种后端都始终跳过 .git/，都包含以 . 开头的隐藏文件。
    返回值按 POSIX 相对路径排序，保证结果确定；调用方需要别的顺序（如按 mtime）时自己再排。
    后端子进程超过 timeout 秒时抛 subprocess.TimeoutExpired，由调用方决定怎么提示。

    返回的路径是 sub 拼上后端给出的相对路径，不再逐个 resolve：成千上万个文件逐个 resolve
    在 Windows 上很慢，而且会把指向工作目录外的符号链接解析到外面去。
    已知的后端差异（都可以接受）：已被 git 跟踪、但又匹配 .gitignore 的文件，git 后端会列出、
    rg 不会；rg 还认 .ignore / .rgignore，git 不认；os.walk 完全不认 .gitignore。
    """
    if respect_gitignore:
        if rg_path is not None:
            try:
                return _list_files_rg(rg_path, root, sub, timeout=timeout)
            except _BackendFailed as e:
                logger.warning("ripgrep 列文件失败，改用 git / 内置实现：%s", e)
        files = _list_files_git(root, sub, timeout=timeout)
        if files is not None:
            return files
    return _list_files_walk(root, sub)


def _list_files_rg(rg_path: Path, root: Path, sub: Path, *, timeout: float) -> list[Path]:
    """`rg --files --hidden --glob '!.git'`。

    --no-config：不读用户的 RIPGREP_CONFIG_PATH，避免个人配置改变结果；--null + --path-separator /：
    路径里有空格、换行也能正确拆分，Windows 上也输出 /。
    退出码 0 有文件、1 没有文件；2 是出错：有输出时（通常是个别目录没有权限）照常使用，
    没有任何输出时视为后端失败。
    """
    argv = [str(rg_path), "--files", "--hidden", "--glob", "!.git", "--no-config", "--no-messages",
            "--null", "--path-separator", "/"]
    proc = _run_listing(argv, sub, timeout=timeout)
    if proc.returncode not in (0, 1) and not proc.stdout:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise _BackendFailed(f"rg 退出码 {proc.returncode}：{err}")
    return _sorted_unique(root, (sub / r for r in _split_nul(proc.stdout)))


def _list_files_git(root: Path, sub: Path, *, timeout: float) -> list[Path] | None:
    """`git ls-files --cached --others --exclude-standard`；root 不是 git 仓库或没有 git 时返回 None。

    要过滤掉已删除但仍在索引里的文件（--cached 会列出它们）。
    在 sub 目录下运行：ls-files 只列当前目录以下的文件，输出的路径也相对当前目录。
    只保留磁盘上确实是文件的项，这一步同时去掉了已删除的文件、子模块（索引里是目录）
    和未跟踪的嵌套仓库（--others 输出成以 / 结尾的目录）。冲突中的文件会按暂存区编号重复出现，要去重。
    """
    argv = ["git", "-c", "core.quotepath=false", "ls-files", "-z", "--cached", "--others", "--exclude-standard"]
    try:
        proc = _run_listing(argv, sub, timeout=timeout)
    except _BackendFailed:
        return None
    if proc.returncode != 0:  # 128：不是 git 仓库（或 safe.directory 拒绝）等
        return None
    files = (sub / r for r in _split_nul(proc.stdout) if not r.endswith("/"))
    return _sorted_unique(root, (f for f in files if f.is_file()))


def _list_files_walk(root: Path, sub: Path) -> list[Path]:
    """os.walk + SKIP_DIRS。不认 .gitignore。

    SKIP_DIRS 只裁剪 sub 下面的子目录：调用方明确要求在 node_modules 里找时照常列出。
    读不了的目录（没有权限）静默跳过，和 rg 的 --no-messages 一致。
    """
    out: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(sub):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        base = Path(dirpath)
        out.extend(base / name for name in filenames)
    return _sorted_unique(root, out)


def ignored_dirs(root: Path, dirs: Iterable[Path]) -> set[Path]:
    """返回 dirs 中被 .gitignore 忽略的目录（绝对路径）。供 list_directory 的 respect_gitignore 使用。

    root 是 git 仓库时，把 dirs 一次性交给 `git check-ignore --stdin` 判断；不是 git 仓库、
    或者 git 不可用时返回空集合（不做标注）。不能用“目录下没有文件出现在文件列表里”来推断，
    那样会把空目录误标成已忽略（需求文档第 4.8 节）。

    check-ignore 会对路径做 lstat，所以只对目录生效的规则（`build/`）不用在路径后面加 `/`；
    目录里有已被跟踪的文件时它不算“被忽略”，会正常展开，这正是想要的。
    不在 root 下的目录（只读放行目录）和 .git 本身不参与判断。超时、出错都按“不标注”处理。
    """
    by_rel: dict[str, Path] = {}
    for d in dirs:
        if d.is_relative_to(root) and d != root and d.name != ".git":
            by_rel[d.relative_to(root).as_posix()] = d
    if not by_rel:
        return set()
    data = b"".join(os.fsencode(r) + b"\0" for r in by_rel)
    try:
        proc = _run_listing(["git", "check-ignore", "--stdin", "-z"], root, timeout=SEARCH_TIMEOUT, stdin=data)
    except (_BackendFailed, subprocess.TimeoutExpired):
        return set()
    if proc.returncode != 0:  # 1：都没被忽略；128：不是 git 仓库或出错
        return set()
    return {by_rel[r] for r in _split_nul(proc.stdout) if r in by_rel}


# ======================================================================
# glob 匹配（任务 3）
# ======================================================================

# 花括号展开后的模式数上限：防止 `{a,b}` 连写几十组时组合数爆炸、耗尽内存
MAX_BRACE_EXPANSIONS = 1000


def _class_end(s: str, i: int) -> int:
    """s[i] 是 `[` 时，返回配对的 `]` 的下标；没有配对（按字面量处理）时返回 -1。

    规则和常见 glob 一致：开头的 `!` / `^` 表示取反，紧跟在开头（或取反符号之后）的 `]` 是字面量。
    """
    j = i + 1
    if j < len(s) and s[j] in "!^":
        j += 1
    if j < len(s) and s[j] == "]":
        j += 1
    k = s.find("]", j)
    return k


def _brace_end(s: str, i: int) -> int:
    """s[i] 是 `{` 时，返回配对的 `}` 的下标（支持嵌套，跳过字符类）；没有配对时返回 -1。"""
    depth = 0
    j = i
    while j < len(s):
        c = s[j]
        if c == "[":
            k = _class_end(s, j)
            if k != -1:
                j = k + 1
                continue
        elif c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return j
        j += 1
    return -1


def _split_top_level(body: str) -> list[str]:
    """按不在嵌套花括号、字符类里的逗号切分花括号内部。"""
    parts: list[str] = []
    depth = 0
    start = 0
    j = 0
    while j < len(body):
        c = body[j]
        if c == "[":
            k = _class_end(body, j)
            if k != -1:
                j = k + 1
                continue
        elif c == "{":
            if _brace_end(body, j) != -1:  # 未配对的 { 是字面量，不计入深度
                depth += 1
        elif c == "}" and depth > 0:
            depth -= 1
        elif c == "," and depth == 0:
            parts.append(body[start:j])
            start = j + 1
        j += 1
    parts.append(body[start:])
    return parts


def expand_braces(pattern: str) -> list[str]:
    """展开花括号：`*.{yaml,yml}` → [`*.yaml`, `*.yml`]。支持多组和嵌套；没有花括号时返回 [pattern]。

    - 多组按笛卡尔积展开：`{a,b}{c,d}` → ac、ad、bc、bd；嵌套：`{a,{b,c}}` → a、b、c；
    - 空选项合法：`{,x}y` → y、xy；只有一项的 `{a}` 展开成 a（与 ripgrep 的 globset 一致）；
    - 没有配对的 `{`、`}` 按字面量保留；字符类里的 `{` `,` 不参与展开（`[{]` 匹配字面量 `{`）；
    - 结果去重、保持顺序。展开后超过 MAX_BRACE_EXPANSIONS 个时抛 ValueError。
    """
    i = 0
    while i < len(pattern):
        c = pattern[i]
        if c == "[":
            k = _class_end(pattern, i)
            if k != -1:
                i = k + 1
                continue
        elif c == "{":
            end = _brace_end(pattern, i)
            if end != -1:
                prefix, body, suffix = pattern[:i], pattern[i + 1:end], pattern[end + 1:]
                options: list[str] = []
                for opt in _split_top_level(body):
                    options.extend(expand_braces(opt))
                rests = expand_braces(suffix)
                if len(options) * len(rests) > MAX_BRACE_EXPANSIONS:
                    raise ValueError(f"花括号展开后的模式超过 {MAX_BRACE_EXPANSIONS} 个，请简化 pattern")
                return list(dict.fromkeys(prefix + o + r for o in options for r in rests))
        i += 1
    return [pattern]


def _split_segments(pattern: str) -> list[str]:
    """按 `/` 切分路径段，字符类里的 `/` 不切（这样的字符类匹配不到任何东西，但不能拆坏）。"""
    segs: list[str] = []
    start = 0
    i = 0
    while i < len(pattern):
        c = pattern[i]
        if c == "[":
            k = _class_end(pattern, i)
            if k != -1:
                i = k + 1
                continue
        elif c == "/":
            segs.append(pattern[start:i])
            start = i + 1
        i += 1
    segs.append(pattern[start:])
    return segs


def _class_regex(body: str) -> str | None:
    """把字符类内部（不含两侧方括号）翻译成正则；永远不匹配 `/`。范围写反等非法写法返回 None。"""
    negate = body[:1] in ("!", "^")
    if negate:
        body = body[1:]
    out: list[str] = []
    for idx, ch in enumerate(body):
        # 处在中间的 - 是范围符号，原样保留；其余字符一律转义，避免 \ ^ [ 等在正则里有特殊含义
        out.append("-" if ch == "-" and 0 < idx < len(body) - 1 else re.escape(ch))
    inner = "".join(out)
    rx = f"[^/{inner}]" if negate else f"(?!/)[{inner}]"
    try:
        re.compile(rx)
    except re.error:
        return None
    return rx


def _segment_regex(seg: str) -> str:
    """单个路径段（不含 `/`、不是单独的 `**`）翻译成正则：`*` `?` 不跨 `/`。"""
    out: list[str] = []
    i = 0
    while i < len(seg):
        c = seg[i]
        if c == "*":
            out.append("[^/]*")   # 段内的 `**`（如 a**b）就是两个 *，效果相同
        elif c == "?":
            out.append("[^/]")
        elif c == "[":
            k = _class_end(seg, i)
            rx = _class_regex(seg[i + 1:k]) if k != -1 else None
            if rx is not None:
                out.append(rx)
                i = k + 1
                continue
            out.append(re.escape(c))  # 没有配对或写法非法：`[` 按字面量
        else:
            out.append(re.escape(c))
        i += 1
    return "".join(out)


def _single_pattern_regex(pattern: str) -> str:
    """不含花括号的单个模式翻译成正则（用于 fullmatch）。"""
    segs = _split_segments(pattern)
    # 连续的 `**` 段等价于一个
    collapsed: list[str] = []
    for s in segs:
        if s == "**" and collapsed and collapsed[-1] == "**":
            continue
        collapsed.append(s)
    if collapsed == ["**"]:
        return ".*"
    out = ""
    last = len(collapsed) - 1
    for idx, s in enumerate(collapsed):
        if s == "**":
            if idx == 0:
                out += "(?:.*/)?"          # 开头：零层或多层目录前缀
            elif idx == last:
                out += "/.*"               # 结尾：该目录下的所有内容
            else:
                out += "/(?:.*/)?"         # 中间：a/**/b 匹配 a/b、a/x/b、a/x/y/b
        else:
            if idx > 0 and collapsed[idx - 1] != "**":
                out += "/"
            out += _segment_regex(s)
    return out


@functools.lru_cache(maxsize=256)
def _compile_glob(pattern: str) -> re.Pattern[str]:
    """把 pattern 编译成正则并缓存：glob 工具会对成千上万个路径调用同一个 pattern。"""
    alts = [_single_pattern_regex(p) for p in expand_braces(pattern)]
    return re.compile("(?s)" + "|".join(f"(?:{a})" for a in alts))


def _strip_dot_slash(pattern: str) -> str:
    while pattern.startswith("./"):
        pattern = pattern[2:]
    return pattern


def glob_match(pattern: str, path: str, *, match_basename: bool = False) -> bool:
    """path（POSIX 风格的相对路径）是否匹配 pattern。

    语义：`**` 作为完整的一段时匹配零层或多层目录；`*` 和 `?` 不跨过 `/`；`[abc]` 字符类；
    `{a,b}` 花括号展开；区分大小写（与 ripgrep 的 --glob 一致，Windows 上也一样）。
    match_basename：pattern 里不含 `/` 时只和文件名比较（grep 的 glob 过滤参数用这个，
    和 rg --glob 的行为一致）；glob 工具不开，`*.py` 只匹配 path 根下的文件。
    不能用 fnmatch（`*` 会跨过 `/`）或 Path.match（不支持递归的 `**`）。

    细节：pattern 开头的 `./` 会去掉；反斜杠不是转义符（Windows 用户可能写反斜杠路径，
    而 rg 在 Windows 上也不把它当转义），字面量的特殊字符用字符类表示，如 `[*]`、`[{]`；
    字符类支持 `[abc]`、`[a-z]`、`[!abc]` / `[^abc]`，永远不匹配 `/`；没有配对的 `[` 按字面量。
    花括号展开后超过 MAX_BRACE_EXPANSIONS 个模式时抛 ValueError。
    """
    pattern = _strip_dot_slash(pattern)
    if match_basename and "/" not in pattern:
        path = path.rsplit("/", 1)[-1]
    return _compile_glob(pattern).fullmatch(path) is not None


# ======================================================================
# grep（任务 5、任务 6）
# ======================================================================

OutputMode = Literal["files_with_matches", "content", "count"]

# 文件类型 → 扩展名（含点，如 ".py"）。参考 `rg --type-list`，取二十个左右常用类型；
# 两种后端都按这张表转成 glob 过滤，不用 rg 的 --type，保证行为一致。
FILE_TYPES: dict[str, tuple[str, ...]] = {}


@dataclass
class GrepLine:
    line_no: int          # 从 1 开始
    text: str             # 不含换行符；还没有做 GREP_LINE_MAX_CHARS 截断
    is_match: bool        # False 表示上下文行
    # 命中片段在 text 里的 [起, 止) 字符下标（不是字节下标），用于长行截断时定位；上下文行为空
    spans: list[tuple[int, int]] = field(default_factory=list)


@dataclass
class FileHits:
    path: Path                                            # 绝对路径
    count: int = 0                                        # 命中的行数（count 模式输出这个）
    lines: list[GrepLine] = field(default_factory=list)   # 按行号升序；只有 content 模式才填


@dataclass
class GrepOptions:
    pattern: str
    output_mode: OutputMode = "files_with_matches"
    ignore_case: bool = False
    multiline: bool = False
    context: int = 0
    max_results: int = DEFAULT_MAX_RESULTS
    # 文件过滤：glob 和 extensions 要同时满足（AND）。注意 rg 的多个 --glob 之间是 OR，
    # 不能把两者都转成 --glob 传给 rg；extensions 可以用 --type-add / --type 传。
    glob: str = ""                      # grep 的 glob 参数，按 glob_match(..., match_basename=True) 的语义
    extensions: tuple[str, ...] = ()    # type 参数映射出的扩展名（含点，如 ".py"）；空表示不按类型过滤


@dataclass
class GrepOutcome:
    files: list[FileHits] = field(default_factory=list)   # 只包含有命中的文件，顺序不限（格式化时排序）
    timed_out: bool = False
    error: str | None = None   # 可预期的失败（如正则语法错误），已是给模型看的文字，不含“错误：”前缀


def grep_python(root: Path, files: list[Path], opts: GrepOptions, *,
                timeout: float = SEARCH_TIMEOUT) -> GrepOutcome:
    """Python 后端：在 files（调用方用 list_files 获取的绝对路径）里搜索。

    按 opts.glob（相对 root 的路径用 glob_match 判断）和 opts.extensions 过滤文件，两个条件同时满足。

    跳过二进制文件和超过 MAX_FILE_BYTES 的文件；正则用 re.compile 编译，失败时返回 error。
    """
    raise NotImplementedError


def grep_rg(rg_path: Path, root: Path, target: Path, opts: GrepOptions, *,
            timeout: float = SEARCH_TIMEOUT) -> GrepOutcome:
    """ripgrep 后端：`rg --json` 搜索 target（文件或目录），解析成 GrepOutcome。

    退出码 0 有命中、1 没有命中（不是出错）、2 出错（转成 error）。超时结束 rg 进程，返回已解析的部分。
    """
    raise NotImplementedError


def format_grep(outcome: GrepOutcome, opts: GrepOptions, rel: Callable[[Path], str]) -> str:
    """把 GrepOutcome 格式化成给模型看的文字。两种后端共用，保证输出逐字一致。

    - content：`路径:行号: 内容`，上下文行 `路径-行号- 内容`；同一文件内不连续的片段之间用一行 `--` 分隔，
      不同文件之间空一行；
    - files_with_matches：每行一个路径，按 mtime 从新到旧；
    - count：`路径: N`，按 N 从多到少。
    超过 max_results、超时时在末尾注明。
    """
    raise NotImplementedError


# ======================================================================
# 工具定义
# ======================================================================

def build_search_tools(
    cfg: ToolsConfig,
    ctx: ToolContext | None = None,
    *,
    extra_read_dirs: Iterable[Path] = (),
) -> list[BaseTool]:
    """glob、grep 两个工具。ripgrep 的路径取 ctx.rg_path（build_tools 时已确定）。

    extra_read_dirs 的含义与 build_filesystem_tools 相同（阶段 3 传入 tools.shell.output_dir）。
    """
    tools: list[BaseTool] = [_build_glob_tool(cfg, ctx, extra_read_dirs)]
    # 任务 5 / 6 在这里加 grep。每个工具都要：
    #   - 用 filesystem._expected_failures_as_result 包一层 func（PathOutsideWorkspace 转成“错误：”）；
    #   - set_meta(tool, read_only=True)。
    return tools


def _mtime(p: Path) -> float:
    try:
        return p.stat().st_mtime
    except OSError:  # 列出之后被删掉了：排到最后
        return 0.0


def _build_glob_tool(cfg: ToolsConfig, ctx: ToolContext | None, extra_read_dirs: Iterable[Path]) -> BaseTool:
    """glob 工具（需求文档第 4.5 节）：list_files → glob_match 过滤 → 按 mtime 从新到旧。"""
    # 在函数内导入：filesystem.py 的 list_directory 在函数内导入本模块，两边都放顶层会循环导入
    from .filesystem import _expected_failures_as_result

    root = cfg.workspace.resolve()
    limit = cfg.max_output_chars
    read_dirs = [Path(d).expanduser().resolve() for d in extra_read_dirs]
    rg_path = ctx.rg_path if ctx is not None else None

    @tool
    def glob(
        pattern: Annotated[str, Field(description="glob 模式，相对 path 匹配，如 **/*.py、mimir/**/test_*.py、*.{yaml,yml}；*.py 只匹配 path 这一层，递归请用 **/*.py")],  # noqa: E501
        path: Annotated[str, Field(description="在哪个目录下查找（相对工作目录），默认为工作目录本身")] = ".",
        max_results: Annotated[int, Field(description="最多返回多少个结果")] = DEFAULT_MAX_RESULTS,
    ) -> str:
        """按文件名模式查找文件，结果按修改时间从新到旧排列，每行一个相对路径。遵守 .gitignore，跳过 .git/。按内容搜索请用 grep。"""  # noqa: E501
        # Windows 上模型可能写反斜杠路径；glob 里反斜杠不是转义符（见 glob_match），统一换成 /
        pat = pattern.strip().replace("\\", "/")
        if not pat:
            return fail("pattern 不能为空，例如 **/*.py")
        sub = resolve_read_path(root, path, read_dirs)
        if not sub.is_dir():
            return fail(f"{path} 不是目录或不存在；查找某个文件请用 read_file，或把 path 设为它所在的目录")
        max_n = max(1, int(max_results))
        try:
            files = list_files(root, sub, rg_path=rg_path)
        except subprocess.TimeoutExpired:
            return fail(f"列出 {rel_path(root, sub)} 下的文件超时（{SEARCH_TIMEOUT} 秒），请缩小 path")
        try:
            matched = [f for f in files if glob_match(pat, f.relative_to(sub).as_posix())]
        except ValueError as e:  # 花括号展开后模式过多
            return fail(str(e))
        if not matched:
            return f"在 {rel_path(root, sub)} 下没有找到匹配 {pat} 的文件"
        keyed = sorted(((_mtime(f), rel_path(root, f)) for f in matched), key=lambda x: (-x[0], x[1]))
        lines = [r for _, r in keyed[:max_n]]
        if len(keyed) > max_n:
            lines.append(f"…（共 {len(keyed)} 个结果，只显示最近修改的 {max_n} 个，请缩小 pattern 或 path）")
        return truncate_output("\n".join(lines), limit, keep="head")

    glob.func = _expected_failures_as_result(glob.func)
    set_meta(glob, read_only=True)
    return glob
