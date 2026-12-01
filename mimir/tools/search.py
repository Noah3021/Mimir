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

import logging
import shutil
import sys
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from langchain_core.tools import BaseTool

from ..config import ToolsConfig
from .context import ToolContext
from .filesystem import PathOutsideWorkspace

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
    """
    raise NotImplementedError


def _list_files_rg(rg_path: Path, root: Path, sub: Path, *, timeout: float) -> list[Path]:
    """`rg --files --hidden --glob '!.git'`。"""
    raise NotImplementedError


def _list_files_git(root: Path, sub: Path, *, timeout: float) -> list[Path] | None:
    """`git ls-files --cached --others --exclude-standard`；root 不是 git 仓库或没有 git 时返回 None。

    要过滤掉已删除但仍在索引里的文件（--cached 会列出它们）。
    """
    raise NotImplementedError


def _list_files_walk(root: Path, sub: Path) -> list[Path]:
    """os.walk + SKIP_DIRS。不认 .gitignore。"""
    raise NotImplementedError


def ignored_dirs(root: Path, dirs: Iterable[Path]) -> set[Path]:
    """返回 dirs 中被 .gitignore 忽略的目录（绝对路径）。供 list_directory 的 respect_gitignore 使用。

    root 是 git 仓库时，把 dirs 一次性交给 `git check-ignore --stdin` 判断；不是 git 仓库、
    或者 git 不可用时返回空集合（不做标注）。不能用“目录下没有文件出现在文件列表里”来推断，
    那样会把空目录误标成已忽略（需求文档第 4.8 节）。
    """
    raise NotImplementedError


# ======================================================================
# glob 匹配（任务 3）
# ======================================================================

def expand_braces(pattern: str) -> list[str]:
    """展开花括号：`*.{yaml,yml}` → [`*.yaml`, `*.yml`]。支持多组和嵌套；没有花括号时返回 [pattern]。"""
    raise NotImplementedError


def glob_match(pattern: str, path: str, *, match_basename: bool = False) -> bool:
    """path（POSIX 风格的相对路径）是否匹配 pattern。

    语义：`**` 作为完整的一段时匹配零层或多层目录；`*` 和 `?` 不跨过 `/`；`[abc]` 字符类；
    `{a,b}` 花括号展开；区分大小写（与 ripgrep 的 --glob 一致，Windows 上也一样）。
    match_basename：pattern 里不含 `/` 时只和文件名比较（grep 的 glob 过滤参数用这个，
    和 rg --glob 的行为一致）；glob 工具不开，`*.py` 只匹配 path 根下的文件。
    不能用 fnmatch（`*` 会跨过 `/`）或 Path.match（不支持递归的 `**`）。
    """
    raise NotImplementedError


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
    tools: list[BaseTool] = []
    # 任务 5 / 6 在这里加 grep，任务 4 加 glob。每个工具都要：
    #   - 用 filesystem._expected_failures_as_result 包一层 func（PathOutsideWorkspace 转成“错误：”）；
    #   - set_meta(tool, read_only=True)。
    return tools
