"""grep：两种后端（ripgrep / Python）、统一格式化、工具参数（需求文档第 4.6 节、第 9 节 grep 一行）。

rg 相关的用例在找不到 rg 时跳过；CI 的 Ubuntu 任务装了 rg，Windows 任务没装，两种后端都会被测到。
"""
from __future__ import annotations

import fnmatch
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from mimir.tools import search
from mimir.tools._common import ToolResult
from mimir.tools.context import ToolContext
from mimir.tools.filesystem import SKIP_DIRS
from mimir.tools.search import (
    FILE_TYPES,
    GrepLine,
    GrepOptions,
    _crlf_anchors,
    _rg_argv,
    _rg_prefilter_glob,
    _take_lines,
    build_search_tools,
    grep_python,
    grep_rg,
)

RG = shutil.which("rg")
needs_rg = pytest.mark.skipif(RG is None, reason="没有安装 ripgrep")
BACKENDS = ["python", pytest.param("rg", marks=needs_rg)]


# ---------- 并行开发期间的替身（合并 list_files / glob_match 后删掉） ----------

def _walk_files(root, sub, *, rg_path=None, respect_gitignore=True, timeout=30):
    out = []
    for dirpath, dirnames, filenames in os.walk(sub):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        out += [Path(dirpath, n).resolve() for n in filenames]
    return sorted(out, key=lambda p: p.relative_to(root).as_posix())


def _simple_glob_match(pattern, path, *, match_basename=False):
    alts = [pattern]
    m = re.search(r"\{([^{}]*)\}", pattern)
    if m:
        alts = [pattern[:m.start()] + a + pattern[m.end():] for a in m.group(1).split(",")]
    target = path.rsplit("/", 1)[-1] if match_basename and "/" not in pattern else path
    return any(fnmatch.fnmatchcase(target, a) for a in alts)


@pytest.fixture(autouse=True)
def _stub_unmerged(monkeypatch, tmp_path):
    """list_files / glob_match 由其他任务并行实现；还没实现时换成简单的替身。合并后这个 fixture 自动失效，可以删掉。"""
    try:
        search.list_files(tmp_path, tmp_path, rg_path=None)
    except NotImplementedError:
        monkeypatch.setattr(search, "list_files", _walk_files)
    try:
        search.glob_match("*.py", "a.py", match_basename=True)
    except NotImplementedError:
        monkeypatch.setattr(search, "glob_match", _simple_glob_match)


# ---------- 公共工具 ----------

def make_grep(tools_config, backend):
    ctx = ToolContext()
    ctx.rg_path = Path(RG) if backend == "rg" else None
    tool = {t.name: t for t in build_search_tools(tools_config, ctx)}["grep"]

    def run(**args):
        out = tool.invoke(args)
        return out.text if isinstance(out, ToolResult) else out

    run.tool = tool
    return run


@pytest.fixture(params=BACKENDS)
def grep(request, tools_config):
    return make_grep(tools_config, request.param)


def write(ws: Path, rel: str, content: str | bytes, mtime: int | None = None) -> Path:
    p = ws / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(content, bytes):
        p.write_bytes(content)
    else:
        p.write_bytes(content.encode("utf-8"))
    if mtime is not None:
        os.utime(p, (mtime, mtime))
    return p


# ---------- 输出模式 ----------

def test_files_with_matches_sorted_by_mtime(grep, workspace):
    write(workspace, "old.py", "hello\n", 1_000_000)
    write(workspace, "new.py", "hello\n", 3_000_000)
    write(workspace, "sub/mid.py", "hello\n", 2_000_000)
    write(workspace, "none.py", "bye\n", 4_000_000)
    assert grep(pattern="hello") == "new.py\nsub/mid.py\nold.py"


def test_content_format_context_and_separators(grep, workspace):
    write(workspace, "a.txt", "1\n2\nfoo\n4\n5\n6\n7\nfoo\n9\n", 2_000_000)
    write(workspace, "b.txt", "foo\n", 1_000_000)
    out = grep(pattern="foo", output_mode="content", context=1)
    assert out == ("a.txt-2- 2\na.txt:3: foo\na.txt-4- 4\n--\na.txt-7- 7\na.txt:8: foo\na.txt-9- 9\n"
                   "\n"
                   "b.txt:1: foo")


def test_content_overlapping_context_not_duplicated(grep, workspace):
    write(workspace, "a.txt", "x\nfoo\ny\nfoo\nz\n")
    out = grep(pattern="foo", output_mode="content", context=2)
    assert out == "a.txt-1- x\na.txt:2: foo\na.txt-3- y\na.txt:4: foo\na.txt-5- z"


def test_content_keeps_indentation(grep, workspace):
    write(workspace, "a.py", "def f():\n    return 1\n")
    assert grep(pattern="return", output_mode="content") == "a.py:2:     return 1"


def test_count_sorted_by_count(grep, workspace):
    write(workspace, "one.txt", "foo\n")
    write(workspace, "three.txt", "foo\nfoo bar foo\nfoo\n")
    write(workspace, "two.txt", "foo\nfoo\n")
    assert grep(pattern="foo", output_mode="count") == "three.txt: 3\ntwo.txt: 2\none.txt: 1"


def test_no_match(grep, workspace):
    write(workspace, "a.txt", "foo\n")
    assert grep(pattern="不存在的词") == "没有找到匹配的结果"


def test_ignore_case(grep, workspace):
    write(workspace, "a.txt", "Hello\n")
    assert grep(pattern="hello") == "没有找到匹配的结果"
    assert grep(pattern="hello", ignore_case=True, output_mode="content") == "a.txt:1: Hello"


# ---------- 多行、CRLF、编码 ----------

def test_multiline_every_spanned_line_is_a_match(grep, workspace):
    write(workspace, "a.py", "def f(\n    x,\n):\n    pass\n")
    out = grep(pattern=r"def f\(.*?\):", multiline=True, output_mode="content")
    assert out == "a.py:1: def f(\na.py:2:     x,\na.py:3: ):"
    assert grep(pattern=r"def f\(.*?\):", multiline=True, output_mode="count") == "a.py: 3"


def test_newline_in_pattern_requires_multiline(grep, workspace):
    write(workspace, "a.txt", "foo\nbar\n")
    assert "multiline=true" in grep(pattern=r"foo\nbar")
    assert grep(pattern=r"foo\nbar", multiline=True, output_mode="count") == "a.txt: 2"
    # 转义的反斜杠加字母 n 不是换行
    write(workspace, "b.txt", "C:\\new\n")
    assert grep(pattern=r"C:\\new", output_mode="content") == "b.txt:1: C:\\new"


@pytest.mark.parametrize("multiline", [False, True])
def test_crlf_dollar_anchor(grep, workspace, multiline):
    """CRLF 文件里 `foo$` 也能匹配（rg 用 --crlf，Python 改写锚点），输出里没有 \\r。"""
    write(workspace, "w.txt", b"foo\r\nbar foo\r\n")
    assert grep(pattern="foo$", output_mode="content", multiline=multiline) == "w.txt:1: foo\nw.txt:2: bar foo"
    assert grep(pattern="^bar", output_mode="content", multiline=multiline) == "w.txt:2: bar foo"


def test_utf8_bom_and_chinese(grep, workspace):
    write(workspace, "目录 a/说明.md", b"\xef\xbb\xbf# \xe6\xa0\x87\xe9\xa2\x98\nfoo \xe4\xb8\xad\xe6\x96\x87\n")
    assert grep(pattern="^#", output_mode="content") == "目录 a/说明.md:1: # 标题"
    assert grep(pattern="中文", output_mode="content") == "目录 a/说明.md:2: foo 中文"


def test_empty_file_and_trailing_newline(grep, workspace):
    """空文件没有行；末尾换行之后不算一行（`^$` 不会多报一行）。"""
    write(workspace, "empty.txt", "")
    write(workspace, "a.txt", "x\n\ny\n")
    assert grep(pattern="^$", output_mode="content") == "a.txt:2: "


# ---------- 过滤 ----------

def test_glob_and_type_both_apply(grep, workspace):
    write(workspace, "a.py", "foo\n", 3_000_000)
    write(workspace, "b.js", "foo\n", 2_000_000)
    write(workspace, "sub/c.py", "foo\n", 1_000_000)
    write(workspace, "sub/c.txt", "foo\n", 1_000_000)
    assert grep(pattern="foo", glob="*.py") == "a.py\nsub/c.py"
    assert grep(pattern="foo", type="py") == "a.py\nsub/c.py"
    assert grep(pattern="foo", type="PY") == "a.py\nsub/c.py"
    assert grep(pattern="foo", glob="c*", type="py") == "sub/c.py"   # 两个条件同时满足
    assert grep(pattern="foo", glob="*.py", type="js") == "没有找到匹配的结果"
    assert grep(pattern="foo", glob="*.{js,txt}") == "b.js\nsub/c.txt"


def test_unknown_type(grep, workspace):
    out = grep.tool.invoke({"pattern": "foo", "type": "cobol"})
    assert isinstance(out, ToolResult) and out.is_error
    assert "cobol" in out.text and "py" in out.text and "glob" in out.text


def test_explicit_file_ignores_filters(grep, workspace):
    write(workspace, "a.txt", "foo\n")
    assert grep(pattern="foo", path="a.txt", glob="*.py", output_mode="content") == "a.txt:1: foo"


def test_subdirectory_path(grep, workspace):
    write(workspace, "a.txt", "foo\n")
    write(workspace, "sub/b.txt", "foo\n")
    assert grep(pattern="foo", path="sub") == "sub/b.txt"


def test_skips_binary_oversized_and_git(grep, workspace, monkeypatch):
    write(workspace, "bin.dat", b"foo\x00bar\n")
    write(workspace, ".git/config", "foo\n")
    write(workspace, ".hidden.txt", "foo\n")
    write(workspace, "ok.txt", "foo\n")
    monkeypatch.setattr(search, "MAX_FILE_BYTES", 100)
    monkeypatch.setattr("mimir.tools.filesystem.MAX_FILE_BYTES", 100)
    write(workspace, "big.txt", "foo\n" * 100)
    assert sorted(grep(pattern="foo").splitlines()) == [".hidden.txt", "ok.txt"]


def test_explicit_binary_or_oversized_file_is_error(grep, workspace, monkeypatch):
    write(workspace, "bin.dat", b"foo\x00bar\n")
    out = grep.tool.invoke({"pattern": "foo", "path": "bin.dat"})
    assert isinstance(out, ToolResult) and out.is_error and "二进制" in out.text
    monkeypatch.setattr(search, "MAX_FILE_BYTES", 10)
    write(workspace, "big.txt", "foo\n" * 10)
    out = grep.tool.invoke({"pattern": "foo", "path": "big.txt"})
    assert isinstance(out, ToolResult) and out.is_error and "MB" in out.text


# ---------- 上限、长行 ----------

def test_max_results_files_mode(grep, workspace):
    for i in range(5):
        write(workspace, f"f{i}.txt", "foo\n", 1_000_000 + i)
    out = grep(pattern="foo", max_results=2)
    assert out.splitlines()[:2] == ["f4.txt", "f3.txt"]
    assert "共 5 个文件" in out and "只显示最近修改的 2 个" in out


def test_max_results_count_mode(grep, workspace):
    for i in range(3):
        write(workspace, f"f{i}.txt", "foo\n" * (i + 1))
    out = grep(pattern="foo", output_mode="count", max_results=1)
    assert out.splitlines()[0] == "f2.txt: 3" and "共 3 个文件有命中" in out


def test_max_results_content_counts_match_lines_only(grep, workspace):
    write(workspace, "a.txt", "foo\nx\nfoo\ny\nfoo\nz\n", 2_000_000)
    write(workspace, "b.txt", "foo\n", 1_000_000)
    out = grep(pattern="foo", output_mode="content", context=1, max_results=2)
    lines = out.splitlines()
    # 第 2 个命中行之后的上下文还在，第 3 个命中行和 b.txt 不显示
    assert lines[:4] == ["a.txt:1: foo", "a.txt-2- x", "a.txt:3: foo", "a.txt-4- y"]
    assert lines[4].startswith("...（共 4 个命中行，只显示前 2 个；") and len(lines) == 5


def test_long_line_clipped_around_match(grep, workspace):
    line = "a" * 1500 + "NEEDLE" + "b" * 1500
    write(workspace, "min.js", line + "\n")
    out = grep(pattern="NEEDLE", output_mode="content")
    content = out.split(": ", 1)[1]
    assert "NEEDLE" in content and content.startswith("…") and content.endswith("…")
    assert len(content) == search.GREP_LINE_MAX_CHARS + 2


# ---------- 错误 ----------

def test_regex_syntax_error(grep, workspace):
    write(workspace, "a.txt", "foo(\n")
    out = grep.tool.invoke({"pattern": "foo("})
    assert isinstance(out, ToolResult) and out.is_error
    assert out.text.startswith("错误：正则语法错误：")


@pytest.mark.parametrize("path", ["..", "../x", "/"])
def test_path_outside_workspace(grep, workspace, path):
    out = grep.tool.invoke({"pattern": "foo", "path": path})
    assert isinstance(out, ToolResult) and out.is_error and "超出工作目录" in out.text


def test_missing_path_and_empty_pattern(grep, workspace):
    out = grep.tool.invoke({"pattern": "foo", "path": "nope"})
    assert isinstance(out, ToolResult) and out.is_error and "不存在" in out.text
    out = grep.tool.invoke({"pattern": ""})
    assert isinstance(out, ToolResult) and out.is_error


def test_metadata_read_only(tools_config):
    t = {t.name: t for t in build_search_tools(tools_config)}["grep"]
    assert t.metadata["read_only"] is True and t.metadata["approval_default"] is False
    assert "{" in t.description or "转义" in str(t.args["pattern"])


# ---------- 两种后端逐字一致 ----------

CONSISTENCY_CASES = [
    {"pattern": "foo"},
    {"pattern": "foo", "output_mode": "content"},
    {"pattern": "foo", "output_mode": "content", "context": 2},
    {"pattern": "foo", "output_mode": "count"},
    {"pattern": r"^\s+return", "output_mode": "content"},
    {"pattern": "FOO", "ignore_case": True, "output_mode": "content"},
    {"pattern": r"def \w+\(", "type": "py", "output_mode": "content"},
    {"pattern": "foo", "glob": "*.{md,txt}", "output_mode": "count"},
    {"pattern": "foo", "glob": "src/**/*.py"},
    {"pattern": r"\(\s*\n\s*x", "multiline": True, "output_mode": "content"},
    {"pattern": "foo$", "output_mode": "content"},
    {"pattern": "中文", "output_mode": "content"},
    {"pattern": "foo", "path": "src", "output_mode": "content", "max_results": 3},
    {"pattern": "NEEDLE", "output_mode": "content"},
    {"pattern": "foo", "path": "notes.txt", "output_mode": "content"},
]


@needs_rg
@pytest.mark.parametrize("case", CONSISTENCY_CASES, ids=lambda c: json.dumps(c, ensure_ascii=False))
def test_backends_output_identical(tools_config, workspace, case):
    """同一组数据、同一组参数，rg 后端和 Python 后端的输出逐字一致（测试数据里不放 .gitignore 和 GBK 文件）。"""
    write(workspace, "src/app.py", "def main(\n    x,\n):\n    return foo(x)\n", 5_000_000)
    write(workspace, "src/pkg/util.py", "def helper():\n    return 'foo'\nFOO = 1\n", 4_000_000)
    write(workspace, "notes.txt", "foo\nbar\nfoo bar\n\n\nfoo\n", 3_000_000)
    write(workspace, "README.md", b"\xef\xbb\xbf# foo\r\n\xe4\xb8\xad\xe6\x96\x87 foo\r\n", 3_000_000)
    write(workspace, ".config/x.txt", "foo\n", 2_000_000)
    write(workspace, "min.js", "x" * 900 + "NEEDLE" + "y" * 900 + "\n", 1_000_000)
    write(workspace, "data.bin", b"foo\x00\x01\x02\n", 1_000_000)
    py = make_grep(tools_config, "python")(**case)
    rg = make_grep(tools_config, "rg")(**case)
    assert rg == py
    assert py != "没有找到匹配的结果"


@needs_rg
@pytest.mark.skipif(shutil.which("git") is None, reason="没有安装 git")
def test_rg_respects_gitignore(tools_config, workspace):
    subprocess.run(["git", "init", "-q"], cwd=workspace, check=True)
    write(workspace, ".gitignore", "build/\n*.log\n")
    write(workspace, "build/out.txt", "foo\n")
    write(workspace, "x.log", "foo\n")
    write(workspace, "a.txt", "foo\n")
    assert make_grep(tools_config, "rg")(pattern="foo") == "a.txt"


# ---------- rg 后端：退出码、超时（用一个假的 rg 脚本，不需要真的装 rg） ----------

def _summary() -> str:
    return json.dumps({"type": "summary", "data": {"stats": {}}})


def _match_event(path: Path, line_no: int, text: str) -> str:
    return json.dumps({"type": "match", "data": {
        "path": {"text": str(path)}, "lines": {"text": text + "\n"}, "line_number": line_no,
        "submatches": [{"match": {"text": text}, "start": 0, "end": len(text.encode())}]}})


def fake_rg(monkeypatch, tmp_path, body: str) -> None:
    script = tmp_path / "fake_rg.py"
    script.write_text("import sys, time\n" + body, encoding="utf-8")
    monkeypatch.setattr(search, "_rg_argv", lambda rg_path, target, opts: [sys.executable, str(script)])


def test_rg_exit_1_is_no_match(monkeypatch, tmp_path, workspace):
    fake_rg(monkeypatch, tmp_path, f"print({_summary()!r}); sys.exit(1)\n")
    out = grep_rg(Path("rg"), workspace, workspace, GrepOptions("foo"))
    assert out.error is None and out.files == [] and not out.timed_out


def test_rg_exit_2_regex_error(monkeypatch, tmp_path, workspace):
    fake_rg(monkeypatch, tmp_path,
            "sys.stderr.write('rg: regex parse error:\\n    (?:foo()\\nerror: unclosed group\\n'); sys.exit(2)\n")
    out = grep_rg(Path("rg"), workspace, workspace, GrepOptions("foo("))
    assert out.error.startswith("正则语法错误：regex parse error") and "unclosed group" in out.error


def test_rg_exit_2_other_error(monkeypatch, tmp_path, workspace):
    fake_rg(monkeypatch, tmp_path, "sys.stderr.write('rg: something broke\\n'); sys.exit(2)\n")
    out = grep_rg(Path("rg"), workspace, workspace, GrepOptions("foo"))
    assert out.error == "ripgrep 执行失败：something broke"


def test_rg_exit_2_after_search_keeps_results(monkeypatch, tmp_path, workspace):
    """个别文件读不了时 rg 也以 2 退出，但搜索照常完成（有 summary），结果照常返回。"""
    f = write(workspace, "a.txt", "foo\n")
    fake_rg(monkeypatch, tmp_path, f"print({_match_event(f, 1, 'foo')!r}); print({_summary()!r}); "
                                   "sys.stderr.write('rg: ./x: Permission denied\\n'); sys.exit(2)\n")
    out = grep_rg(Path("rg"), workspace, workspace, GrepOptions("foo"))
    assert out.error is None and [h.path for h in out.files] == [f]


def test_rg_cannot_start(workspace):
    out = grep_rg(workspace / "no-such-rg.exe", workspace, workspace, GrepOptions("foo"))
    assert out.error and "无法运行 ripgrep" in out.error


def test_rg_timeout_returns_partial(monkeypatch, tmp_path, workspace):
    f = write(workspace, "a.txt", "foo\n")
    fake_rg(monkeypatch, tmp_path, f"print({_match_event(f, 1, 'foo')!r}, flush=True); time.sleep(30)\n")
    out = grep_rg(Path("rg"), workspace, workspace, GrepOptions("foo", output_mode="content"), timeout=1)
    assert out.timed_out and out.error is None
    assert [(h.path, h.count, [ln.text for ln in h.lines]) for h in out.files] == [(f, 1, ["foo"])]
    text = search.format_grep(out, GrepOptions("foo", output_mode="content"), lambda p: p.name)
    assert text == "a.txt:1: foo\n...（搜索超时，结果不完整，请缩小 path 或加 glob 过滤）"


def test_rg_bytes_lines_decoded(monkeypatch, tmp_path, workspace):
    """内容不是合法 UTF-8 时 rg 给的是 base64 字节，按 utf-8 → gbk 的顺序解码；下标从字节换算成字符。"""
    f = write(workspace, "g.txt", "中文 foo\n".encode("gbk"))
    ev = json.dumps({"type": "match", "data": {
        "path": {"text": str(f)}, "lines": {"bytes": "1tDOxCBmb28K"}, "line_number": 1,
        "submatches": [{"match": {"text": "foo"}, "start": 5, "end": 8}]}})
    fake_rg(monkeypatch, tmp_path, f"print({ev!r}); print({_summary()!r})\n")
    out = grep_rg(Path("rg"), workspace, workspace, GrepOptions("foo", output_mode="content"))
    assert out.files[0].lines == [GrepLine(1, "中文 foo", True, [(3, 6)])]


# ---------- Python 后端：超时 ----------

def test_python_timeout(workspace):
    f = write(workspace, "a.txt", "foo\n")
    out = grep_python(workspace, [f], GrepOptions("foo"), timeout=0)
    assert out.timed_out and out.files == []
    assert search.format_grep(out, GrepOptions("foo"), str).startswith("搜索超时，没有找到结果")


def test_list_files_timeout(tools_config, workspace, monkeypatch):
    def slow(*a, **kw):
        raise subprocess.TimeoutExpired("git", 30)
    monkeypatch.setattr(search, "list_files", slow)
    assert make_grep(tools_config, "python")(pattern="foo").startswith("搜索超时")


# ---------- 内部函数 ----------

@pytest.mark.parametrize("pattern, text, expected", [
    ("a$", "a\r\nb", True),
    ("a$", "a\nb", True),
    ("a$", "ab", False),
    ("^b", "a\r\nb", True),
    ("^b", "a\rb", True),          # 单独的 \r 也算行结束（rg --crlf 的语义）
    (r"\$", "$", True),            # 转义过的不改
    ("[$]", "$", True),            # 字符类里的不改
    ("[^$]x", "ax", True),
    ("[]$]", "$", True),
    (r"[\]$]", "$", True),
])
def test_crlf_anchors(pattern, text, expected):
    assert bool(re.search(_crlf_anchors(pattern), text, re.M)) is expected


def test_crlf_anchors_never_between_cr_lf():
    assert [m.start() for m in re.finditer(_crlf_anchors("$"), "a\r\nb", re.M)] == [1, 4]


@pytest.mark.parametrize("glob, ok", [
    ("*.py", True), ("*.{ts,tsx}", True), ("test_*", True),
    ("", False), ("src/*.py", False), ("**/*.py", False), ("*.[ch]", False),
    ("a:b", False), ("{a,{b,c}}", False), ("{a", False), ("a}", False), ("a\\*", False),
])
def test_rg_prefilter_glob(glob, ok):
    assert _rg_prefilter_glob(glob) is ok


def test_rg_argv():
    rg, target = Path("rg"), Path("/ws")
    argv = _rg_argv(rg, target, GrepOptions("-x", glob="*.py", extensions=(".py",)))
    # extensions 和 glob 只交一个给 rg（rg 的多个 --type 之间是“或”），glob 靠解析时再过滤
    assert argv.count("--type-add") == 1 and "mimirtype:*.py" in argv and "mimirglob:*.py" not in argv
    assert argv[-4:] == ["--regexp", "-x", "--", str(target)]
    assert "--max-count" in argv and "--context" not in argv and "--no-config" in argv
    argv = _rg_argv(rg, target, GrepOptions("x", output_mode="content", context=2, glob="*.md", multiline=True))
    assert "mimirglob:*.md" in argv and "--context" in argv and "--multiline-dotall" in argv
    assert "--max-count" not in argv
    assert "--type" not in _rg_argv(rg, target, GrepOptions("x", glob="src/*.md"))


def test_take_lines():
    lines = [GrepLine(1, "a", True), GrepLine(2, "b", False), GrepLine(3, "c", False),
             GrepLine(4, "d", True), GrepLine(6, "f", False)]
    assert [ln.line_no for ln in _take_lines(lines, 1, 1)[0]] == [1, 2]
    assert [ln.line_no for ln in _take_lines(lines, 1, 5)[0]] == [1, 2, 3]   # 遇到下一个命中行就停
    assert _take_lines(lines, 5, 0)[1] == 2
    assert _take_lines(lines, 0, 2) == ([], 0)


def test_file_types_well_formed():
    assert 20 <= len(FILE_TYPES) <= 30
    for exts in FILE_TYPES.values():
        assert exts and all(e.startswith(".") for e in exts)
