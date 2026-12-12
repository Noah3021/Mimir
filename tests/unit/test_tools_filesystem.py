"""文件工具：路径限制、读写、编辑、搜索。"""
from __future__ import annotations

import pytest

from mimir.tools import build_tools
from mimir.tools._common import ToolResult
from mimir.tools.context import ToolContext
from mimir.tools.filesystem import build_filesystem_tools
from mimir.tools.search import build_search_tools


@pytest.fixture
def fs(tools_config):
    return {t.name: t for t in build_filesystem_tools(tools_config)}


@pytest.fixture
def fs_ctx(tools_config):
    """带 ToolContext（含 FileTracker）的工具集，用于测试未读先改 / 外部修改检测。"""
    ctx = ToolContext()
    return {t.name: t for t in build_filesystem_tools(tools_config, ctx)}, ctx


def call(fs, name, **args):
    """调用工具并解包 ToolResult（与 graph._to_text 的解包方式一致），返回纯文本。"""
    out = fs[name].invoke(args)
    return out.text if isinstance(out, ToolResult) else out


def call_error(fs, name, **args) -> str:
    """调用工具，断言它返回的是可预期的失败（is_error 的 ToolResult，文字以“错误：”开头），返回文本。"""
    out = fs[name].invoke(args)
    assert isinstance(out, ToolResult) and out.is_error, out
    assert out.text.startswith("错误：")
    return out.text


# ---------- 路径限制 ----------

@pytest.mark.parametrize("name, extra", [
    ("read_file", {}),
    ("write_file", {"content": "x"}),
    ("edit_file", {"old_text": "a", "new_text": "b"}),
])
def test_relative_escape_rejected(fs, name, extra):
    """超出工作目录属于可预期的失败（第 3.3 节）：返回错误文字，不抛异常。"""
    assert "超出工作目录" in call_error(fs, name, path="../outside.txt", **extra)


def test_absolute_outside_rejected(fs, tmp_path):
    (tmp_path / "outside.txt").write_text("secret", encoding="utf-8")
    out = call_error(fs, "read_file", path=str(tmp_path / "outside.txt"))
    assert "超出工作目录" in out and "secret" not in out


def test_list_directory_escape_rejected(fs):
    assert "超出工作目录" in call_error(fs, "list_directory", path="..")


# ---------- read_file ----------

def test_read_with_line_numbers(fs, workspace):
    (workspace / "a.txt").write_text("a\nb\nc\n", encoding="utf-8")
    out = call(fs, "read_file", path="a.txt", start_line=2, max_lines=1)
    assert "    2 | b" in out
    assert "a" not in out.split("\n", 1)[1]
    assert "后面还有 1 行" in out


def test_read_gbk(fs, workspace):
    (workspace / "g.txt").write_bytes("中文内容".encode("gbk"))
    out = call(fs, "read_file", path="g.txt")
    assert "中文内容" in out and "gbk" in out


def test_read_missing(fs):
    assert "文件不存在" in call(fs, "read_file", path="nope.txt")


def test_read_binary_rejected(fs, workspace):
    (workspace / "b.bin").write_bytes(b"\x00\x01\x02")
    assert "二进制" in call_error(fs, "read_file", path="b.bin")


def test_read_too_large_rejected(fs, workspace, monkeypatch):
    monkeypatch.setattr("mimir.tools.filesystem.MAX_FILE_BYTES", 10)
    (workspace / "big.txt").write_text("x" * 20, encoding="utf-8")
    assert "过大" in call_error(fs, "read_file", path="big.txt")


# ---------- write_file ----------

def test_write_create_overwrite_append(fs, workspace):
    assert "已创建" in call(fs, "write_file", path="sub/dir/f.txt", content="one")
    f = workspace / "sub" / "dir" / "f.txt"
    assert f.read_text(encoding="utf-8") == "one"
    assert "已覆盖" in call(fs, "write_file", path="sub/dir/f.txt", content="two")
    assert "已追加" in call(fs, "write_file", path="sub/dir/f.txt", content="+3", append=True)
    assert f.read_text(encoding="utf-8") == "two+3"


def test_write_to_directory_rejected(fs, workspace):
    (workspace / "d").mkdir()
    assert "目标是目录" in call(fs, "write_file", path="d", content="x")


# ---------- edit_file ----------

def test_edit_unique(fs, workspace):
    (workspace / "e.py").write_text("x = 1\ny = 2\n", encoding="utf-8")
    call(fs, "read_file", path="e.py")  # 修改已有文件前必须先读
    assert "已修改" in call(fs, "edit_file", path="e.py", old_text="y = 2", new_text="y = 3")
    assert (workspace / "e.py").read_text(encoding="utf-8") == "x = 1\ny = 3\n"


def test_edit_ambiguous_and_replace_all(fs, workspace):
    (workspace / "e.py").write_text("a\na\n", encoding="utf-8")
    call(fs, "read_file", path="e.py")  # 修改已有文件前必须先读
    assert "出现了 2 次" in call(fs, "edit_file", path="e.py", old_text="a", new_text="b")
    assert (workspace / "e.py").read_text(encoding="utf-8") == "a\na\n"
    assert "已修改" in call(fs, "edit_file", path="e.py", old_text="a", new_text="b", replace_all=True)
    assert (workspace / "e.py").read_text(encoding="utf-8") == "b\nb\n"


def test_edit_replace_all_overlapping_matches(fs, workspace):
    """old_text 自身存在重叠可能时（如 \"aa\" 在 \"aaaa\" 里出现两次但首尾相接），
    replace_all 必须按不重叠扫描处理，不能把前一次替换写入的内容又吃掉。
    回归测试：_match_positions 曾经用 start = idx + 1 继续找，会把重叠位置也记录进去
    （如 [0, 1, 2]），导致 _apply_edits 把 \"aaaa\" 错误地改成 \"b\" 而不是 \"bb\"。"""
    (workspace / "o.txt").write_text("aaaa\n", encoding="utf-8")
    call(fs, "read_file", path="o.txt")  # 修改已有文件前必须先读
    assert "已修改" in call(fs, "edit_file", path="o.txt", old_text="aa", new_text="b", replace_all=True)
    assert (workspace / "o.txt").read_text(encoding="utf-8") == "bb\n"


def test_edit_replace_all_overlapping_matches_odd_remainder(fs, workspace):
    """重叠模式下，不重叠扫描会在末尾留下不足一次匹配的字符，应原样保留。"""
    (workspace / "o2.txt").write_text("aaaaa\n", encoding="utf-8")  # 5 个 a
    call(fs, "read_file", path="o2.txt")  # 修改已有文件前必须先读
    assert "已修改" in call(fs, "edit_file", path="o2.txt", old_text="aa", new_text="b", replace_all=True)
    # 不重叠扫描：位置 0-1 匹配、位置 2-3 匹配，位置 4 剩一个 a 不够一次匹配，原样保留
    assert (workspace / "o2.txt").read_text(encoding="utf-8") == "bba\n"


def test_edit_not_found_and_empty(fs, workspace):
    (workspace / "e.py").write_text("a\n", encoding="utf-8")
    call(fs, "read_file", path="e.py")  # 修改已有文件前必须先读
    assert "未找到" in call(fs, "edit_file", path="e.py", old_text="zzz", new_text="b")
    assert "不能为空" in call(fs, "edit_file", path="e.py", old_text="", new_text="b")
    assert "文件不存在" in call(fs, "edit_file", path="nope.py", old_text="a", new_text="b")


def test_edit_crlf_compat(fs, workspace):
    (workspace / "w.txt").write_bytes(b"a\r\nb\r\nc\r\n")
    call(fs, "read_file", path="w.txt")  # 修改已有文件前必须先读
    assert "已修改" in call(fs, "edit_file", path="w.txt", old_text="a\nb", new_text="x\ny")
    assert (workspace / "w.txt").read_bytes() == b"x\r\ny\r\nc\r\n"


def test_edit_does_not_add_bom(fs, workspace):
    (workspace / "u.txt").write_bytes("中文 a\n".encode())
    assert "utf-8，" in call(fs, "read_file", path="u.txt")
    call(fs, "edit_file", path="u.txt", old_text="a", new_text="b")
    assert (workspace / "u.txt").read_bytes() == "中文 b\n".encode()


def test_edit_keeps_existing_bom(fs, workspace):
    (workspace / "bom.txt").write_bytes(b"\xef\xbb\xbfa\n")
    call(fs, "read_file", path="bom.txt")  # 修改已有文件前必须先读
    call(fs, "edit_file", path="bom.txt", old_text="a", new_text="b")
    assert (workspace / "bom.txt").read_bytes() == b"\xef\xbb\xbfb\n"


def test_edit_keeps_gbk(fs, workspace):
    (workspace / "g.txt").write_bytes("你好世界".encode("gbk"))
    call(fs, "read_file", path="g.txt")  # 修改已有文件前必须先读
    call(fs, "edit_file", path="g.txt", old_text="世界", new_text="朋友")
    assert (workspace / "g.txt").read_bytes().decode("gbk") == "你好朋友"


# ---------- glob / grep（取代已移除的 search_files）/ list_directory ----------

@pytest.fixture
def tree(workspace):
    files = {"a.py": "hello world\n", "b.md": "hello md\n", "sub/c.py": "nothing\nHELLO again\n",
             ".git/x.py": "hello\n", "node_modules/y.py": "hello\n"}
    for rel, text in files.items():
        p = workspace / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
    return workspace


@pytest.fixture
def search(tools_config):
    """glob / grep，不用 rg（工作目录也不是 git 仓库）：走 os.walk + SKIP_DIRS 和 Python 后端。"""
    return {t.name: t for t in build_search_tools(tools_config, ToolContext())}


def test_search_files_removed(fs, tools_config):
    """search_files 已移除（需求文档第 4.7 节），文件名查找用 glob，内容搜索用 grep。"""
    assert "search_files" not in fs
    assert "search_files" not in {t.name for t in build_tools(tools_config)}


def test_search_by_pattern(search, tree):
    """原 search_files(pattern=...) 的用例，改用 glob。"""
    out = call(search, "glob", pattern="**/*.py")
    assert "a.py" in out and "sub/c.py" in out
    assert ".git" not in out and "node_modules" not in out
    assert "b.md" not in out


def test_search_by_keyword(search, tree):
    """原 search_files(keyword=...) 的用例，改用 grep（原来不区分大小写，现在要显式 ignore_case）。"""
    out = call(search, "grep", pattern="hello", output_mode="content", ignore_case=True)
    assert "a.py:1: hello world" in out
    assert "sub/c.py:2: HELLO again" in out
    assert ".git" not in out and "node_modules" not in out


def test_search_limit_and_empty(search, tree):
    assert "只显示最近修改的 1 个" in call(search, "grep", pattern="hello", max_results=1)
    assert call(search, "grep", pattern="不存在的词") == "没有找到匹配的结果"


def test_list_directory(fs, tree):
    out = call(fs, "list_directory")
    assert "[D] sub/" in out and "[F] a.py" in out
    assert ".git" not in out
    assert ".git" in call(fs, "list_directory", show_hidden=True)
    assert "不是目录" in call(fs, "list_directory", path="a.py")


# ---------- FileTracker 集成 ----------

def test_write_without_read_rejected_via_tool(fs_ctx, workspace):
    fs, _ = fs_ctx
    (workspace / "a.txt").write_text("v1", encoding="utf-8")
    out = call(fs, "write_file", path="a.txt", content="v2")
    assert "请先用 read_file 读取" in out
    assert (workspace / "a.txt").read_text(encoding="utf-8") == "v1"  # 未写入


def test_write_after_read_succeeds(fs_ctx, workspace):
    fs, _ = fs_ctx
    (workspace / "a.txt").write_text("v1", encoding="utf-8")
    call(fs, "read_file", path="a.txt")
    assert "已覆盖" in call(fs, "write_file", path="a.txt", content="v2")
    assert (workspace / "a.txt").read_text(encoding="utf-8") == "v2"


def test_edit_without_read_rejected_via_tool(fs_ctx, workspace):
    fs, _ = fs_ctx
    (workspace / "e.py").write_text("x = 1\n", encoding="utf-8")
    out = call(fs, "edit_file", path="e.py", old_text="x = 1", new_text="x = 2")
    assert "请先用 read_file 读取" in out
    assert (workspace / "e.py").read_text(encoding="utf-8") == "x = 1\n"


def test_edit_after_external_modification_rejected(fs_ctx, workspace):
    fs, _ = fs_ctx
    p = workspace / "e.py"
    p.write_text("x = 1\n", encoding="utf-8")
    call(fs, "read_file", path="e.py")
    import time
    time.sleep(0.01)
    p.write_text("x = 9\n", encoding="utf-8")  # 外部修改
    out = call(fs, "edit_file", path="e.py", old_text="x = 1", new_text="x = 2")
    assert "在你读取之后被修改过" in out


def test_new_file_write_does_not_require_read(fs_ctx, workspace):
    fs, _ = fs_ctx
    assert "已创建" in call(fs, "write_file", path="new.txt", content="hi")


def test_consecutive_edits_without_reread(fs_ctx, workspace):
    """写入后更新登记，连续多次 edit 不需要每次都重读。"""
    fs, _ = fs_ctx
    (workspace / "e.py").write_text("a\n", encoding="utf-8")
    call(fs, "read_file", path="e.py")
    assert "已修改" in call(fs, "edit_file", path="e.py", old_text="a", new_text="b")
    assert "已修改" in call(fs, "edit_file", path="e.py", old_text="b", new_text="c")  # 不重读也能成功


# ---------- read_file 的长行截断与相近文件名提示 ----------

def test_read_long_line_truncated(fs, workspace, monkeypatch):
    monkeypatch.setattr("mimir.tools.filesystem.DEFAULT_READ_MAX_LINE_CHARS", 50)
    long_line = "x" * 5000
    (workspace / "long.txt").write_text(long_line + "\n", encoding="utf-8")
    out = call(fs, "read_file", path="long.txt")
    assert "该行共 5000 字符" in out


def test_read_missing_suggests_similar(fs, workspace):
    (workspace / "config.yaml").write_text("x: 1\n", encoding="utf-8")
    out = call(fs, "read_file", path="confg.yaml")
    assert "你是不是要找" in out and "config.yaml" in out


# ---------- write_file 覆盖已有文件保留编码/BOM/换行 ----------

def test_write_overwrite_keeps_gbk(fs_ctx, workspace):
    fs, _ = fs_ctx
    p = workspace / "g.txt"
    p.write_bytes("你好".encode("gbk"))
    call(fs, "read_file", path="g.txt")
    call(fs, "write_file", path="g.txt", content="再见")
    assert p.read_bytes().decode("gbk") == "再见"


def test_write_overwrite_keeps_bom_and_crlf(fs_ctx, workspace):
    fs, _ = fs_ctx
    p = workspace / "bom.txt"
    p.write_bytes(b"\xef\xbb\xbfline1\r\nline2\r\n")
    call(fs, "read_file", path="bom.txt")
    call(fs, "write_file", path="bom.txt", content="x\ny\n")
    assert p.read_bytes() == b"\xef\xbb\xbfx\r\ny\r\n"


# ---------- multi_edit ----------

def test_multi_edit_chained_matching(fs, workspace):
    """第 k 项的 old_text 在前 k-1 项改完之后的文本里匹配。"""
    (workspace / "m.py").write_text("a\n", encoding="utf-8")
    call(fs, "read_file", path="m.py")  # 修改已有文件前必须先读
    out = call(fs, "multi_edit", path="m.py", edits=[
        {"old_text": "a", "new_text": "b"},
        {"old_text": "b", "new_text": "c"},
    ])
    assert "已完成 multi_edit" in out
    assert (workspace / "m.py").read_text(encoding="utf-8") == "c\n"


def test_multi_edit_any_failure_writes_nothing(fs, workspace):
    (workspace / "m.py").write_text("a\nb\n", encoding="utf-8")
    call(fs, "read_file", path="m.py")  # 修改已有文件前必须先读
    out = call(fs, "multi_edit", path="m.py", edits=[
        {"old_text": "a", "new_text": "x"},
        {"old_text": "zzz", "new_text": "y"},  # 第二项找不到
    ])
    assert "第 2 项失败" in out and "文件未做任何修改" in out
    assert (workspace / "m.py").read_text(encoding="utf-8") == "a\nb\n"


def test_multi_edit_empty_and_too_many(fs, workspace):
    (workspace / "m.py").write_text("a\n", encoding="utf-8")
    assert "不能为空" in call(fs, "multi_edit", path="m.py", edits=[])
    too_many = [{"old_text": f"{i}", "new_text": f"{i}x"} for i in range(51)]
    assert "最多 50 项" in call(fs, "multi_edit", path="m.py", edits=too_many)


# ---------- 审批预览 ----------

def test_write_preview_diff_for_overwrite(fs, workspace):
    (workspace / "p.txt").write_text("old\n", encoding="utf-8")
    call(fs, "read_file", path="p.txt")  # 修改已有文件前必须先读
    preview = fs["write_file"].metadata["preview"]
    diff = preview({"path": "p.txt", "content": "new\n"})
    assert "-old" in diff and "+new" in diff


def test_write_preview_new_file_shows_content(fs, workspace):
    preview = fs["write_file"].metadata["preview"]
    out = preview({"path": "new.txt", "content": "line1\nline2"})
    assert "line1" in out and "line2" in out


def test_edit_preview_diff(fs, workspace):
    (workspace / "e.py").write_text("x = 1\n", encoding="utf-8")
    call(fs, "read_file", path="e.py")  # 修改已有文件前必须先读
    preview = fs["edit_file"].metadata["preview"]
    diff = preview({"path": "e.py", "old_text": "x = 1", "new_text": "x = 2"})
    assert "-x = 1" in diff and "+x = 2" in diff


def test_edit_preview_failure_reported(fs, workspace):
    (workspace / "e.py").write_text("x = 1\n", encoding="utf-8")
    call(fs, "read_file", path="e.py")  # 修改已有文件前必须先读
    preview = fs["edit_file"].metadata["preview"]
    out = preview({"path": "e.py", "old_text": "zzz", "new_text": "x = 2"})
    assert "预计会失败" in out


def test_multi_edit_preview_diff(fs, workspace):
    (workspace / "m.py").write_text("a\n", encoding="utf-8")
    call(fs, "read_file", path="m.py")  # 修改已有文件前必须先读
    preview = fs["multi_edit"].metadata["preview"]
    diff = preview({"path": "m.py", "edits": [{"old_text": "a", "new_text": "b"}]})
    assert "-a" in diff and "+b" in diff


# ---------- 原子写入 ----------

def test_atomic_write_failure_leaves_original_untouched(fs, workspace, monkeypatch):
    """模拟写入临时文件中途失败：原文件内容不受影响。"""
    p = workspace / "a.txt"
    p.write_text("original", encoding="utf-8")
    call(fs, "read_file", path="a.txt")  # 修改已有文件前必须先读

    import os as os_module
    real_replace = os_module.replace

    def boom(*a, **kw):
        raise OSError("磁盘已满（模拟）")

    monkeypatch.setattr("mimir.tools.filesystem.os.replace", boom)
    with pytest.raises(OSError, match="磁盘已满"):
        call(fs, "write_file", path="a.txt", content="new content")
    assert p.read_text(encoding="utf-8") == "original"
    monkeypatch.setattr("mimir.tools.filesystem.os.replace", real_replace)


# ---------- edit_file 最接近位置提示 ----------

def test_edit_closest_match_hint_on_indent_diff(fs, workspace):
    """用 tab 缩进的源文件 + 空格缩进的 old_text：两者不是互为子串关系，必须走最接近匹配提示。"""
    (workspace / "e.py").write_text("def f():\n\treturn 1\n", encoding="utf-8")
    call(fs, "read_file", path="e.py")  # 修改已有文件前必须先读
    out = call(fs, "edit_file", path="e.py", old_text="    return 1", new_text="    return 2")
    assert "最接近的是第" in out and "相似度" in out


# ---------- 改动片段行号正确性（审查发现的回归） ----------

def test_edit_snippet_line_numbers_shift_with_line_count_change(fs, workspace):
    """replace_all 把单行换成 3 行后，第二处匹配的行号要按插入的行数正确偏移。"""
    lines = [f"L{i}" for i in range(1, 31)]
    lines[19] = "TARGET"  # 第 20 行
    lines[21] = "TARGET"  # 第 22 行
    (workspace / "e.py").write_text("\n".join(lines) + "\n", encoding="utf-8")
    call(fs, "read_file", path="e.py")  # 修改已有文件前必须先读
    out = call(fs, "edit_file", path="e.py", old_text="TARGET", new_text="X\nY\nZ", replace_all=True)
    new_lines = (workspace / "e.py").read_text(encoding="utf-8").splitlines()
    assert new_lines[19:22] == ["X", "Y", "Z"]      # 第一处：20-22 行
    assert new_lines[23:26] == ["X", "Y", "Z"]      # 第二处：原第 22 行，因前面插入 2 行而下移到 24-26 行
    assert "共 2 处改动" in out


def test_multi_edit_snippet_line_numbers_shift_across_edits(fs, workspace):
    """第一项改动产生的行数变化要反映到后续已记录的（更靠前的）改动片段行号上。"""
    lines = [f"L{i}" for i in range(1, 31)]
    lines[4] = "INSERT_HERE"   # 第 5 行
    lines[19] = "TARGET2"      # 第 20 行
    (workspace / "m.py").write_text("\n".join(lines) + "\n", encoding="utf-8")
    call(fs, "read_file", path="m.py")  # 修改已有文件前必须先读
    out = call(fs, "multi_edit", path="m.py", edits=[
        {"old_text": "TARGET2", "new_text": "first change"},   # 第 20 行：先改
        {"old_text": "INSERT_HERE", "new_text": "a\nb"},        # 第 5 行：再插入 1 行，第一项整体下移
    ])
    new_lines = (workspace / "m.py").read_text(encoding="utf-8").splitlines()
    # 第二项编辑在第 5 行插入了 1 行，第一项改动原本在第 20 行，现在下移到第 21 行
    assert new_lines[20] == "first change"
    assert "21 | first change" in out  # 片段展示的行号已跟随偏移，而不是停留在旧的第 20 行
    assert "共 2 处改动" in out


# ---------- append 不应把未读文件标记为已读（审查发现的回归） ----------

def test_append_does_not_mark_unread_file_as_tracked(fs_ctx, workspace):
    fs, ctx = fs_ctx
    p = workspace / "a.txt"
    p.write_text("v1", encoding="utf-8")
    assert "已追加" in call(fs, "write_file", path="a.txt", content="+x", append=True)
    # 追加不要求先读，但也不能因此被登记成“已读”；随后一次覆盖应仍被拒绝
    out = call(fs, "write_file", path="a.txt", content="v2")
    assert "请先用 read_file 读取" in out


def test_append_after_external_modification_does_not_refresh_stale_registration(fs_ctx, workspace):
    """读过的文件被外部改过之后，追加一次不应把过期保护刷新掉。"""
    fs, ctx = fs_ctx
    p = workspace / "a.txt"
    p.write_text("v1", encoding="utf-8")
    call(fs, "read_file", path="a.txt")
    import time
    time.sleep(0.01)
    p.write_text("external change", encoding="utf-8")
    call(fs, "write_file", path="a.txt", content="+x", append=True)
    out = call(fs, "write_file", path="a.txt", content="v2")
    assert "在你读取之后被修改过" in out


# ---------- 错误信息使用相对路径（审查发现的回归） ----------

def test_write_without_read_error_uses_relative_path(fs_ctx, workspace):
    fs, _ = fs_ctx
    (workspace / "sub" / "a.txt").parent.mkdir(parents=True, exist_ok=True)
    (workspace / "sub" / "a.txt").write_text("v1", encoding="utf-8")
    out = call(fs, "write_file", path="sub/a.txt", content="v2")
    assert "sub/a.txt" in out
    assert str(workspace) not in out  # 不应泄露绝对路径


def test_edit_after_external_modification_error_uses_relative_path(fs_ctx, workspace):
    fs, _ = fs_ctx
    (workspace / "sub").mkdir()
    p = workspace / "sub" / "e.py"
    p.write_text("x = 1\n", encoding="utf-8")
    call(fs, "read_file", path="sub/e.py")
    import time
    time.sleep(0.01)
    p.write_text("x = 9\n", encoding="utf-8")
    out = call(fs, "edit_file", path="sub/e.py", old_text="x = 1", new_text="x = 2")
    assert "sub/e.py" in out
    assert str(workspace) not in out


# ---------- 截断不应二次超限（审查发现的回归，见 test_common.py 的专项测试） ----------

def test_truncated_output_never_exceeds_limit(fs, workspace):
    """list_directory / glob / grep 走的 truncate_output 真正守住 max_output_chars，不再二次截断。"""
    from mimir.tools._common import truncate_output
    out = truncate_output("x" * 1000, 200, keep="head")
    assert len(out) <= 200


# ---------- 阶段 1 审查发现的 bug 的回归测试 ----------

def test_closest_match_hint_for_long_old_text(fs, workspace):
    """old_text 超过 200 字符时 SequenceMatcher 的 autojunk 会把空格、数字当噪声，
    只差缩进的 20 行代码相似度被压到 0.36，提示出不来。关掉 autojunk 后应能给出提示和正确行号。"""
    lines = [f"    value_{i} = compute({i}, {i * 7})" for i in range(300)]
    (workspace / "big.py").write_text("\n".join(lines) + "\n", encoding="utf-8")
    call(fs, "read_file", path="big.py")
    old = "\n".join(f"  value_{i} = compute({i}, {i * 7})" for i in range(100, 120))
    assert len(old) > 200
    out = call(fs, "edit_file", path="big.py", old_text=old, new_text="x")
    assert "最接近的是第 101-120 行" in out


def test_multi_edit_replace_all_string_false_is_false(fs, workspace):
    """replace_all 传字符串 "false" 时应按 False 处理（以前 bool("false") 为 True，两处都被改掉）。"""
    (workspace / "a.txt").write_text("x\nx\n", encoding="utf-8")
    call(fs, "read_file", path="a.txt")
    out = call(fs, "multi_edit", path="a.txt", edits=[{"old_text": "x", "new_text": "y", "replace_all": "false"}])
    assert "出现了 2 次" in out
    assert (workspace / "a.txt").read_text(encoding="utf-8") == "x\nx\n"
    preview = fs["multi_edit"].metadata["preview"]
    assert "出现了 2 次" in preview({"path": "a.txt", "edits": [{"old_text": "x", "new_text": "y",
                                                                  "replace_all": "false"}]})


def test_multi_edit_schema_describes_edit_fields(fs):
    """发给模型的 schema 里，edits 每一项要写明字段，而不是一个空的 object。"""
    schema = fs["multi_edit"].tool_call_schema.model_json_schema()
    text = str(schema)
    assert "old_text" in text and "new_text" in text and "replace_all" in text


def test_multi_edit_preview_invalid_edits_reported(fs, workspace):
    (workspace / "a.txt").write_text("x\n", encoding="utf-8")
    call(fs, "read_file", path="a.txt")
    preview = fs["multi_edit"].metadata["preview"]
    assert "预计会失败" in preview({"path": "a.txt", "edits": [{"new_text": "y"}]})  # 缺 old_text


def test_extra_read_dir_readable_not_writable(tools_config, workspace, tmp_path):
    """只读放行目录（阶段 3 的 tool-output）：read_file 能读、表头用绝对路径；写工具一律拒绝。"""
    out_dir = tmp_path / "tool-output"
    out_dir.mkdir()
    f = out_dir / "run1.txt"
    f.write_text("full output\n", encoding="utf-8")
    fs = {t.name: t for t in build_filesystem_tools(tools_config, extra_read_dirs=[out_dir])}
    out = call(fs, "read_file", path=str(f))
    assert "full output" in out and f.resolve().as_posix() in out
    assert "超出工作目录" in call_error(fs, "write_file", path=str(f), content="x")
    assert "超出工作目录" in call_error(fs, "edit_file", path=str(f), old_text="full", new_text="x")
    assert "超出工作目录" in call_error(fs, "multi_edit", path=str(f),
                                       edits=[{"old_text": "full", "new_text": "x"}])
    assert f.read_text(encoding="utf-8") == "full output\n"


def test_build_tools_without_ctx_still_tracks_reads(tools_config, workspace):
    """build_tools 不传 ctx 时也要新建 ToolContext，不能把未读先改检查整个跳过。"""
    from mimir.tools import build_tools
    tools = {t.name: t for t in build_tools(tools_config)}
    (workspace / "b.txt").write_text("old\n", encoding="utf-8")
    assert "请先用 read_file 读取" in call(tools, "write_file", path="b.txt", content="new\n")
    assert (workspace / "b.txt").read_text(encoding="utf-8") == "old\n"


def test_build_tools_allows_reading_shell_output_dir_only(tools_config, tmp_path):
    """build_tools 把 cfg.shell_output_dir 放行给 read_file / grep 只读，写工具仍拒绝。"""
    import dataclasses

    from mimir.tools import build_tools

    out_dir = tmp_path / "tool-output"
    out_dir.mkdir()
    log = out_dir / "sess" / "call1.log"
    log.parent.mkdir()
    log.write_text("alpha\nNEEDLE_LINE\nomega\n", encoding="utf-8")

    cfg = dataclasses.replace(tools_config, shell_output_dir=out_dir)
    tools = {t.name: t for t in build_tools(cfg)}
    assert "NEEDLE_LINE" in call(tools, "read_file", path=str(log))
    assert "NEEDLE_LINE" in call(tools, "grep", pattern="NEEDLE_LINE", path=str(log), output_mode="content")
    assert "超出工作目录" in call_error(tools, "write_file", path=str(log), content="hack")
    assert "超出工作目录" in call_error(tools, "edit_file", path=str(log), old_text="alpha", new_text="beta")


def test_gbk_unencodable_char_is_expected_failure(fs, workspace):
    """GBK 文件写入 GBK 无法表示的字符：返回 is_error 的 ToolResult，文件不变，不残留临时文件。"""
    p = workspace / "g.txt"
    p.write_bytes("中文\n".encode("gbk"))
    call(fs, "read_file", path="g.txt")
    for name, args, line in [("edit_file", {"old_text": "中文", "new_text": "中文😀"}, 1),
                             ("write_file", {"content": "中文😀\n"}, 1),
                             ("write_file", {"content": "😀", "append": True}, 2)]:
        out = fs[name].invoke({"path": "g.txt", **args})
        assert isinstance(out, ToolResult) and out.is_error, name
        assert out.text.startswith("错误：") and "gbk" in out.text and f"第 {line} 行" in out.text
        assert p.read_bytes() == "中文\n".encode("gbk")
        assert "预计会失败" in fs[name].metadata["preview"]({"path": "g.txt", **args})
    assert [x.name for x in workspace.iterdir()] == ["g.txt"]  # 没有残留 .tmp


# ---------- 阶段 1 与需求文档对齐的补充 ----------

def test_closest_match_explains_indent_difference(fs, workspace):
    """需求文档第 4.3 节第 3 条：提示里写出差异在哪（缩进几个空格 / tab）。"""
    (workspace / "e.py").write_text("def f():\n        return 1\n", encoding="utf-8")
    call(fs, "read_file", path="e.py")
    out = call(fs, "edit_file", path="e.py", old_text="def f():\n    return 1", new_text="x")
    assert "最接近的是第 1-2 行" in out
    assert "old_text 第 2 行（文件第 2 行）的缩进是4 个空格，文件里是8 个空格" in out


@pytest.mark.parametrize("given, actual, expected", [
    ("\tx = 1", "    x = 1", "缩进是1 个 tab，文件里是4 个空格"),
    ("x = 1 ", "x = 1", "行尾空白不同"),
    ("x  = 1", "x = 1", "行内的空白不同"),
    ("x = 1", "x = 2", "内容不同，文件里是 'x = 2'，你提供的是 'x = 1'"),
])
def test_explain_difference_kinds(given, actual, expected):
    from mimir.tools.filesystem import _explain_difference
    assert expected in _explain_difference(["a", given], ["a", actual], 10)
    assert "（文件第 11 行）" in _explain_difference(["a", given], ["a", actual], 10)


def test_explain_difference_counts_multiple_lines():
    from mimir.tools.filesystem import _explain_difference
    msg = _explain_difference(["  a", "  b", "c"], ["    a", "    b", "c"], 1)
    assert msg.startswith("old_text 第 1 行") and "（共 2 行不同）" in msg


def test_read_directory_suggests_list_directory(fs, workspace):
    (workspace / "sub").mkdir()
    assert "请使用 list_directory" in call_error(fs, "read_file", path="sub")


def test_read_missing_suggests_similar_directory_with_slash(fs, workspace):
    (workspace / "tools").mkdir()
    out = call_error(fs, "read_file", path="tool.py")
    assert "tools/" in out


def test_read_empty_file(fs, workspace):
    (workspace / "empty.txt").write_text("", encoding="utf-8")
    assert "文件为空" in call(fs, "read_file", path="empty.txt")


def test_write_binary_or_too_large_existing_file_is_expected_failure(fs, workspace, monkeypatch):
    (workspace / "b.bin").write_bytes(b"\x00\x01")
    call_error(fs, "read_file", path="b.bin")
    assert "二进制" in call_error(fs, "write_file", path="b.bin", content="x", append=True)


def test_write_preview_new_file_and_append_headers(fs, workspace):
    preview = fs["write_file"].metadata["preview"]
    content = "\n".join(f"line{i}" for i in range(50))
    out = preview({"path": "new.txt", "content": content})
    assert out.splitlines()[0] == "新建 new.txt（50 行）"
    assert "line39" in out and "line40" not in out and "只显示前 40 行" in out
    (workspace / "log.txt").write_text("old\n", encoding="utf-8")
    assert preview({"path": "log.txt", "content": "a\nb\n", "append": True}).startswith("追加 2 行到 log.txt 末尾")


def test_metadata_approval_default(fs):
    """需求文档第 3.1 节：写工具 approval_default 为 True，只读工具为 False。"""
    for name in ("write_file", "edit_file", "multi_edit"):
        assert fs[name].metadata["approval_default"] is True and fs[name].metadata["read_only"] is False
    for name in ("read_file", "list_directory"):
        assert fs[name].metadata["approval_default"] is False and fs[name].metadata["read_only"] is True
