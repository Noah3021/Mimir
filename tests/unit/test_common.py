"""工具公共约定：ToolResult / fail、truncate_output、strip_ansi、sanitize_filename_part、set_meta。"""
from __future__ import annotations

import pytest
from langchain_core.tools import tool

from mimir.tools._common import (
    ToolResult,
    current_tool_call_id,
    fail,
    sanitize_filename_part,
    set_meta,
    strip_ansi,
    truncate_output,
)


def test_fail_adds_prefix_once():
    r = fail("文件不存在")
    assert isinstance(r, ToolResult) and r.is_error and r.text == "错误：文件不存在"
    assert fail("错误：已有前缀").text == "错误：已有前缀"


def test_short_text_untouched():
    assert truncate_output("abc", 10) == "abc"
    assert truncate_output("abc", 10, keep="head_tail") == "abc"


@pytest.mark.parametrize("limit", [40, 60, 200, 1000])
def test_head_never_exceeds_limit(limit):
    out = truncate_output("x" * 5000, limit)
    assert len(out) <= limit
    assert out.endswith("（输出过长，已截断，共 5000 字符）")


@pytest.mark.parametrize("n, limit", [(5000, 100), (5000, 1000), (12345, 999), (10**6, 8000)])
def test_head_tail_keeps_both_ends_within_limit(n, limit):
    text = "H" * 10 + "m" * (n - 20) + "T" * 10
    out = truncate_output(text, limit, keep="head_tail")
    assert len(out) <= limit
    assert out.startswith("H") and out.endswith("T")
    assert "…（省略 " in out
    head = out.split("\n…（省略 ")[0]
    tail = out.rsplit("字符）…\n", 1)[1]
    # 首尾约 3:7
    assert abs(len(head) / (len(head) + len(tail)) - 0.3) < 0.02
    omitted = int(out.split("…（省略 ")[1].split(" 字符")[0])
    assert len(head) + omitted + len(tail) == n


def test_spill_to_writes_full_text_and_respects_limit(tmp_path):
    target = tmp_path / "sub" / "out.txt"
    text = "H" * 20 + "line\n" * 1000 + "T" * 20
    limit = len(target.as_posix()) + 200
    out = truncate_output(text, limit, keep="head_tail", spill_to=target)
    assert target.read_text(encoding="utf-8") == text
    assert target.as_posix() in out
    assert len(out) <= limit
    assert out.startswith("H") and "T" in out


def test_spill_to_head_respects_limit(tmp_path):
    target = tmp_path / "out.log"
    text = "x" * 5000
    limit = len(target.as_posix()) + 150
    out = truncate_output(text, limit, keep="head", spill_to=target)
    assert target.read_text(encoding="utf-8") == text
    assert target.as_posix() in out
    assert len(out) <= limit


def test_spill_to_skipped_when_within_limit(tmp_path):
    target = tmp_path / "should_not_exist.log"
    assert truncate_output("short", 100, keep="head_tail", spill_to=target) == "short"
    assert not target.exists()


def test_spill_to_tiny_limit_still_keeps_path(tmp_path):
    target = tmp_path / "out.log"
    out = truncate_output("x" * 1000, 10, keep="head_tail", spill_to=target)
    assert target.as_posix() in out


def test_spill_to_failure_is_ignored(tmp_path):
    blocker = tmp_path / "file"
    blocker.write_text("x", encoding="utf-8")
    out = truncate_output("x" * 1000, 100, spill_to=blocker / "out.txt")  # 父路径是文件，写不进去
    assert "已截断" in out and "完整输出已保存" not in out


def test_strip_ansi():
    colored = "\x1b[31mFAIL\x1b[0m \x1b[1;32mOK\x1b[m"
    assert strip_ansi(colored) == "FAIL OK"
    osc = "\x1b]0;Window Title\x07hello\x1b]8;;https://example.com\x1b\\link\x1b]8;;\x1b\\"
    assert strip_ansi(osc) == "hellolink"
    assert strip_ansi("plain 中文 text") == "plain 中文 text"


@pytest.mark.parametrize("raw, expected", [
    ("call_abc-123.log", "call_abc-123.log"),
    ("a/b:c*d?e", "a_b_c_d_e"),
    ("...", "unknown"),
    ("", "unknown"),
    ("..abc..", "abc"),
])
def test_sanitize_filename_part(raw, expected):
    assert sanitize_filename_part(raw) == expected


def test_current_tool_call_id_contextvar():
    assert current_tool_call_id.get() == ""
    tok = current_tool_call_id.set("call-42")
    try:
        assert current_tool_call_id.get() == "call-42"
    finally:
        current_tool_call_id.reset(tok)
    assert current_tool_call_id.get() == ""


def test_set_meta_keeps_existing_metadata():
    @tool
    def t() -> str:
        """测试工具。"""
        return ""

    t.metadata = {"other": 1}
    preview = lambda args: "p"  # noqa: E731
    set_meta(t, read_only=False, approval_default=True, preview=preview)
    assert t.metadata == {"other": 1, "read_only": False, "approval_default": True, "preview": preview}
    set_meta(t, read_only=True)
    assert t.metadata["read_only"] is True and t.metadata["approval_default"] is False
