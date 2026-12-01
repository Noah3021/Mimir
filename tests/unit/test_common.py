"""工具公共约定：ToolResult / fail、truncate_output、set_meta。"""
from __future__ import annotations

import pytest
from langchain_core.tools import tool

from mimir.tools._common import ToolResult, fail, set_meta, truncate_output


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


def test_spill_to_writes_full_text(tmp_path):
    target = tmp_path / "sub" / "out.txt"
    text = "line\n" * 1000
    out = truncate_output(text, 100, keep="head_tail", spill_to=target)
    assert target.read_text(encoding="utf-8") == text
    assert str(target) in out


def test_spill_to_failure_is_ignored(tmp_path):
    blocker = tmp_path / "file"
    blocker.write_text("x", encoding="utf-8")
    out = truncate_output("x" * 1000, 100, spill_to=blocker / "out.txt")  # 父路径是文件，写不进去
    assert "已截断" in out and "完整输出已保存" not in out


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
