"""Markdown Frontmatter：元数据解析、正文保留与格式错误。"""
from __future__ import annotations

import pytest

from mimir.frontmatter import parse_frontmatter


@pytest.mark.parametrize("text", ["", "普通正文\n", "# 标题\n\n---\n正文\n"])
def test_document_without_frontmatter_is_unchanged(text):
    assert parse_frontmatter(text) == ({}, text)


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_frontmatter_preserves_body_and_markdown_separators(newline):
    body = newline.join(["", "# 系统提示词", "", "---", "正文", ""])
    text = newline.join(["---", "name: reviewer", "tools: [read_file, grep]", "---", ""]) + body
    metadata, parsed_body = parse_frontmatter(text)
    assert metadata == {"name": "reviewer", "tools": ["read_file", "grep"]}
    assert parsed_body == body


def test_multiline_yaml_description():
    metadata, body = parse_frontmatter("---\ndescription: |\n  检查代码\n  ---\n  汇总证据\n---\n正文")
    assert metadata == {"description": "检查代码\n---\n汇总证据\n"}
    assert body == "正文"


def test_empty_frontmatter():
    assert parse_frontmatter("---\n---\n正文") == ({}, "正文")


@pytest.mark.parametrize("text, error", [
    ("---\ndescription: 未结束\n", "缺少结束分隔符"),
    ("---\ntools: [read_file\n---\n正文", "YAML 解析失败"),
    ("---\n- item\n---\n正文", "顶层必须是键值对"),
    ("---\nfalse\n---\n正文", "顶层必须是键值对"),
])
def test_malformed_frontmatter_raises_value_error(text, error):
    with pytest.raises(ValueError, match=error):
        parse_frontmatter(text)
