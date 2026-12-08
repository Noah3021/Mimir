"""Markdown 文档的 YAML Frontmatter 解析。"""
from __future__ import annotations

from typing import Any

import yaml


def parse_frontmatter(text: str) -> tuple[dict[str, Any], str]:
    """返回元数据与原样保留的正文；没有 Frontmatter 时元数据为空，格式错误时抛出 ValueError。"""
    lines = text.splitlines(keepends=True)
    if not lines or lines[0].rstrip("\r\n") != "---":
        return {}, text
    for end in range(1, len(lines)):
        if lines[end].rstrip("\r\n") != "---":
            continue
        try:
            metadata = yaml.safe_load("".join(lines[1:end]))
        except yaml.YAMLError as e:
            raise ValueError(f"Frontmatter YAML 解析失败：{e}") from e
        if metadata is None:
            metadata = {}
        if not isinstance(metadata, dict):
            raise ValueError("Frontmatter 顶层必须是键值对")
        return metadata, "".join(lines[end + 1:])
    raise ValueError("Frontmatter 缺少结束分隔符 ---")
