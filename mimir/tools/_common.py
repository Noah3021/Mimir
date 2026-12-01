"""工具公共约定：结果类型、输出截断、错误构造、元数据标记。

收拢截断逻辑，取代各工具内部手写的 _truncate。
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from langchain_core.tools import BaseTool


@dataclass
class ToolResult:
    """工具的结构化返回值。

    text: 返回给模型的文本。
    is_error: 是否为“可预期的失败”（参数不合法、文件不存在、未读先改等）。
        tools_node 据此把 ToolMessage 的 status 设为 error，供将来的死循环检测统计连续失败次数。
    state_update: 需要合并进图状态的更新（阶段 5 的 todo_write 用；本阶段先定义好字段，tools_node 先不处理）。
    """
    text: str
    is_error: bool = False
    state_update: dict | None = None


def fail(text: str) -> ToolResult:
    """可预期的失败：统一在文字前加“错误：”前缀（如果调用方还没加）。"""
    if not text.startswith("错误："):
        text = f"错误：{text}"
    return ToolResult(text, is_error=True)


def _truncate_head(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    suffix = f"\n...（输出过长，已截断，共 {len(text)} 字符）"
    content_len = max(0, limit - len(suffix))
    return text[:content_len] + suffix


def _truncate_head_tail(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text

    def marker(omitted: int) -> str:
        return f"\n…（省略 {omitted} 字符）…\n"

    head_n = max(0, int(limit * 0.3))
    tail_n = max(0, limit - head_n)
    # 省略提示文字的长度会随省略字符数的位数变化，迭代几次让首尾长度和提示文字互相收敛
    m = marker(max(0, len(text) - head_n - tail_n))
    for _ in range(3):
        budget = max(0, limit - len(m))
        head_n = max(0, int(budget * 0.3))
        tail_n = max(0, budget - head_n)
        new_m = marker(max(0, len(text) - head_n - tail_n))
        if new_m == m:
            break
        m = new_m
    # 保险：即便上面的收敛仍有误差，也强制总长度不超过 limit
    total = head_n + len(m) + tail_n
    if total > limit:
        excess = total - limit
        reduce_tail = min(tail_n, excess)
        tail_n -= reduce_tail
        excess -= reduce_tail
        head_n = max(0, head_n - excess)
        m = marker(max(0, len(text) - head_n - tail_n))
    tail = text[len(text) - tail_n:] if tail_n > 0 else ""
    return f"{text[:head_n]}{m}{tail}"


def truncate_output(
    text: str,
    limit: int,
    *,
    keep: Literal["head", "head_tail"] = "head",
    spill_to: Path | None = None,
) -> str:
    """按 limit 截断 text。

    keep="head"：只保留开头（文件读取、搜索结果用这个，这两个工具会在截断处告诉模型如何继续）。
    keep="head_tail"：保留开头约 30% 和结尾约 70%，中间写省略提示（Shell 输出用这个）。
    传了 spill_to 时，把完整文本写到该文件，并在截断提示里写出路径（本阶段先定义签名，阶段 3 实现落盘）。
    """
    if len(text) <= limit:
        return text
    truncated = _truncate_head_tail(text, limit) if keep == "head_tail" else _truncate_head(text, limit)
    if spill_to is not None:
        try:
            spill_to.parent.mkdir(parents=True, exist_ok=True)
            spill_to.write_text(text, encoding="utf-8")
            truncated += f"\n完整输出已保存到 {spill_to}，可用 read_file / grep 查看。"
        except OSError:
            pass
    return truncated


def set_meta(tool: BaseTool, *, read_only: bool, approval_default: bool = False, preview=None) -> None:
    """往 tool.metadata 写入元数据：

    read_only: 不改磁盘、不起进程、不对外发请求（并行执行、未来的计划模式据此判断）。
    approval_default: 默认是否需要确认。只用于展示和生成默认配置，实际以 tools.require_approval 为准。
    preview: 可选，Callable[[dict], str | None]，给审批框生成预览（如 diff），必须是纯读取、无副作用。
    """
    meta = dict(tool.metadata or {})
    meta["read_only"] = read_only
    meta["approval_default"] = approval_default
    if preview is not None:
        meta["preview"] = preview
    tool.metadata = meta
