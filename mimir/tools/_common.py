"""工具公共约定：结果类型、输出截断、ANSI 清理、错误构造、元数据标记、调用上下文。

收拢截断逻辑，取代各工具内部手写的 _truncate。
"""
from __future__ import annotations

import re
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from langchain_core.tools import BaseTool

# 当前正在执行的工具调用 ID，由 graph.tools_node 在调用 tool.invoke 前设置、finally 中重置。
# 用 ContextVar 传递：不改 tool.invoke(args) 的签名，且阶段 5 线程池配合 copy_context() 也能隔离各并发调用。
current_tool_call_id: ContextVar[str] = ContextVar("mimir_tool_call_id", default="")

_UNSAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")
_ANSI_ESCAPE_RE = re.compile(
    r"\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)"  # OSC 序列（窗口标题、超链接等）
    r"|\x1b\[[0-?]*[ -/]*[@-~]"           # CSI 序列（颜色、光标移动、清屏等）
    r"|\x1b[()][0-9A-Za-z]"               # 字符集选择
    r"|\x1b[@-Z\\-_]"                     # 其他双字节控制序列
)


def sanitize_filename_part(s: str) -> str:
    """把文件名片段里的非 [A-Za-z0-9._-] 字符替换为 _，防止空串或 . / .. 越界。"""
    cleaned = _UNSAFE_FILENAME_RE.sub("_", str(s)).strip(".")
    return cleaned or "unknown"


def strip_ansi(text: str) -> str:
    """剥离常见的 ANSI / VT 控制序列（CSI / OSC 等），返回纯文本。"""
    return _ANSI_ESCAPE_RE.sub("", text)


def escape_external_data(text: str) -> str:
    """转义外部数据中大小写不敏感的 </external-data 闭合标签，防止提示词注入逃逸。"""
    return re.sub(r"</external-data", r"<\\/external-data", text, flags=re.IGNORECASE)


def wrap_external_data(source: str, body: str) -> str:
    """用 <external-data source="...">...</external-data> 包裹外部不可信数据（网页 / MCP 共享）。"""
    safe_source = str(source).replace('"', "%22")
    safe_body = escape_external_data(body)
    return f'<external-data source="{safe_source}">\n{safe_body}\n</external-data>'


@dataclass
class ToolResult:
    """工具的结构化返回值。

    text: 返回给模型的文本。
    is_error: 是否为“可预期的失败”（参数不合法、文件不存在、未读先改等）。
        tools_node 据此把 ToolMessage 的 status 设为 error，供将来的死循环检测统计连续失败次数。
    state_update: 成功时由 tools_node 按原调用顺序合并进图状态的更新；错误结果中的更新不生效。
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
    传了 spill_to 时，仅在超出 limit 时把完整文本写到该文件，并在截断提示里写出 POSIX 路径；
    落盘提示的长度预先从 limit 中扣除，确保返回总长不超过 limit，避免 tools_node 二次截断把路径砍掉。
    """
    if len(text) <= limit:
        return text
    spill_note = ""
    if spill_to is not None:
        try:
            spill_to.parent.mkdir(parents=True, exist_ok=True)
            spill_to.write_text(text, encoding="utf-8")
            spill_note = f"\n完整输出已保存到 {spill_to.as_posix()}，可用 read_file / grep 查看。"
        except OSError:
            spill_note = ""
    if spill_note:
        body_limit = limit - len(spill_note)
        if body_limit <= 0:
            # 极端小的 limit（小于提示文字本身）时仍保留落盘路径
            return spill_note.lstrip("\n")
        truncated = _truncate_head_tail(text, body_limit) if keep == "head_tail" else _truncate_head(text, body_limit)
        if len(truncated) > body_limit:
            # 极小 body_limit 下连省略标记本身都放不下：退回硬截断以守住总长 <= limit
            truncated = text[:body_limit]
        return truncated + spill_note
    return _truncate_head_tail(text, limit) if keep == "head_tail" else _truncate_head(text, limit)


def set_meta(
    tool: BaseTool,
    *,
    read_only: bool,
    approval_default: bool = False,
    preview=None,
    read_only_when=None,
) -> None:
    """往 tool.metadata 写入元数据：

    read_only: 是否为只读操作（读取外部数据的网络请求也算只读），用于并行执行和未来的计划模式。
    approval_default: 默认是否需要确认。只用于展示和生成默认配置，实际以 tools.require_approval 为准。
    preview: 可选，Callable[[dict], str | None]，给审批框生成预览（如 diff），必须是纯读取、无副作用。
    read_only_when: 可选，Callable[[dict], bool]，按参数动态判定本次调用是否只读（如 subagent / mcp_call）。
    """
    meta = dict(tool.metadata or {})
    meta["read_only"] = read_only
    meta["approval_default"] = approval_default
    if preview is not None:
        meta["preview"] = preview
    if read_only_when is not None:
        meta["read_only_when"] = read_only_when
    tool.metadata = meta
