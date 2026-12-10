"""MCP 终端交互展示：/mcp 命令（status / tools / reconnect）与审批框参数格式化。"""
from __future__ import annotations

import json
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from rich.console import Console, Group
from rich.markup import escape
from rich.table import Table
from rich.text import Text

from .config import TrustPromptFn
from .tools import McpManager, mcp_tool_name

if TYPE_CHECKING:
    from ..agent import AgentRuntime

_STATUS_LABELS: dict[str, tuple[str, str]] = {
    "connected": ("已连接", "green"),
    "untrusted": ("未信任", "yellow"),
    "disabled": ("已禁用", "dim"),
    "error": ("连接失败", "red"),
}

_EXPOSURE_LABELS: dict[str, str] = {
    "direct": "直绑",
    "deferred": "延迟",
    "none": "-",
}


def _clip_lines(text: str, max_lines: int = 40) -> str:
    lines = text.splitlines()
    if len(lines) <= max_lines:
        return text
    return "\n".join(lines[:max_lines]) + f"\n…（共 {len(lines)} 行，仅显示前 {max_lines} 行）"


def _one_line(text: str, limit: int = 80) -> str:
    s = " ".join((text or "").split())
    return s if len(s) <= limit else s[: limit - 1] + "…"


def _split_direct_mcp_name(tool: str) -> tuple[str, str] | None:
    if not tool.startswith("mcp__"):
        return None
    parts = tool.split("__", 2)
    if len(parts) == 3 and parts[1] and parts[2]:
        return parts[1], parts[2]
    return None


def format_mcp_approval_args(
    tool: str,
    args: Mapping[str, Any],
    *,
    tool_meta: Mapping[str, Any] | None = None,
) -> Group | None:
    """为 MCP 工具（直绑工具、mcp_call、mcp_read_resource）生成清晰的审批框展示内容。"""
    meta = tool_meta or {}
    if tool == "mcp_call":
        server = str(args.get("server") or "?")
        raw_tool = str(args.get("tool") or "?")
        call_args = args.get("arguments")
        pretty = _clip_lines(json.dumps(call_args if isinstance(call_args, Mapping) else (call_args or {}),
                                        ensure_ascii=False, indent=2, default=str))
        return Group(
            Text.assemble(("MCP 服务：", "bold"), (server, "cyan")),
            Text.assemble(("工具：", "bold"), (raw_tool, "cyan")),
            Text("参数：", style="bold"),
            Text(pretty),
        )

    if tool == "mcp_read_resource":
        server = str(args.get("server") or "?")
        uri = str(args.get("uri") or "?")
        return Group(
            Text.assemble(("MCP 服务：", "bold"), (server, "cyan")),
            Text.assemble(("资源 URI：", "bold"), (uri, "cyan")),
        )

    is_direct = bool(meta.get("mcp_direct")) or tool.startswith("mcp__")
    if not is_direct:
        return None
    server = str(meta.get("mcp_server") or "")
    raw_tool = str(meta.get("mcp_tool") or "")
    if not server or not raw_tool:
        parsed = _split_direct_mcp_name(tool)
        if parsed is None:
            return None
        server, raw_tool = parsed
    pretty = _clip_lines(json.dumps(dict(args), ensure_ascii=False, indent=2, default=str))
    return Group(
        Text.assemble(("MCP 服务：", "bold"), (server, "cyan")),
        Text.assemble(("工具：", "bold"), (raw_tool, "cyan")),
        Text("参数：", style="bold"),
        Text(pretty),
    )


def render_mcp_status(mcp: McpManager, console: Console) -> None:
    """表格展示所有已配置 MCP 服务的状态、来源、工具数、暴露方式、只读标记与错误摘要。"""
    if not mcp.enabled:
        console.print("[dim]MCP 客户端已禁用（mcp.enabled: false）[/]")
        return

    states = mcp.server_states()
    if not states and not mcp.load_errors:
        console.print(
            "[dim]未配置任何 MCP 服务（可在 ~/.mimir/config.yaml、~/.mimir/mcp.json 或 .mimir/mcp.json 中添加）[/]"
        )
        return

    if states:
        table = Table(title="MCP 服务状态", title_justify="left")
        table.add_column("名称", style="cyan")
        table.add_column("来源")
        table.add_column("传输")
        table.add_column("状态")
        table.add_column("工具数", justify="right")
        table.add_column("模式")
        table.add_column("只读")
        table.add_column("说明 / 错误")

        for st in states:
            label, style = _STATUS_LABELS.get(st.status, (st.status, ""))
            if st.spec.read_only:
                ro = "全部只读"
            elif st.spec.read_only_tools:
                ro = f"部分({len(st.spec.read_only_tools)})"
            else:
                ro = "-"
            note = ""
            if st.status == "error":
                note = _one_line(st.error, 90)
                stderr = st.stderr_tail(200)
                if stderr and stderr not in note:
                    note = _one_line(f"{note} | stderr: {stderr}", 110)
            elif st.status == "untrusted":
                note = "未信任，运行 /mcp reconnect 确认"
            elif st.connected and st.server_info is not None:
                ver = f" {st.server_info.server_version}" if st.server_info.server_version else ""
                srv_title = f"{st.server_info.server_name}{ver}".strip()
                res_tag = " · resources" if st.supports_resources else ""
                note = f"{srv_title}{res_tag}".strip()

            table.add_row(
                st.name,
                st.spec.scope_label,
                st.spec.transport,
                Text(label, style=style),
                str(len(st.tools)) if st.connected else "-",
                _EXPOSURE_LABELS.get(st.exposure, "-"),
                ro,
                Text(note, style="red" if st.status == "error" else ("yellow" if st.status == "untrusted" else "dim")),
            )
        console.print(table)

    for err in mcp.load_errors:
        console.print(f"[red]配置错误：[/]{escape(err)}")
    for warn in mcp.load_warnings:
        console.print(f"[yellow]提示：[/]{escape(warn)}")


def render_mcp_tools(mcp: McpManager, console: Console, server_name: str | None = None) -> None:
    """列出指定服务（或全部已连接服务）的 MCP 工具清单。"""
    if not mcp.enabled:
        console.print("[dim]MCP 客户端已禁用（mcp.enabled: false）[/]")
        return

    if server_name is not None:
        st = mcp.get_server(server_name)
        if st is None:
            console.print(f"[red]未找到 MCP 服务：{escape(server_name)}[/]")
            return
        if not st.connected:
            console.print(f"[yellow]MCP 服务 {escape(server_name)} 当前未连接（状态：{st.status}）[/]")
            return
        targets = [st]
    else:
        targets = [st for st in mcp.server_states() if st.connected]

    rows: list[tuple[str, str, str, str, str]] = []
    for st in targets:
        mode_text = _EXPOSURE_LABELS.get(st.exposure, "-")
        for t in st.tools:
            display_name = mcp_tool_name(st.name, t.name) if st.exposure == "direct" else t.name
            ro = "是" if st.spec.is_tool_read_only(t.name) else ""
            rows.append((st.name, display_name, ro, mode_text, _one_line(t.description, 90)))

    if not rows:
        target_label = f"服务 {escape(server_name)}" if server_name else "已连接的 MCP 服务"
        console.print(f"[dim]{target_label}暂无可用工具[/]")
        return

    title = f"MCP 工具清单（{server_name}）" if server_name else "MCP 工具清单"
    table = Table(title=title, title_justify="left")
    table.add_column("服务", style="cyan")
    table.add_column("工具名", style="bold")
    table.add_column("只读")
    table.add_column("方式")
    table.add_column("说明")
    for srv, tname, ro, mode_text, desc in rows:
        table.add_row(srv, tname, ro, mode_text, desc)
    console.print(table)


def handle_mcp_command(
    rt: AgentRuntime,
    arg: str,
    console: Console,
    *,
    interactive: bool = True,
    prompt_fn: TrustPromptFn | None = None,
) -> None:
    """处理 /mcp [status | tools [服务名] | reconnect [服务名]]。"""
    parts = arg.strip().split()
    sub = parts[0].lower() if parts else "status"
    rest = parts[1:]

    if sub == "status" and not rest:
        render_mcp_status(rt.mcp, console)
        return

    if sub == "tools" and len(rest) <= 1:
        render_mcp_tools(rt.mcp, console, rest[0] if rest else None)
        return

    if sub == "reconnect" and len(rest) <= 1:
        if not rt.mcp.enabled:
            console.print("[yellow]MCP 客户端已禁用（mcp.enabled: false），无法重连[/]")
            return
        target = rest[0] if rest else None
        updated = rt.mcp.reconnect(target, interactive=interactive, prompt_fn=prompt_fn, console=console)
        if target is not None and not updated:
            console.print(f"[red]未在配置中找到 MCP 服务：{escape(target)}[/]")
            return
        rt.refresh_mcp_tools()
        names = "、".join(st.name for st in updated) if updated else "无"
        console.print(f"[green]已完成 MCP 重连并刷新工具绑定：[/]{escape(names)}")
        render_mcp_status(rt.mcp, console)
        return

    console.print("[yellow]用法：/mcp [status | tools [服务名] | reconnect [服务名]][/]")
