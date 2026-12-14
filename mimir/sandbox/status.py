"""Shell 沙箱的会话状态、平台能力和诊断提示。"""
from __future__ import annotations

from typing import TYPE_CHECKING

from rich.console import Group
from rich.text import Text

from . import (
    SANDBOX_MODES,
    LinuxSandboxBackend,
    SandboxBackend,
    SandboxPolicy,
    WindowsSandboxBackend,
    detect_sandbox_backend,
)

if TYPE_CHECKING:
    from ..tools.context import ToolContext

UNSANDBOXED_WARNING = "⚠ 请求在沙箱外执行（无文件/网络隔离）"


def sandbox_status(
    policy: SandboxPolicy, backend: SandboxBackend | None = None, *, enabled: bool = True,
) -> tuple[str, str, int]:
    """返回 doctor 状态符号、实际隔离能力和问题数。"""
    if not enabled:
        return "·", "run_shell 已禁用", 0
    try:
        backend = backend or detect_sandbox_backend()
    except RuntimeError as exc:
        if policy.mode == "danger-full-access":
            return "!", f"{policy.mode} · 已关闭 OS 级沙箱", 0
        return "✗", f"{policy.mode} · {exc}", 1

    label = f"{policy.mode} · {backend.name}"
    if policy.mode == "danger-full-access":
        return "!", f"{label} 未启用 · 无文件/网络隔离，保留环境变量过滤和权限规则", 0
    available, detail = backend.available()
    if not available:
        if isinstance(backend, LinuxSandboxBackend):
            return "!", f"{policy.mode} · {detail}", 0
        return "✗", f"{label} · {detail}，受限命令无法启动", 1
    if isinstance(backend, WindowsSandboxBackend):
        return "✓", f"{label} · {detail}", 0
    network = "允许联网" if policy.network else "断网"
    filesystem = "只读" if policy.mode == "read-only" else "工作区、临时目录和额外授权目录可写"
    return "✓", f"{label} · {filesystem} · {network}", 0


def render_sandbox_status(ctx: ToolContext, *, enabled: bool, brief: bool = False) -> Group:
    policy = ctx.sandbox_policy
    status, detail, _ = sandbox_status(policy, ctx.sandbox_backend, enabled=enabled)
    style = {"!": "bold yellow", "✗": "bold red", "·": "dim"}.get(status, "dim" if brief else "cyan")
    lines = [Text(f"Shell 沙箱 · {detail}", style=style)]
    if enabled and not brief:
        source = "当前会话（切换会话后恢复配置）" if ctx.sandbox_mode else "settings.yaml 或默认值"
        lines.append(Text(f"模式来源  {source}"))
        if policy.mode != "danger-full-access":
            for label, paths in (("额外可读目录", policy.extra_read_dirs), ("额外可写目录", policy.extra_write_dirs)):
                if paths:
                    lines.append(Text(f"{label}（配置）  {'、'.join(map(str, paths))}"))
        lines.append(Text(f"切换模式  /sandbox [{' | '.join(SANDBOX_MODES)}]", style="dim"))
    return Group(*lines)
