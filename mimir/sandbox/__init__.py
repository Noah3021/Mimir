"""Shell 沙箱策略与后端接口。"""
from __future__ import annotations

import sys
from collections.abc import Sequence

from .base import SandboxBackend, SandboxDenial, WrappedCommand
from .linux import LinuxSandboxBackend
from .macos import MacOSSandboxBackend
from .policy import SANDBOX_MODES, SandboxMode, SandboxPolicy, normalize_sandbox_mode
from .windows import WindowsSandboxBackend

__all__ = [
    "SANDBOX_MODES",
    "LinuxSandboxBackend",
    "MacOSSandboxBackend",
    "SandboxBackend",
    "SandboxDenial",
    "SandboxMode",
    "SandboxPolicy",
    "WindowsSandboxBackend",
    "WrappedCommand",
    "detect_sandbox_backend",
    "normalize_sandbox_mode",
]


def detect_sandbox_backend(
    platform_name: str | None = None, *, env_passthrough: Sequence[str] = (),
) -> SandboxBackend:
    """按平台选择后端，由 available() 报告本机能力。"""
    platform = (platform_name or sys.platform).lower()
    if platform.startswith("linux"):
        return LinuxSandboxBackend(env_passthrough=env_passthrough)
    if platform in ("darwin", "macos"):
        return MacOSSandboxBackend(env_passthrough=env_passthrough)
    if platform.startswith("win"):
        return WindowsSandboxBackend(env_passthrough=env_passthrough)
    raise RuntimeError(f"当前平台 {platform} 没有可用的 Shell 沙箱后端")
