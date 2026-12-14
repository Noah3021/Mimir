"""macOS sandbox-exec 与 Seatbelt 策略。"""
from __future__ import annotations

import json
import shutil
import tempfile
from collections.abc import Sequence
from functools import cached_property
from pathlib import Path

from .base import SandboxBackend, WrappedCommand
from .policy import SandboxPolicy

_SYSTEM_DIRS = (
    "/System", "/usr", "/bin", "/sbin", "/Library", "/Applications", "/opt", "/dev",
    "/private/etc", "/private/var/db", "/private/var/run",
)


def _allow_paths(operation: str, paths: Sequence[str]) -> str:
    filters = " ".join(f"(subpath {json.dumps(path, ensure_ascii=False)})" for path in dict.fromkeys(paths))
    return f"(allow {operation} {filters})"


def _profile(workspace: Path, policy: SandboxPolicy) -> str:
    root = str(workspace.resolve())
    readable = [*_SYSTEM_DIRS, root, *(str(path.resolve()) for path in policy.extra_read_dirs)]
    writable = []
    if policy.mode == "workspace-write":
        writable = [
            root, "/private/tmp", str(Path(tempfile.gettempdir()).resolve()),
            *(str(path.resolve()) for path in policy.extra_write_dirs),
        ]
    rules = [
        "(version 1)",
        "(allow default)",
        "(deny file-read* file-write*)",
        "(allow file-read-metadata)",
        _allow_paths("file-read*", [*readable, *writable]),
        '(allow file-write* (literal "/dev/null"))',
    ]
    if writable:
        rules.append(_allow_paths("file-write*", writable))
    if not policy.network:
        rules.append("(deny network*)")
    return "\n".join(rules)


class MacOSSandboxBackend(SandboxBackend):
    name = "sandbox-exec"

    @cached_property
    def executable(self) -> str | None:
        return shutil.which("sandbox-exec")

    def available(self) -> tuple[bool, str]:
        if not self.executable:
            return False, "未检测到 sandbox-exec，无法启用 macOS Seatbelt 沙箱"
        return True, "sandbox-exec 支持 Seatbelt 文件系统与网络隔离"

    def _wrap(self, command: WrappedCommand, workspace: Path, policy: SandboxPolicy) -> WrappedCommand:
        if not self.executable:
            raise RuntimeError(self.available()[1])
        args = [self.executable, "-p", _profile(workspace, policy), *command.argv]
        return WrappedCommand(args, command.cwd, command.env)
