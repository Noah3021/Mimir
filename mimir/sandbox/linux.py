"""Linux bubblewrap 沙箱。"""
from __future__ import annotations

import shutil
import tempfile
from functools import cached_property
from pathlib import Path

from .base import SandboxBackend, WrappedCommand
from .policy import SandboxPolicy

_SYSTEM_DIRS = ("/usr", "/bin", "/lib", "/etc")
_OPTIONAL_DIRS = ("/sbin", "/lib32", "/lib64", "/opt")


class LinuxSandboxBackend(SandboxBackend):
    name = "bubblewrap"

    @cached_property
    def executable(self) -> str | None:
        return shutil.which("bwrap")

    def available(self) -> tuple[bool, str]:
        if not self.executable:
            return False, "未检测到 bubblewrap，已降级为仅环境变量与权限审批保护（建议安装 bubblewrap）"
        return True, "bubblewrap 支持文件系统隔离、独立临时目录与网络命名空间"

    def _wrap(self, command: WrappedCommand, workspace: Path, policy: SandboxPolicy) -> WrappedCommand:
        if not self.executable:
            raise RuntimeError(self.available()[1])

        args = [self.executable, "--die-with-parent", "--unshare-pid"]
        if not policy.network:
            args.append("--unshare-net")
        for directory in _SYSTEM_DIRS:
            args.extend(("--ro-bind", directory, directory))
        for directory in _OPTIONAL_DIRS:
            args.extend(("--ro-bind-try", directory, directory))
        args.extend(("--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp"))

        writable = (workspace, *policy.extra_write_dirs) if policy.mode == "workspace-write" else ()
        write_roots = {path.resolve() for path in writable}
        mounts = {path: "--bind" for path in write_roots}
        for path in (workspace, *policy.extra_read_dirs):
            resolved = path.resolve()
            if not any(resolved.is_relative_to(root) for root in write_roots):
                mounts[resolved] = "--ro-bind"
        cwd_file = command.env.get("MIMIR_CWD_FILE")
        if policy.mode == "workspace-write" and cwd_file:
            tracker = Path(cwd_file).resolve()
            if tracker.parent == Path(tempfile.gettempdir()).resolve() and tracker.is_file():
                mounts[tracker] = "--bind"
        for path in sorted(mounts, key=lambda item: (len(item.parts), item)):
            args.extend((mounts[path], str(path), str(path)))

        if policy.mode == "read-only":
            args.extend(("--remount-ro", "/tmp"))
        args.extend(("--chdir", str(command.cwd.resolve()), "--", *command.argv))
        return WrappedCommand(args, command.cwd, {**command.env, "TMPDIR": "/tmp"})
