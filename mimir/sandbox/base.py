"""Shell 沙箱后端接口与通用失败诊断。"""
from __future__ import annotations

import re
import subprocess
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from .policy import SandboxPolicy

_NETWORK_DENIAL = re.compile(
    r"network (?:is )?unreachable|no route to host|temporary failure in name resolution|name or service not known|"
    r"could not resolve host(?:name)?|getaddrinfo (?:failed|ENOTFOUND|EAI_AGAIN)|dns (?:resolution|lookup) failed|"
    r"nodename nor servname provided|no such host is known|网络不可达|无法解析远程名称|不知道这样的主机",
    re.IGNORECASE,
)
_PERMISSION_DENIAL = re.compile(
    r"permission denied|read-only file system|operation not permitted|access (?:is )?denied|\b0xc0000022\b|"
    r"拒绝访问|权限不够|只读文件系统|不允许的操作",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class WrappedCommand:
    """沙箱后端交给进程启动器的命令。"""

    argv: Sequence[str]
    cwd: Path
    env: Mapping[str, str]

    def spawn(self, *, merge_stderr: bool = False) -> tuple[subprocess.Popen[bytes], int | None]:
        """启动命令并返回子进程及由调用方管理的 Windows Job 句柄。"""
        from ..tools.shell import spawn_managed_process

        return spawn_managed_process(self.argv, cwd=self.cwd, env=self.env, merge_stderr=merge_stderr)

    def close(self) -> None:
        """进程树结束后释放本次命令的临时资源。"""


@dataclass(frozen=True)
class SandboxDenial:
    """疑似沙箱拒绝的类别及命中的错误文本。"""

    kind: Literal["network", "permission"]
    reason: str


class SandboxBackend(ABC):
    """平台沙箱后端。"""

    name: str
    _is_windows = False

    def __init__(self, *, env_passthrough: Sequence[str] = ()) -> None:
        self.env_passthrough = tuple(env_passthrough)

    @abstractmethod
    def available(self) -> tuple[bool, str]:
        """返回后端可用性与隔离能力或不可用原因。"""

    def wrap_command(
        self,
        argv: Sequence[str],
        *,
        cwd: Path,
        workspace: Path,
        env: Mapping[str, str],
        policy: SandboxPolicy,
    ) -> WrappedCommand:
        """所有模式共用 Shell 的环境过滤，MIMIR_CWD_FILE 由 Shell 内部设置。"""
        from ..tools.shell import build_child_env

        child_env = build_child_env(
            env, passthrough=(*self.env_passthrough, "MIMIR_CWD_FILE"), is_windows=self._is_windows,
        )
        command = WrappedCommand(argv, cwd, child_env)
        if policy.mode == "danger-full-access":
            return command
        return self._wrap(command, workspace, policy)

    @abstractmethod
    def _wrap(self, command: WrappedCommand, workspace: Path, policy: SandboxPolicy) -> WrappedCommand:
        """应用受限模式的文件系统、网络或令牌策略。"""

    @staticmethod
    def diagnose_failure(exit_code: int, stderr: str) -> SandboxDenial | None:
        """从非零退出命令的标准错误中识别可能的策略拦截。"""
        if exit_code == 0:
            return None
        if match := _NETWORK_DENIAL.search(stderr):
            return SandboxDenial("network", match.group())
        if match := _PERMISSION_DENIAL.search(stderr):
            return SandboxDenial("permission", match.group())
        return None
