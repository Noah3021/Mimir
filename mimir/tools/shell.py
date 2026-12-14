"""Shell 命令工具：在工作目录中执行命令。"""
from __future__ import annotations

import codecs
import ctypes
import fnmatch
import locale
import logging
import os
import platform
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from contextlib import closing
from ctypes import wintypes
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import IO, Annotated, Any, Literal, cast

from langchain_core.tools import BaseTool, tool
from pydantic import Field

from ..approval import unsandboxed_approved
from ..config import ToolsConfig
from ..permissions import PermissionEngine, build_builtin_deny_rules
from ..sandbox import (
    LinuxSandboxBackend,
    SandboxBackend,
    SandboxPolicy,
    WindowsSandboxBackend,
    WrappedCommand,
    detect_sandbox_backend,
)
from ._common import (
    ToolResult,
    current_tool_call_id,
    fail,
    sanitize_filename_part,
    set_meta,
    strip_ansi,
    truncate_output,
)
from .context import ToolContext

logger = logging.getLogger(__name__)

ShellKind = Literal["bash", "sh", "pwsh", "cmd"]

_BASH_CWD_TRAP = "trap 'pwd -W > \"$MIMIR_CWD_FILE\" 2>/dev/null || pwd -P > \"$MIMIR_CWD_FILE\"' EXIT"
_PWSH_CWD_FINALLY = (
    "if ($env:MIMIR_CWD_FILE) { "
    "[System.IO.File]::WriteAllText("
    "$env:MIMIR_CWD_FILE, (Get-Location).ProviderPath, [System.Text.UTF8Encoding]::new($false)"
    ") }"
)


@dataclass(frozen=True)
class ShellSpec:
    """检测出的 Shell 规格，构建工具时确定一次，整个运行期间不变。"""
    kind: ShellKind
    executable: str
    display_name: str
    is_git_bash: bool = False
    fallback_from_git_bash: bool = False

    def build_argv(self, command: str, *, track_cwd: bool) -> list[str]:
        """按 shell 类型拼装子进程参数列表；track_cwd=True 时包装退出钩子写入 MIMIR_CWD_FILE。"""
        if self.kind in ("bash", "sh"):
            cmd = command.replace("\r\n", "\n")
            if track_cwd:
                cmd = f"{_BASH_CWD_TRAP}\n{cmd}"
            return [self.executable, "-c", cmd]
        if self.kind == "pwsh":
            if track_cwd:
                body = (
                    "try {\n"
                    f"{command}\n"
                    "$__mimir_ok = $?\n"
                    "} finally {\n"
                    f"{_PWSH_CWD_FINALLY}\n"
                    "}\n"
                )
            else:
                body = f"{command}\n$__mimir_ok = $?\n"
            cmd = (
                "$global:LASTEXITCODE = 0\n"
                "$__mimir_ok = $false\n"
                f"{body}"
                "if (-not $__mimir_ok) { "
                "if ($LASTEXITCODE -and $LASTEXITCODE -ne 0) { exit $LASTEXITCODE } else { exit 1 } "
                "}"
            )
            return [self.executable, "-NoProfile", "-NonInteractive", "-Command", cmd]
        # cmd：没有可靠的退出钩子，不包装
        return [self.executable, "/d", "/s", "/c", command]

    def syntax_hint(self) -> str:
        """给模型的语法提示（写入工具描述，整个会话内保持稳定）。"""
        if self.is_git_bash:
            return "请使用 bash 语法；路径用 / 分隔，Windows 盘符写成 /d/...（例如 /d/project）。"
        if self.kind == "bash":
            return "请使用 bash 语法。"
        if self.kind == "sh":
            return "请使用 POSIX sh 语法。"
        if self.kind == "pwsh":
            return "请使用 PowerShell 语法。"
        return "请使用 cmd.exe 语法；当前 shell 不保留 cd，需要切换目录时请在同一条命令里用 `cd /d 目录 && 命令`。"


def _is_windows_platform(platform_name: str) -> bool:
    return platform_name.lower().startswith("win")


def _env_get(env: Mapping[str, str], name: str, *, is_win: bool) -> str | None:
    if name in env:
        return env[name]
    if is_win:
        target = name.lower()
        for k, v in env.items():
            if k.lower() == target:
                return v
    return None


def _is_wsl_bash(path_str: str) -> bool:
    """识别 Windows System32 / Sysnative 下的 WSL bash 入口，避免 auto 模式误选。"""
    norm = path_str.replace("\\", "/").lower()
    return norm.endswith("/system32/bash.exe") or norm.endswith("/sysnative/bash.exe") or norm in (
        "system32/bash.exe",
        "sysnative/bash.exe",
    )


def _infer_shell_kind(executable: str, *, is_win: bool) -> tuple[ShellKind, str]:
    """根据可执行文件名主干推断 shell 类型与展示名称。"""
    stem = (PureWindowsPath(executable).stem if is_win else PurePosixPath(executable).stem).lower()
    if stem in ("bash", "zsh"):
        return "bash", stem
    if stem in ("sh", "dash", "ash", "ksh"):
        return "sh", stem
    if stem in ("pwsh", "powershell"):
        return "pwsh", "PowerShell"
    if stem == "cmd":
        return "cmd", "cmd.exe"
    return "sh", stem or executable


def _default_git_exec_path() -> str | None:
    try:
        proc = subprocess.run(
            ["git", "--exec-path"],
            capture_output=True,
            timeout=5,
            stdin=subprocess.DEVNULL,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    out = _decode(proc.stdout).strip()
    return out or None


def _find_git_bash_windows(
    *,
    environ: Mapping[str, str],
    exists: Callable[[Path], bool],
    run_git_exec_path: Callable[[], str | None],
) -> str | None:
    """Windows 下查找 Git Bash：git --exec-path 向上推导 → 常见安装路径；严格排除 WSL bash。"""
    candidates: list[PureWindowsPath] = []
    exec_path = run_git_exec_path()
    if exec_path:
        p = PureWindowsPath(exec_path)
        for parent in (p, *p.parents):
            candidates.append(parent / "bin" / "bash.exe")
    candidates.append(PureWindowsPath(r"C:\Program Files\Git\bin\bash.exe"))
    local_app = _env_get(environ, "LOCALAPPDATA", is_win=True)
    if local_app:
        candidates.append(PureWindowsPath(local_app) / "Programs" / "Git" / "bin" / "bash.exe")
    pf86 = _env_get(environ, "ProgramFiles(x86)", is_win=True)
    if pf86:
        candidates.append(PureWindowsPath(pf86) / "Git" / "bin" / "bash.exe")

    seen: set[str] = set()
    for cand in candidates:
        raw = str(cand)
        key = raw.replace("/", "\\").lower()
        if key in seen or _is_wsl_bash(raw):
            continue
        seen.add(key)
        if exists(Path(raw)):
            return raw
    return None


def _detect_auto_shell(
    *,
    is_win: bool,
    environ: Mapping[str, str],
    which: Callable[[str], str | None],
    exists: Callable[[Path], bool],
    run_git_exec_path: Callable[[], str | None],
) -> tuple[ShellSpec, str | None]:
    if is_win:
        git_bash = _find_git_bash_windows(environ=environ, exists=exists, run_git_exec_path=run_git_exec_path)
        if git_bash:
            return ShellSpec(kind="bash", executable=git_bash, display_name="Git Bash", is_git_bash=True), None
        for candidate in ("pwsh", "powershell"):
            found = which(candidate)
            if found:
                spec = ShellSpec(
                    kind="pwsh",
                    executable=found,
                    display_name="PowerShell",
                    fallback_from_git_bash=True,
                )
                return spec, "未找到 Git Bash，Shell 命令将使用 PowerShell"
        cmd_exe = which("cmd.exe") or which("cmd") or _env_get(environ, "COMSPEC", is_win=True) or "cmd.exe"
        spec = ShellSpec(
            kind="cmd",
            executable=cmd_exe,
            display_name="cmd.exe",
            fallback_from_git_bash=True,
        )
        return spec, "未找到 Git Bash，Shell 命令将使用 cmd.exe"

    user_shell = (_env_get(environ, "SHELL", is_win=False) or "").strip()
    if user_shell and exists(Path(user_shell)):
        kind, display = _infer_shell_kind(user_shell, is_win=False)
        return ShellSpec(kind=kind, executable=user_shell, display_name=display), None
    return ShellSpec(kind="sh", executable="/bin/sh", display_name="sh"), None


def detect_shell(
    setting: str | None = "auto",
    *,
    platform_name: str | None = None,
    environ: Mapping[str, str] | None = None,
    which: Callable[[str], str | None] = shutil.which,
    exists: Callable[[Path], bool] = Path.exists,
    run_git_exec_path: Callable[[], str | None] | None = None,
) -> tuple[ShellSpec, str | None]:
    """根据配置检测可用的 Shell，返回 (ShellSpec, 提示或退回原因)。

    - setting 为 None / "" / "auto" 时按平台自动选择：
      Windows 优先 Git Bash（排除 System32/Sysnative 下的 WSL bash），其次 pwsh / powershell / cmd.exe；
      Unix 优先 $SHELL，否则 /bin/sh。
    - 显式指定路径或命令名时校验存在性；不存在时记录警告日志并退回 auto。
    """
    is_win = _is_windows_platform(platform_name or sys.platform)
    env = os.environ if environ is None else environ
    git_exec = _default_git_exec_path if run_git_exec_path is None else run_git_exec_path

    raw = (setting or "").strip()
    if not raw or raw.lower() == "auto":
        return _detect_auto_shell(
            is_win=is_win, environ=env, which=which, exists=exists, run_git_exec_path=git_exec,
        )

    # 显式指定：含路径分隔符或盘符时直接查文件系统，否则先走 PATH 再查相对路径
    has_sep = ("/" in raw) or ("\\" in raw) or (is_win and bool(PureWindowsPath(raw).drive))
    resolved: str | None = None
    if has_sep:
        if exists(Path(raw)):
            resolved = raw
    else:
        found = which(raw)
        if found:
            resolved = found
        elif exists(Path(raw)):
            resolved = raw

    if resolved is not None:
        kind, display = _infer_shell_kind(resolved, is_win=is_win)
        is_git_bash = is_win and kind == "bash" and not _is_wsl_bash(resolved) and "git" in resolved.lower()
        if is_git_bash:
            display = "Git Bash"
        return ShellSpec(kind=kind, executable=resolved, display_name=display, is_git_bash=is_git_bash), None

    auto_spec, _ = _detect_auto_shell(
        is_win=is_win, environ=env, which=which, exists=exists, run_git_exec_path=git_exec,
    )
    reason = f"tools.shell.executable 指定的 {raw} 不存在，已退回 {auto_spec.display_name}"
    logger.warning(reason)
    return auto_spec, reason


# ====================== 环境变量过滤与工作目录保持 ======================

_SENSITIVE_ENV_PATTERNS = ("*_API_KEY", "*_TOKEN", "*_SECRET*", "*PASSWORD*", "MIMIR_*")


def _is_sensitive_env_key(name: str) -> bool:
    upper = name.upper()
    return any(fnmatch.fnmatchcase(upper, pat) for pat in _SENSITIVE_ENV_PATTERNS)


def _set_env_var(env: dict[str, str], key: str, value: str, *, is_win: bool) -> None:
    if is_win:
        target = key.lower()
        for existing in [k for k in env if k.lower() == target and k != key]:
            del env[existing]
    env[key] = value


def build_child_env(
    base_env: Mapping[str, str] | None = None,
    *,
    passthrough: Sequence[str] = (),
    cwd_file: Path | None = None,
    is_windows: bool | None = None,
) -> dict[str, str]:
    """构造传给子进程的环境变量：剥离敏感密钥变量，保留 passthrough 例外与固定非交互设置。"""
    src = os.environ if base_env is None else base_env
    is_win = (os.name == "nt") if is_windows is None else is_windows
    allowed = {x.lower() for x in passthrough} if is_win else set(passthrough)

    env: dict[str, str] = {}
    for k, v in src.items():
        if _is_sensitive_env_key(k):
            key_check = k.lower() if is_win else k
            if key_check not in allowed:
                continue
        env[k] = v

    _set_env_var(env, "PAGER", "cat", is_win=is_win)
    _set_env_var(env, "GIT_PAGER", "cat", is_win=is_win)
    _set_env_var(env, "GIT_TERMINAL_PROMPT", "0", is_win=is_win)
    if is_win:
        _set_env_var(env, "PYTHONIOENCODING", "utf-8", is_win=is_win)
    if cwd_file is not None:
        # 内部变量 MIMIR_CWD_FILE 是 MIMIR_* 过滤规则的例外；统一正斜杠避免跨 shell 引号/转义问题
        _set_env_var(env, "MIMIR_CWD_FILE", cwd_file.as_posix(), is_win=is_win)
    return env


class ShellSession:
    """跨 run_shell 调用保持当前工作目录（只保持目录，不保持环境变量/函数/别名），且不能离开工作区。"""

    def __init__(self, workspace: Path):
        self.workspace = Path(workspace).resolve()
        self._cwd = self.workspace
        self._lock = threading.Lock()

    @property
    def cwd(self) -> Path:
        with self._lock:
            return self._cwd

    @property
    def is_at_root(self) -> bool:
        with self._lock:
            return self._cwd == self.workspace

    @property
    def relative_cwd(self) -> str:
        with self._lock:
            if self._cwd == self.workspace:
                return "."
            try:
                return self._cwd.relative_to(self.workspace).as_posix()
            except ValueError:
                return "."

    def reset(self) -> None:
        with self._lock:
            self._cwd = self.workspace

    def current_cwd(self) -> tuple[Path, str | None]:
        """返回用于启动子进程的目录；若目录已被删除，自动重置为工作区根目录并返回提示。"""
        with self._lock:
            if self._cwd.is_dir():
                return self._cwd, None
            old = self._cwd
            self._cwd = self.workspace
            return self.workspace, f"工作目录 {old} 已被删除，已重置为 {self.workspace}"

    def update_from_file(self, cwd_file: Path) -> str | None:
        """从本次调用的临时 cwd 文件读取最终目录并更新状态；超出工作区或目录不存在时重置并提示。"""
        try:
            if not cwd_file.is_file():
                return None
            raw = _decode(cwd_file.read_bytes()).strip().lstrip("﻿").strip()
        except OSError:
            return None
        if not raw:
            return None
        line = raw.splitlines()[0].strip()
        if not line:
            return None
        try:
            candidate = Path(line)
            if not candidate.is_absolute():
                with self._lock:
                    candidate = self._cwd / candidate
            resolved = candidate.resolve()
        except OSError:
            with self._lock:
                self._cwd = self.workspace
            return f"工作目录 {line} 无效，已重置为 {self.workspace}"

        with self._lock:
            if not resolved.is_dir():
                self._cwd = self.workspace
                return f"工作目录 {line} 不存在，已重置为 {self.workspace}"
            if not resolved.is_relative_to(self.workspace):
                self._cwd = self.workspace
                return f"工作目录 {line} 不在工作区内，已重置为 {self.workspace}"
            self._cwd = resolved
            return None


# ====================== 进程执行引擎 ======================

DEFAULT_MAX_CAPTURE_BYTES = 10 * 1024 * 1024
_EMIT_INTERVAL = 0.05
_EMIT_BYTES = 4096
_BACKGROUND_BUFFER_BYTES = 1024 * 1024


class _StreamDecoder:
    """增量解码子进程输出，UTF-8 失败时沿用本地编码回退。"""

    def __init__(self):
        self._decoder: codecs.IncrementalDecoder = codecs.getincrementaldecoder("utf-8")()

    def decode(self, data: bytes, *, final: bool = False) -> str:
        pending = self._decoder.getstate()[0]
        try:
            return self._decoder.decode(data, final=final)
        except UnicodeDecodeError:
            encoding = locale.getpreferredencoding(False) or "utf-8"
            self._decoder = codecs.getincrementaldecoder(encoding)(errors="replace")
            return self._decoder.decode(pending + data, final=final)


class _AnsiStripper:
    """按流剥离 ANSI 控制序列，保留跨块的解析状态。"""

    def __init__(self):
        self._state = "text"

    def feed(self, text: str) -> str:
        out = []
        for char in text:
            if self._state == "text":
                if char == "\x1b":
                    self._state = "escape"
                else:
                    out.append(char)
            elif self._state == "escape":
                if char == "[":
                    self._state = "csi"
                elif char == "]":
                    self._state = "osc"
                elif char in "()":
                    self._state = "charset"
                else:
                    self._state = "text"
            elif self._state == "csi":
                if "@" <= char <= "~":
                    self._state = "text"
            elif self._state == "osc":
                if char == "\x07":
                    self._state = "text"
                elif char == "\x1b":
                    self._state = "osc_escape"
            elif self._state == "osc_escape":
                if char == "\\":
                    self._state = "text"
                elif char != "\x1b":
                    self._state = "osc"
            else:  # 字符集选择的最后一个字符
                self._state = "text"
        return "".join(out)


def _read_process_output(stream: IO[bytes], receive: Callable[[bytes, str], None]) -> None:
    """读取二进制管道，把原始字节和增量解码后的文本交给采集方。"""
    decoder = _StreamDecoder()
    read_fn = getattr(stream, "read1", stream.read)
    while True:
        try:
            chunk = read_fn(4096)
        except (OSError, ValueError):
            break
        if not chunk:
            break
        receive(chunk, decoder.decode(chunk))
    tail = decoder.decode(b"", final=True)
    if tail:
        receive(b"", tail)


def _spawn_process(
    argv: Sequence[str], *, cwd: Path, env: Mapping[str, str], merge_stderr: bool = False,
    suspended: bool = False, stdin: int = subprocess.DEVNULL,
) -> subprocess.Popen[bytes]:
    """按统一进程组规则启动命令，后台任务可合并标准输出和标准错误。"""
    popen_kw: dict[str, Any] = {}
    if sys.platform == "win32":
        flags = subprocess.CREATE_NEW_PROCESS_GROUP
        if suspended:
            flags |= 0x00000004  # CREATE_SUSPENDED
        popen_kw["creationflags"] = flags
    else:
        popen_kw["start_new_session"] = True
    return subprocess.Popen(
        list(argv), cwd=str(cwd), env=dict(env), stdin=stdin,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT if merge_stderr else subprocess.PIPE, **popen_kw,
    )


def _windows_job_api():
    if sys.platform != "win32":
        raise OSError("Windows Job Object 仅适用于 Windows")
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateJobObjectW.argtypes = (ctypes.c_void_p, wintypes.LPCWSTR)
    kernel32.CreateJobObjectW.restype = wintypes.HANDLE
    kernel32.SetInformationJobObject.argtypes = (wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD)
    kernel32.SetInformationJobObject.restype = wintypes.BOOL
    kernel32.AssignProcessToJobObject.argtypes = (wintypes.HANDLE, wintypes.HANDLE)
    kernel32.AssignProcessToJobObject.restype = wintypes.BOOL
    kernel32.TerminateJobObject.argtypes = (wintypes.HANDLE, wintypes.UINT)
    kernel32.TerminateJobObject.restype = wintypes.BOOL
    kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)
    kernel32.CloseHandle.restype = wintypes.BOOL
    return kernel32


def _create_windows_job() -> int:
    """创建关闭时终止所有后代进程的 Windows Job Object。"""
    if sys.platform != "win32":
        raise OSError("Windows Job Object 仅适用于 Windows")
    class BasicLimitInformation(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_longlong),
            ("PerJobUserTimeLimit", ctypes.c_longlong),
            ("LimitFlags", wintypes.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        ]

    class IoCounters(ctypes.Structure):
        _fields_ = [(name, ctypes.c_ulonglong) for name in (
            "ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
            "ReadTransferCount", "WriteTransferCount", "OtherTransferCount",
        )]

    class ExtendedLimitInformation(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", BasicLimitInformation),
            ("IoInfo", IoCounters),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    kernel32 = _windows_job_api()
    handle = kernel32.CreateJobObjectW(None, None)
    if not handle:
        raise ctypes.WinError(ctypes.get_last_error())
    limits = ExtendedLimitInformation()
    limits.BasicLimitInformation.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    if not kernel32.SetInformationJobObject(handle, 9, ctypes.byref(limits), ctypes.sizeof(limits)):
        error = ctypes.get_last_error()
        kernel32.CloseHandle(handle)
        raise ctypes.WinError(error)
    return int(handle)


def _resume_suspended_process(pid: int) -> None:
    """恢复刚创建且已加入 Job Object 的进程主线程。"""
    if sys.platform != "win32":
        raise OSError("Windows Job Object 仅适用于 Windows")
    class ThreadEntry32(ctypes.Structure):
        _fields_ = [
            ("dwSize", wintypes.DWORD),
            ("cntUsage", wintypes.DWORD),
            ("th32ThreadID", wintypes.DWORD),
            ("th32OwnerProcessID", wintypes.DWORD),
            ("tpBasePri", ctypes.c_long),
            ("tpDeltaPri", ctypes.c_long),
            ("dwFlags", wintypes.DWORD),
        ]

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateToolhelp32Snapshot.argtypes = (wintypes.DWORD, wintypes.DWORD)
    kernel32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    kernel32.Thread32First.argtypes = (wintypes.HANDLE, ctypes.POINTER(ThreadEntry32))
    kernel32.Thread32First.restype = wintypes.BOOL
    kernel32.Thread32Next.argtypes = (wintypes.HANDLE, ctypes.POINTER(ThreadEntry32))
    kernel32.Thread32Next.restype = wintypes.BOOL
    kernel32.OpenThread.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    kernel32.OpenThread.restype = wintypes.HANDLE
    kernel32.ResumeThread.argtypes = (wintypes.HANDLE,)
    kernel32.ResumeThread.restype = wintypes.DWORD
    kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)
    kernel32.CloseHandle.restype = wintypes.BOOL

    snapshot = kernel32.CreateToolhelp32Snapshot(0x00000004, 0)  # TH32CS_SNAPTHREAD
    if not snapshot or snapshot == ctypes.c_void_p(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        entry = ThreadEntry32()
        entry.dwSize = ctypes.sizeof(entry)
        found = kernel32.Thread32First(snapshot, ctypes.byref(entry))
        while found:
            if entry.th32OwnerProcessID == pid:
                thread = kernel32.OpenThread(0x0002, False, entry.th32ThreadID)  # THREAD_SUSPEND_RESUME
                if not thread:
                    raise ctypes.WinError(ctypes.get_last_error())
                try:
                    if kernel32.ResumeThread(thread) == 0xFFFFFFFF:
                        raise ctypes.WinError(ctypes.get_last_error())
                    return
                finally:
                    kernel32.CloseHandle(thread)
            entry.dwSize = ctypes.sizeof(entry)
            found = kernel32.Thread32Next(snapshot, ctypes.byref(entry))
        raise OSError(f"找不到后台进程 {pid} 的主线程")
    finally:
        kernel32.CloseHandle(snapshot)


def spawn_managed_process(
    argv: Sequence[str],
    *,
    cwd: Path,
    env: Mapping[str, str],
    stdin: int = subprocess.DEVNULL,
    merge_stderr: bool = False,
) -> tuple[subprocess.Popen[bytes], int | None]:
    """启动受进程树生命周期管理的子进程（Windows 纳入 Job Object，Unix 独立进程组）。"""
    spawn_kw: dict = {"cwd": cwd, "env": env, "merge_stderr": merge_stderr}
    if stdin != subprocess.DEVNULL:
        spawn_kw["stdin"] = stdin

    if sys.platform != "win32":
        return _spawn_process(argv, **spawn_kw), None

    job = _create_windows_job()
    proc = None
    try:
        proc = _spawn_process(argv, suspended=True, **spawn_kw)
        kernel32 = _windows_job_api()
        if not kernel32.AssignProcessToJobObject(job, int(cast(Any, proc)._handle)):
            raise ctypes.WinError(ctypes.get_last_error())
        _resume_suspended_process(proc.pid)
        return proc, job
    except BaseException:
        kernel32 = _windows_job_api()
        kernel32.TerminateJobObject(job, 1)
        if proc is not None:
            if proc.poll() is None:
                proc.kill()
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                pass
            for pipe in (proc.stdin, proc.stdout, proc.stderr):
                if pipe is not None:
                    try:
                        pipe.close()
                    except OSError:
                        pass
        kernel32.CloseHandle(job)
        raise


def _terminate_windows_job(handle: int) -> None:
    if sys.platform != "win32":
        raise OSError("Windows Job Object 仅适用于 Windows")
    kernel32 = _windows_job_api()
    if not kernel32.TerminateJobObject(handle, 1):
        raise ctypes.WinError(ctypes.get_last_error())


def _close_windows_job(handle: int) -> None:
    _windows_job_api().CloseHandle(handle)


def terminate_managed_process(proc: subprocess.Popen[bytes], job_handle: int | None = None) -> None:
    """终止由 spawn_managed_process 启动的整棵进程树，并释放 Windows Job Object 句柄。"""
    terminated_by_job = False
    if job_handle is not None:
        try:
            _terminate_windows_job(job_handle)
            terminated_by_job = True
        except OSError:
            pass
    if not terminated_by_job:
        kill_process_tree(proc)
    else:
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            kill_process_tree(proc)
    if job_handle is not None:
        try:
            _close_windows_job(job_handle)
        except OSError:
            pass


@dataclass(frozen=True)
class ShellSandbox:
    """命令启动时的沙箱策略，后台任务结束时仍按这份策略诊断。"""

    backend: SandboxBackend
    workspace: Path
    policy: SandboxPolicy

    def wrap(self, argv: Sequence[str], cwd: Path, env: Mapping[str, str]) -> WrappedCommand:
        return self.backend.wrap_command(argv, cwd=cwd, workspace=self.workspace, env=env, policy=self.policy)

    def failure_hint(self, exit_code: int | None, stderr: str) -> str:
        if not exit_code:
            return ""
        denial = self.backend.diagnose_failure(exit_code, stderr)
        if denial is None or (denial.kind == "network" and self.policy.network):
            return ""
        if isinstance(self.backend, WindowsSandboxBackend):
            restriction = "Windows 受限令牌与代理清理"
        else:
            restriction = "允许联网" if self.policy.network else "断网"
        return (
            f"[沙箱提示] 该命令可能因当前沙箱策略（{self.policy.mode} / {restriction}）被拦截。"
            f"检测到 {denial.reason}。若确需访问工作区外路径或网络，可说明原因后以 "
            "unsandboxed=true 重新调用 run_shell 请求用户授权。\n"
        )


@dataclass(frozen=True)
class BackgroundTaskInfo:
    """后台任务的只读快照，供工具和界面查询。"""

    task_id: str
    command: str
    description: str
    cwd: Path
    session_id: str
    call_id: str
    started_at: float
    log_path: Path
    pid: int
    running: bool
    returncode: int | None
    stop_reason: str
    error: str
    sandbox_hint: str = ""


@dataclass
class _BackgroundTask:
    task_id: str
    command: str
    description: str
    cwd: Path
    session_id: str
    call_id: str
    started_at: float
    log_path: Path
    process: subprocess.Popen[bytes]
    log: Any
    job_handle: int | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)
    chunks: deque[bytes] = field(default_factory=deque)
    buffer_size: int = 0
    output_end: int = 0
    read_position: int = 0
    returncode: int | None = None
    stop_reason: str = ""
    error: str = ""
    sandbox_hint: str = ""
    thread: threading.Thread | None = None
    finished: threading.Event = field(default_factory=threading.Event)


class BackgroundTasks:
    """当前运行时共享的后台任务管理器。"""

    def __init__(self, max_background: int):
        self.max_background = max_background
        self._next_id = 1
        self._lock = threading.Lock()
        self._tasks: dict[str, _BackgroundTask] = {}
        self._active: set[str] = set()
        self._closed = False

    def start(
        self, argv: Sequence[str], *, command: str, cwd: Path, env: Mapping[str, str],
        session_id: str, call_id: str, output_dir: Path, description: str = "",
        sandbox: ShellSandbox | None = None,
    ) -> BackgroundTaskInfo:
        """创建进程并登记任务，立即返回快照。"""
        proc = log = task = job_handle = wrapped = ready = None
        try:
            with self._lock:
                if self._closed:
                    raise ValueError("后台任务管理器已关闭")
                if len(self._active) >= self.max_background:
                    running = "、".join(t.task_id for t in self._tasks.values() if t.task_id in self._active)
                    raise ValueError(f"后台任务已达到上限 {self.max_background}，正在运行：{running}。请先结束任务")
                task_id = f"bg-{self._next_id}"
                self._next_id += 1
                directory = output_dir / sanitize_filename_part(session_id or "default")
                directory.mkdir(parents=True, exist_ok=True)
                log = tempfile.NamedTemporaryFile(
                    mode="w", encoding="utf-8", newline="", delete=False, dir=directory,
                    prefix=f"{sanitize_filename_part(call_id)}-{task_id}-", suffix=".log",
                )
                wrapped = sandbox.wrap(argv, cwd, env) if sandbox else WrappedCommand(argv, cwd, env)
                started = threading.Event()
                ready = threading.Event()
                spawned: list[tuple[subprocess.Popen[bytes], int | None]] = []
                spawn_error: list[BaseException] = []
                task_box: list[_BackgroundTask] = []

                def worker() -> None:
                    # 在采集线程内启动子进程：Linux bubblewrap --die-with-parent 依赖
                    # PR_SET_PDEATHSIG，绑定的是创建进程的线程而非主进程。
                    try:
                        spawned.append(wrapped.spawn(merge_stderr=True))
                    except BaseException as exc:
                        spawn_error.append(exc)
                        started.set()
                        return
                    started.set()
                    ready.wait()
                    if not task_box:
                        return
                    self._collect(task_box[0], wrapped, sandbox)

                thread = threading.Thread(target=worker, daemon=True, name=f"mimir-{task_id}")
                thread.start()
                started.wait()
                if spawn_error:
                    thread.join(timeout=1)
                    raise spawn_error[0]
                proc, job_handle = spawned[0]
                task = _BackgroundTask(
                    task_id=task_id, command=command, description=description, cwd=cwd,
                    session_id=session_id, call_id=call_id, started_at=time.time(),
                    log_path=Path(log.name), process=proc, log=log, job_handle=job_handle,
                    thread=thread,
                )
                self._tasks[task_id] = task
                self._active.add(task_id)
                task_box.append(task)
                ready.set()
        except BaseException:
            if ready is not None:
                ready.set()
            if proc is not None:
                if job_handle is not None:
                    _terminate_windows_job(job_handle)
                else:
                    kill_process_tree(proc)
                if proc.poll() is None:
                    proc.kill()
                try:
                    proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    pass
                if proc.stdout is not None:
                    proc.stdout.close()
            if job_handle is not None:
                _close_windows_job(job_handle)
            if wrapped is not None:
                wrapped.close()
            if log is not None:
                log.close()
                Path(log.name).unlink(missing_ok=True)
            if task is not None:
                with self._lock:
                    self._tasks.pop(task.task_id, None)
                    self._active.discard(task.task_id)
            raise
        return self._info(task)

    @staticmethod
    def _append(task: _BackgroundTask, text: str) -> None:
        data = text.encode("utf-8")
        task.chunks.append(data)
        task.buffer_size += len(data)
        task.output_end += len(data)
        while task.buffer_size > _BACKGROUND_BUFFER_BYTES:
            first = task.chunks.popleft()
            excess = task.buffer_size - _BACKGROUND_BUFFER_BYTES
            if len(first) <= excess:
                task.buffer_size -= len(first)
                continue
            kept = first[excess:]
            # 缓冲起点保持在 UTF-8 字符边界，读取时不产生半个中文字符
            while kept and kept[0] & 0xC0 == 0x80:
                kept = kept[1:]
            task.buffer_size -= len(first) - len(kept)
            if kept:
                task.chunks.appendleft(kept)

    def _collect(self, task: _BackgroundTask, wrapped: WrappedCommand, sandbox: ShellSandbox | None) -> None:
        cleaner = _AnsiStripper()

        def receive(raw: bytes, text: str) -> None:
            plain = cleaner.feed(text)
            if plain:
                with task.lock:
                    self._append(task, plain)
                    task.log.write(plain)
                    task.log.flush()

        stdout = task.process.stdout
        try:
            if stdout is not None:
                _read_process_output(stdout, receive)
            task.process.wait()
            if sandbox and task.process.returncode and not task.stop_reason:
                output = b"".join(task.chunks).decode("utf-8", errors="replace")
                task.sandbox_hint = sandbox.failure_hint(task.process.returncode, output)
        except Exception as exc:
            with task.lock:
                task.error = f"采集后台输出失败：{exc}"
            kill_process_tree(task.process)
        finally:
            try:
                if stdout is not None:
                    stdout.close()
                task.log.close()
            except OSError as exc:
                with task.lock:
                    task.error = task.error or f"关闭后台输出失败：{exc}"
            with self._lock, task.lock:
                if task.job_handle is not None:
                    _close_windows_job(task.job_handle)
                    task.job_handle = None
                wrapped.close()
                task.returncode = task.process.returncode
                self._active.discard(task.task_id)
                task.finished.set()

    def _get(self, task_id: str) -> _BackgroundTask:
        with self._lock:
            task = self._tasks.get(task_id)
        if task is None:
            raise ValueError(f"找不到后台任务 {task_id}，请用 /tasks 查看任务 ID")
        return task

    @staticmethod
    def _info_locked(task: _BackgroundTask) -> BackgroundTaskInfo:
        return BackgroundTaskInfo(
            task_id=task.task_id, command=task.command, description=task.description,
            cwd=task.cwd, session_id=task.session_id, call_id=task.call_id,
            started_at=task.started_at, log_path=task.log_path, pid=task.process.pid,
            running=not task.finished.is_set(), returncode=task.returncode,
            stop_reason=task.stop_reason, error=task.error, sandbox_hint=task.sandbox_hint,
        )

    def _info(self, task: _BackgroundTask) -> BackgroundTaskInfo:
        with task.lock:
            return self._info_locked(task)

    def list_tasks(self) -> list[BackgroundTaskInfo]:
        """按启动顺序列出任务，不消费输出。"""
        with self._lock:
            tasks = list(self._tasks.values())
        return [self._info(task) for task in tasks]

    def running_count(self) -> int:
        with self._lock:
            return len(self._active)

    def discard_session(self, session_id: str) -> None:
        """移除来源会话已经结束的任务记录。"""
        with self._lock:
            self._tasks = {
                task_id: task for task_id, task in self._tasks.items()
                if task.session_id != session_id or not task.finished.is_set()
            }

    def read(self, task_id: str, filter: str = "") -> tuple[BackgroundTaskInfo, str, bool]:
        """返回任务快照、新增输出、是否因环形缓冲覆盖而省略过内容。"""
        try:
            pattern = re.compile(filter) if filter else None
        except re.error as exc:
            raise ValueError(f"正则语法错误：{exc}") from exc
        task = self._get(task_id)
        with task.lock:
            start = task.output_end - task.buffer_size
            omitted = task.read_position < start
            offset = max(task.read_position, start) - start
            data = b"".join(task.chunks)[offset:]
            task.read_position = task.output_end
            info = self._info_locked(task)
        text = data.decode("utf-8")
        if pattern is not None:
            text = "".join(line for line in text.splitlines(keepends=True) if pattern.search(line))
        return info, text, omitted

    def stop(self, task_id: str, *, reason: str = "用户结束") -> tuple[BackgroundTaskInfo, str, bool]:
        """结束任务进程树，等待输出采集完成并读取最后输出。"""
        task = self._get(task_id)
        job_terminated = False
        with task.lock:
            running = not task.finished.is_set()
            first_stop = running and not task.stop_reason
            if first_stop:
                task.stop_reason = reason
                if task.job_handle is not None:
                    _terminate_windows_job(task.job_handle)
                    job_terminated = True
        if first_stop:
            if not job_terminated:
                kill_process_tree(task.process)
        if running:
            if task.thread is not None:
                task.thread.join(timeout=5)
            if not task.finished.is_set():
                raise RuntimeError(f"后台任务 {task_id} 的输出线程尚未结束")
        return self.read(task_id)

    def close(self) -> None:
        """关闭管理器并结束全部后台任务，允许重复调用。"""
        with self._lock:
            self._closed = True
            tasks = [task_id for task_id in self._tasks if task_id in self._active]
        for task_id in tasks:
            try:
                self.stop(task_id, reason="Mimir 退出")
            except Exception:
                logger.exception("结束后台任务 %s 失败", task_id)


def format_background_output(
    info: BackgroundTaskInfo, text: str, omitted: bool, limit: int,
) -> ToolResult:
    """格式化后台任务快照和增量输出，保留已有日志文件。"""
    state = "运行中" if info.running else ("已结束" if info.stop_reason else "已退出")
    heading = f"后台任务 {info.task_id}：{state}"
    if not info.running:
        heading += f" · 退出码：{info.returncode}"
    if info.stop_reason:
        heading += f" · {info.stop_reason}"
    parts = [heading]
    if omitted:
        parts.append("（较早输出已超出最近 1 MB 缓冲，完整内容请查看日志）")
    if info.error:
        parts.append(f"错误：{info.error}")
    parts.append(text or "（暂无新增输出）")
    note = f"\n完整输出已保存到 {info.log_path.as_posix()}"
    hint = info.sandbox_hint if not info.running and not info.stop_reason else ""
    remaining = max(0, limit - len(hint))
    if len(note) >= remaining:
        content = truncate_output(note, remaining)
    else:
        budget = remaining - len(note)
        content = truncate_output("\n".join(parts), budget, keep="head_tail")[:budget] + note
    failed = bool(info.error or (not info.running and info.returncode and not info.stop_reason))
    return ToolResult((hint + content)[:limit], is_error=failed)


@dataclass
class ProcessResult:
    """run_process 的执行结果。stdout / stderr 保留原始 ANSI 序列，由上层决定是否剥离。"""
    returncode: int | None
    stdout: str
    stderr: str
    elapsed: float
    timed_out: bool = False
    cancelled: bool = False
    truncated_capture: bool = False


def kill_process_tree(proc: subprocess.Popen[bytes]) -> None:
    """结束子进程及其派生的整棵进程树。"""
    if sys.platform == "win32":
        try:
            subprocess.run(
                ["taskkill", "/T", "/F", "/PID", str(proc.pid)],
                capture_output=True,
                timeout=10,
                stdin=subprocess.DEVNULL,
            )
        except (OSError, subprocess.SubprocessError):
            pass
        if proc.poll() is None:
            try:
                proc.kill()
            except OSError:
                pass
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            pass
        return

    # Unix：start_new_session=True 使 proc.pid 成为独立进程组 ID，直接向进程组发信号
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError, OSError):
        pass
    try:
        proc.wait(timeout=0.5)
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError):
        pass
    if proc.poll() is None:
        try:
            proc.kill()
        except OSError:
            pass
    try:
        proc.wait(timeout=3)
    except subprocess.TimeoutExpired:
        pass


def run_process(
    argv: Sequence[str],
    *,
    cwd: Path,
    env: Mapping[str, str],
    timeout: float,
    cancel_event: threading.Event | None = None,
    on_output: Callable[[str], None] | None = None,
    max_capture_bytes: int = DEFAULT_MAX_CAPTURE_BYTES,
    sandbox: ShellSandbox | None = None,
) -> ProcessResult:
    """启动独立进程组执行 argv，双线程读 stdout/stderr 防死锁，支持超时、取消中断与实时输出合并。"""
    started = time.monotonic()
    wrapped = sandbox.wrap(argv, cwd, env) if sandbox else WrappedCommand(argv, cwd, env)
    with closing(wrapped):
        proc, job_handle = wrapped.spawn()
        return _collect_foreground(
            proc, job_handle, started=started, timeout=timeout, cancel_event=cancel_event,
            on_output=on_output, max_capture_bytes=max_capture_bytes,
        )


def _collect_foreground(
    proc: subprocess.Popen[bytes], job_handle: int | None, *, started: float, timeout: float,
    cancel_event: threading.Event | None, on_output: Callable[[str], None] | None, max_capture_bytes: int,
) -> ProcessResult:
    out_chunks: list[bytes] = []
    err_chunks: list[bytes] = []
    truncated_flag = [False]

    emit_lock = threading.Lock()
    emit_buf: list[str] = []
    emit_size = [0]
    last_emit = [started]

    def flush_emit(force: bool = False) -> None:
        """只在 run_process 调用线程中触发 on_output：LangGraph 的 stream_writer 依赖当前线程的 ContextVar。"""
        if on_output is None:
            return
        now = time.monotonic()
        with emit_lock:
            if not emit_buf:
                return
            if not force and emit_size[0] < _EMIT_BYTES and (now - last_emit[0]) < _EMIT_INTERVAL:
                return
            payload = "".join(emit_buf)
            emit_buf.clear()
            emit_size[0] = 0
            last_emit[0] = now
        on_output(payload)

    def reader(stream, target: list[bytes]) -> None:
        captured = 0

        def receive(chunk: bytes, text: str) -> None:
            nonlocal captured
            if chunk:
                if captured < max_capture_bytes:
                    remain = max_capture_bytes - captured
                    target.append(chunk[:remain])
                    captured += min(len(chunk), remain)
                    if len(chunk) > remain:
                        truncated_flag[0] = True
                else:
                    # 超出采集上限后继续抽干管道，避免子进程阻塞
                    truncated_flag[0] = True
            if on_output is not None and text:
                with emit_lock:
                    emit_buf.append(text)
                    emit_size[0] += len(text)

        _read_process_output(stream, receive)

    t_out = threading.Thread(target=reader, args=(proc.stdout, out_chunks), daemon=True)
    t_err = threading.Thread(target=reader, args=(proc.stderr, err_chunks), daemon=True)
    t_out.start()
    t_err.start()

    timed_out = False
    cancelled = False
    deadline = started + max(0.01, float(timeout))
    try:
        while True:
            if cancel_event is not None and cancel_event.is_set():
                cancelled = True
                break
            if proc.poll() is not None:
                break
            now = time.monotonic()
            if now >= deadline:
                timed_out = True
                break
            flush_emit(force=False)
            step = min(0.05, max(0.005, deadline - now))
            if cancel_event is not None:
                cancel_event.wait(timeout=step)
            else:
                try:
                    proc.wait(timeout=step)
                    break
                except subprocess.TimeoutExpired:
                    pass
    finally:
        if proc.poll() is None:
            terminate_managed_process(proc, job_handle)
        elif job_handle is not None:
            _close_windows_job(job_handle)
        t_out.join(timeout=2.0)
        t_err.join(timeout=2.0)
        for s in (proc.stdout, proc.stderr):
            if s is not None:
                try:
                    s.close()
                except (OSError, ValueError):
                    pass

    flush_emit(force=True)
    return ProcessResult(
        returncode=proc.returncode,
        stdout=_decode(b"".join(out_chunks)),
        stderr=_decode(b"".join(err_chunks)),
        elapsed=time.monotonic() - started,
        timed_out=timed_out,
        cancelled=cancelled,
        truncated_capture=truncated_flag[0],
    )


def _decode(data: bytes) -> str:
    if not data:
        return ""
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        # Windows 的 cmd 默认输出 GBK 等本地编码
        return data.decode(locale.getpreferredencoding(False) or "utf-8", errors="replace")


def find_blocked_pattern(command: str, patterns: list[str]) -> str | None:
    """返回命令命中的第一个黑名单片段，没有命中返回 None。

    由规则式权限引擎（mimir.permissions）统一转译与评估：双方都去掉空白、引号和转义符后再按子串比较，
    同时兼容常规通配规则，保留原有函数签名供单测与旧调用方复用。
    """
    rules = build_builtin_deny_rules(patterns, include_defaults=False)
    if not rules:
        return None
    engine = PermissionEngine(Path.cwd(), builtin_deny=rules)
    denied = engine.check_shell_deny(command)
    if denied is not None and denied.matched_rule is not None:
        return denied.matched_rule.legacy_blocked_fragment or denied.matched_rule.specifier or denied.rule
    return None


# ====================== 落盘输出清理 ======================

def cleanup_expired_tool_outputs(output_dir: Path | None, *, max_age_days: int = 7) -> int:
    """清理 tool-output 目录下超过 max_age_days 天的落盘输出文件及随之变空的会话目录。返回删除的文件数。"""
    if output_dir is None or not output_dir.is_dir():
        return 0
    cutoff = time.time() - max(0, max_age_days) * 86400
    removed = 0
    try:
        entries = list(output_dir.iterdir())
    except OSError:
        return 0
    for entry in entries:
        try:
            if entry.is_file():
                if entry.stat().st_mtime < cutoff:
                    entry.unlink()
                    removed += 1
            elif entry.is_dir():
                for child in list(entry.rglob("*")):
                    try:
                        if child.is_file() and child.stat().st_mtime < cutoff:
                            child.unlink()
                            removed += 1
                    except OSError:
                        pass
                # 自底向上移除空子目录（不动 output_dir 本身）
                try:
                    if not any(entry.iterdir()):
                        entry.rmdir()
                except OSError:
                    pass
        except OSError:
            pass
    return removed


def delete_session_tool_outputs(output_dir: Path | None, thread_id: str) -> None:
    """删除指定会话对应的 tool-output 子目录（/delete 会话时调用）。"""
    if output_dir is None or not thread_id:
        return
    try:
        base = output_dir.resolve()
        target = (base / sanitize_filename_part(thread_id)).resolve()
        if target != base and target.is_relative_to(base) and target.is_dir():
            shutil.rmtree(target, ignore_errors=True)
    except OSError:
        pass


def build_shell_tools(cfg: ToolsConfig, ctx: ToolContext | None = None) -> list[BaseTool]:
    if not cfg.shell_enabled:
        return []
    if ctx is None:
        ctx = ToolContext()

    spec = ctx.shell_spec if ctx.shell_spec is not None else detect_shell(cfg.shell_executable)[0]
    session = ctx.shell if ctx.shell is not None else ShellSession(cfg.workspace)
    ctx.shell_spec = spec
    ctx.shell = session
    if not ctx.is_subagent and ctx.background is None:
        ctx.background = BackgroundTasks(cfg.shell_max_background)
    background = ctx.background
    limit = cfg.max_output_chars

    fallback_deny_engine = PermissionEngine(
        cfg.workspace,
        builtin_deny=build_builtin_deny_rules(cfg.blocked_patterns, include_defaults=False),
        shell_kind=spec.kind,
    )

    @tool
    def run_shell(
        command: Annotated[str, Field(description="要执行的命令")],
        timeout: Annotated[int, Field(description="超时时间（秒）")] = cfg.shell_timeout,
        description: Annotated[str, Field(description="一句话说明这条命令要做什么（显示给用户）")] = "",
        run_in_background: Annotated[bool, Field(description="是否后台运行：立即返回任务 ID，用 shell_output 查看输出、kill_shell 结束；timeout 只用于前台")] = False,  # noqa: E501
        unsandboxed: Annotated[bool, Field(
            strict=True, description="请求用户单次授权在沙箱外执行，需在 description 中说明原因",
        )] = False,
    ) -> str | ToolResult:
        """执行非交互式 shell 命令。前台等待结束并返回退出码、耗时和输出；开发服务器等常驻命令请设置 run_in_background=true，任务在 Mimir 退出时结束。"""  # noqa: E501
        if ctx.is_subagent and run_in_background:
            return ToolResult("错误：子智能体不支持后台运行命令（run_in_background=true），"
                              "请改为前台执行或交由主智能体启动。", is_error=True)
        engine = ctx.permission_engine if ctx.permission_engine is not None else fallback_deny_engine
        denied = engine.check_shell_deny(command)
        if denied is not None:
            return fail(f"命令{denied.reason}，已拒绝执行。请换一种不包含受禁写法的方案，或请用户手动执行。")
        if unsandboxed and not unsandboxed_approved.get():
            return fail("沙箱外执行需要用户单次授权，未执行命令。")
        if run_in_background and ctx.cancel_event.is_set():
            return fail("操作已被用户中断，未启动后台任务")
        if run_in_background and cfg.shell_output_dir is None:
            return fail("后台任务需要日志目录，请配置 tools.shell.output_dir")

        cwd, pre_notice = session.current_cwd()
        policy = ctx.sandbox_policy
        sandbox = None
        if not unsandboxed and policy.mode != "danger-full-access":
            if ctx.sandbox_backend is None:
                try:
                    ctx.sandbox_backend = detect_sandbox_backend(env_passthrough=cfg.shell_env_passthrough)
                except RuntimeError as exc:
                    return fail(str(exc))
            backend = ctx.sandbox_backend
            if isinstance(backend, LinuxSandboxBackend) and not backend.executable:
                warning = backend.available()[1]
                logger.warning(warning)
                pre_notice = f"{pre_notice}；{warning}" if pre_notice else warning
            else:
                sandbox = ShellSandbox(backend, cfg.workspace, policy)

        if ctx.snapshot_recorder is not None:
            ctx.snapshot_recorder.mark_shell_used()
        call_id = current_tool_call_id.get() or f"call-{uuid.uuid4().hex[:8]}"
        if run_in_background:
            if background is None or cfg.shell_output_dir is None:
                return fail("后台任务管理器未初始化")
            try:
                info = background.start(
                    spec.build_argv(command, track_cwd=False), command=command, cwd=cwd,
                    env=build_child_env(passthrough=cfg.shell_env_passthrough),
                    session_id=ctx.session_id, call_id=call_id, output_dir=cfg.shell_output_dir,
                    description=description, sandbox=sandbox,
                )
            except (OSError, ValueError, RuntimeError) as exc:
                return fail(str(exc))
            text = (f"已在后台启动，任务 ID：{info.task_id}。用 shell_output 查看输出，用 kill_shell 结束。"
                    f"\n完整输出已保存到 {info.log_path.as_posix()}")
            if pre_notice:
                text += f"\n提示：{pre_notice}"
            return text

        timeout = max(1, min(int(timeout), 600))
        track_cwd = spec.kind != "cmd" and not (sandbox and policy.mode == "read-only")
        cwd_file: Path | None = None
        if track_cwd:
            fd, raw_path = tempfile.mkstemp(prefix="mimir-cwd-", suffix=".txt")
            os.close(fd)
            cwd_file = Path(raw_path)

        from ..graph import _stream_writer
        writer = _stream_writer()

        def on_output(chunk: str) -> None:
            writer({"type": "tool_output", "id": call_id, "text": chunk})

        post_notice: str | None = None
        try:
            env = build_child_env(passthrough=cfg.shell_env_passthrough, cwd_file=cwd_file)
            argv = spec.build_argv(command, track_cwd=track_cwd)
            res = run_process(
                argv,
                cwd=cwd,
                env=env,
                timeout=timeout,
                cancel_event=ctx.cancel_event,
                on_output=on_output,
                sandbox=sandbox,
            )
            if track_cwd and not res.timed_out and not res.cancelled and cwd_file is not None:
                post_notice = session.update_from_file(cwd_file)
        except (OSError, ValueError, RuntimeError) as exc:
            return fail(f"Shell 执行失败：{exc}")
        finally:
            if cwd_file is not None:
                try:
                    cwd_file.unlink(missing_ok=True)
                except OSError:
                    pass

        out = strip_ansi(res.stdout.replace("\r\n", "\n")).strip()
        err = strip_ansi(res.stderr.replace("\r\n", "\n")).strip()
        notices = [n for n in (pre_notice, post_notice) if n]
        cwd_suffix = "" if session.is_at_root else f" · 当前目录：{session.relative_cwd}"

        spill_path: Path | None = None
        if cfg.shell_output_dir is not None:
            safe_session = sanitize_filename_part(ctx.session_id or "default")
            safe_call = sanitize_filename_part(call_id)
            spill_path = cfg.shell_output_dir / safe_session / f"{safe_call}.log"

        if res.timed_out:
            parts = [f"命令执行超时（{timeout} 秒），已结束整个进程树 · 耗时 {res.elapsed:.1f}s{cwd_suffix}"]
            if out:
                parts.append(f"[stdout]\n{out}")
            if err:
                parts.append(f"[stderr]\n{err}")
            if res.truncated_capture:
                parts.append("（注意：单流输出超过 10 MB 采集上限，超出部分已丢弃）")
            for n in notices:
                parts.append(f"提示：{n}")
            parts.append("如果命令本身就需要更久，请调大 timeout 参数（最大 600）。")
            return ToolResult(
                truncate_output("\n".join(parts), limit, keep="head_tail", spill_to=spill_path),
                is_error=True,
            )

        if res.cancelled:
            parts = [f"命令已被用户中断，已结束整个进程树 · 耗时 {res.elapsed:.1f}s{cwd_suffix}"]
            if out:
                parts.append(f"[stdout]\n{out}")
            if err:
                parts.append(f"[stderr]\n{err}")
            if res.truncated_capture:
                parts.append("（注意：单流输出超过 10 MB 采集上限，超出部分已丢弃）")
            for n in notices:
                parts.append(f"提示：{n}")
            return ToolResult(
                truncate_output("\n".join(parts), limit, keep="head_tail", spill_to=spill_path),
                is_error=True,
            )

        parts = [f"退出码：{res.returncode} · 耗时 {res.elapsed:.1f}s{cwd_suffix}"]
        if out:
            parts.append(f"[stdout]\n{out}")
        if err:
            parts.append(f"[stderr]\n{err}")
        if not out and not err:
            parts.append("（无输出）")
        if res.truncated_capture:
            parts.append("（注意：单流输出超过 10 MB 采集上限，超出部分已丢弃）")
        for n in notices:
            parts.append(f"提示：{n}")
        hint = sandbox.failure_hint(res.returncode, err) if sandbox else ""
        content = truncate_output("\n".join(parts), max(0, limit - len(hint)), keep="head_tail", spill_to=spill_path)
        if hint:
            return ToolResult((hint + content)[:limit], is_error=True)
        return content

    @tool
    def shell_output(
        task_id: Annotated[str, Field(description="后台任务 ID，例如 bg-1")],
        filter: Annotated[str, Field(description="可选正则，只返回新增输出中匹配的行；无匹配也消耗本次新增输出")] = "",  # noqa: E501
    ) -> str | ToolResult:
        """读取后台任务上次读取之后的新增输出，以及运行状态和退出码。任务完成不主动通知，请按需调用。"""  # noqa: E501
        if background is None:
            return fail("后台任务管理器未初始化")
        try:
            info, text, omitted = background.read(task_id, filter)
            return format_background_output(info, text, omitted, limit)
        except (OSError, ValueError, RuntimeError) as exc:
            return fail(str(exc))

    @tool
    def kill_shell(
        task_id: Annotated[str, Field(description="要结束的后台任务 ID，例如 bg-1")],
    ) -> str | ToolResult:
        """结束本次 Mimir 运行期间启动的后台任务进程树，返回最终状态和最后输出；已结束的任务可重复查询。"""  # noqa: E501
        if background is None:
            return fail("后台任务管理器未初始化")
        try:
            info, text, omitted = background.stop(task_id)
            return format_background_output(info, text, omitted, limit)
        except (OSError, ValueError, RuntimeError) as exc:
            return fail(str(exc))

    cd_rule = (
        "工作目录（cd）会在多次 run_shell 调用间保持（只读沙箱除外），但不能离开工作区；"
        "不保持环境变量、函数和别名。文件与搜索工具的相对路径始终相对工作区根目录，不受此影响。"
        if spec.kind != "cmd"
        else "不保持工作目录，也不保持环境变量、函数和别名。"
    )
    run_shell.description += (
        f"\n当前系统：{platform.system()}，使用的 shell：{spec.display_name}（{spec.executable}）。"
        f"{spec.syntax_hint()}{cd_rule}"
    )
    set_meta(run_shell, read_only=False, approval_default=True)
    set_meta(shell_output, read_only=True)
    set_meta(kill_shell, read_only=False)
    return [run_shell, shell_output, kill_shell]
