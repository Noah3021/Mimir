"""Windows 受限令牌、进程树与每条命令独立的临时目录。"""
from __future__ import annotations

import ctypes
import logging
import os
import subprocess
import sys
import tempfile
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from ctypes import wintypes
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from .base import SandboxBackend, WrappedCommand
from .policy import SandboxPolicy

logger = logging.getLogger(__name__)

_TOKEN_ASSIGN_PRIMARY = 0x0001
_TOKEN_DUPLICATE = 0x0002
_TOKEN_QUERY = 0x0008
_TOKEN_ADJUST_DEFAULT = 0x0080
_WRITE_DAC = 0x00040000
_DISABLE_MAX_PRIVILEGE = 0x0001
_LUA_TOKEN = 0x0004
_WIN_LOCAL_SYSTEM_SID = 22
_WIN_BUILTIN_ADMINISTRATORS_SID = 26
_SECURITY_MAX_SID_SIZE = 68
_TOKEN_USER = 1
_TOKEN_OWNER = 4
_TOKEN_DEFAULT_DACL = 6
_TOKEN_INTEGRITY_LEVEL = 25
_MEDIUM_RID = 0x2000
_ACL_REVISION = 2
_ACL_BUFFER_SIZE = 256
_GENERIC_ALL = 0x10000000
_FILE_ALL_ACCESS = 0x001F01FF
_OBJECT_AND_CONTAINER_INHERIT = 0x0003
_SE_FILE_OBJECT = 1
_SE_KERNEL_OBJECT = 6
_DACL_SECURITY_INFORMATION = 0x00000004
_PROTECTED_DACL_SECURITY_INFORMATION = 0x80000000
_STARTF_USESTDHANDLES = 0x0100
_CREATE_UNICODE_ENVIRONMENT = 0x0400
_EXTENDED_STARTUPINFO_PRESENT = 0x00080000
_PROC_THREAD_ATTRIBUTE_HANDLE_LIST = 0x00020002
_PROC_THREAD_ATTRIBUTE_JOB_LIST = 0x0002000D


class _SidAndAttributes(ctypes.Structure):
    _fields_ = [("Sid", wintypes.LPVOID), ("Attributes", wintypes.DWORD)]


class _StartupInfoEx(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("lpReserved", wintypes.LPWSTR), ("lpDesktop", wintypes.LPWSTR), ("lpTitle", wintypes.LPWSTR),
        ("dwX", wintypes.DWORD), ("dwY", wintypes.DWORD), ("dwXSize", wintypes.DWORD), ("dwYSize", wintypes.DWORD),
        ("dwXCountChars", wintypes.DWORD), ("dwYCountChars", wintypes.DWORD), ("dwFillAttribute", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD), ("wShowWindow", wintypes.WORD), ("cbReserved2", wintypes.WORD),
        ("lpReserved2", wintypes.LPBYTE), ("hStdInput", wintypes.HANDLE), ("hStdOutput", wintypes.HANDLE),
        ("hStdError", wintypes.HANDLE), ("lpAttributeList", wintypes.LPVOID),
    ]


class _ProcessInformation(ctypes.Structure):
    _fields_ = [
        ("hProcess", wintypes.HANDLE), ("hThread", wintypes.HANDLE),
        ("dwProcessId", wintypes.DWORD), ("dwThreadId", wintypes.DWORD),
    ]


def _windows_api():
    if sys.platform != "win32":
        raise OSError("受限令牌仅适用于 Windows")
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    security = ctypes.WinDLL("advapi32", use_last_error=True)
    handle, ptr, dword = wintypes.HANDLE, wintypes.LPVOID, wintypes.DWORD
    kernel.CloseHandle.argtypes = (handle,)
    kernel.InitializeProcThreadAttributeList.argtypes = (ptr, dword, dword, ctypes.POINTER(ctypes.c_size_t))
    kernel.UpdateProcThreadAttribute.argtypes = (ptr, dword, ctypes.c_size_t, ptr, ctypes.c_size_t, ptr, ptr)
    kernel.DeleteProcThreadAttributeList.argtypes = (ptr,)
    kernel.DeleteProcThreadAttributeList.restype = None
    security.OpenProcessToken.argtypes = (handle, dword, ctypes.POINTER(handle))
    security.CreateWellKnownSid.argtypes = (dword, ptr, ptr, ctypes.POINTER(dword))
    security.CreateRestrictedToken.argtypes = (
        handle, dword, dword, ptr, dword, ptr, dword, ptr, ctypes.POINTER(handle),
    )
    security.GetTokenInformation.argtypes = (handle, dword, ptr, dword, ctypes.POINTER(dword))
    security.GetSidSubAuthority.argtypes = (ptr, dword)
    security.GetSidSubAuthority.restype = ctypes.POINTER(dword)
    security.SetTokenInformation.argtypes = (handle, dword, ptr, dword)
    security.InitializeAcl.argtypes = (ptr, dword, dword)
    security.AddAccessAllowedAceEx.argtypes = (ptr, dword, dword, dword, ptr)
    security.SetSecurityInfo.argtypes = (handle, dword, dword, ptr, ptr, ptr, ptr)
    security.SetSecurityInfo.restype = dword
    security.SetNamedSecurityInfoW.argtypes = (wintypes.LPWSTR, dword, dword, ptr, ptr, ptr, ptr)
    security.SetNamedSecurityInfoW.restype = dword
    security.CreateProcessAsUserW.argtypes = (
        handle, wintypes.LPCWSTR, wintypes.LPWSTR, ptr, ptr, wintypes.BOOL, dword, ptr, wintypes.LPCWSTR,
        ctypes.POINTER(_StartupInfoEx), ctypes.POINTER(_ProcessInformation),
    )
    return kernel, security


def _check(result: int) -> None:
    if not result:
        if sys.platform != "win32":
            raise OSError("受限令牌仅适用于 Windows")
        raise ctypes.WinError(ctypes.get_last_error())


def _check_error_code(code: int) -> None:
    if code:
        if sys.platform != "win32":
            raise OSError("受限令牌仅适用于 Windows")
        raise ctypes.WinError(code)


def _well_known_sid(security, sid_type: int):
    sid = ctypes.create_string_buffer(_SECURITY_MAX_SID_SIZE)
    size = wintypes.DWORD(len(sid))
    _check(security.CreateWellKnownSid(sid_type, None, sid, ctypes.byref(size)))
    return sid


def _build_acl(security, sids: Sequence[int], *, access_mask: int, ace_flags: int = 0):
    acl = ctypes.create_string_buffer(_ACL_BUFFER_SIZE)
    _check(security.InitializeAcl(acl, len(acl), _ACL_REVISION))
    for sid in sids:
        _check(security.AddAccessAllowedAceEx(acl, _ACL_REVISION, ace_flags, access_mask, sid))
    return acl


def _token_user_sid(security, token: wintypes.HANDLE):
    user = ctypes.create_string_buffer(ctypes.sizeof(_SidAndAttributes) + _SECURITY_MAX_SID_SIZE)
    size = wintypes.DWORD()
    _check(security.GetTokenInformation(token, _TOKEN_USER, user, len(user), ctypes.byref(size)))
    return user, _SidAndAttributes.from_buffer(user).Sid


def _configure_token_security(security, token: wintypes.HANDLE, admin_sid) -> None:
    """在提权管理员环境下同步修正 Owner、DefaultDacl 与令牌自身 DACL，
    避免禁用 Administrators 后子进程无法访问自身句柄或管道。"""
    user_buf, user_sid = _token_user_sid(security, token)
    system_sid = _well_known_sid(security, _WIN_LOCAL_SYSTEM_SID)
    owner = wintypes.LPVOID(user_sid)
    _check(security.SetTokenInformation(token, _TOKEN_OWNER, ctypes.byref(owner), ctypes.sizeof(owner)))
    acl = _build_acl(
        security,
        (user_sid, ctypes.addressof(system_sid), ctypes.addressof(admin_sid)),
        access_mask=_GENERIC_ALL,
    )
    dacl = wintypes.LPVOID(ctypes.addressof(acl))
    _check(security.SetTokenInformation(token, _TOKEN_DEFAULT_DACL, ctypes.byref(dacl), ctypes.sizeof(dacl)))
    _check_error_code(security.SetSecurityInfo(
        token, _SE_KERNEL_OBJECT, _DACL_SECURITY_INFORMATION, None, None, acl, None,
    ))
    del user_buf


def grant_current_user_directory_access(path: str | Path) -> None:
    """将目录保护型 DACL 显式授予当前用户、SYSTEM 与 Administrators（可继承），
    解决提权进程下 Python 0o700 仅授予 OWNER RIGHTS（Administrators）导致受限令牌无法访问的问题。"""
    kernel, security = _windows_api()
    source = wintypes.HANDLE()
    _check(security.OpenProcessToken(wintypes.HANDLE(-1), _TOKEN_QUERY, ctypes.byref(source)))
    try:
        user_buf, user_sid = _token_user_sid(security, source)
        system_sid = _well_known_sid(security, _WIN_LOCAL_SYSTEM_SID)
        admin_sid = _well_known_sid(security, _WIN_BUILTIN_ADMINISTRATORS_SID)
        acl = _build_acl(
            security,
            (user_sid, ctypes.addressof(system_sid), ctypes.addressof(admin_sid)),
            access_mask=_FILE_ALL_ACCESS,
            ace_flags=_OBJECT_AND_CONTAINER_INHERIT,
        )
        _check_error_code(security.SetNamedSecurityInfoW(
            str(path),
            _SE_FILE_OBJECT,
            _DACL_SECURITY_INFORMATION | _PROTECTED_DACL_SECURITY_INFORMATION,
            None, None, acl, None,
        ))
        del user_buf
    finally:
        kernel.CloseHandle(source)


def _limit_integrity(security, token: wintypes.HANDLE) -> None:
    label = ctypes.create_string_buffer(ctypes.sizeof(_SidAndAttributes) + _SECURITY_MAX_SID_SIZE)
    size = wintypes.DWORD()
    _check(security.GetTokenInformation(token, _TOKEN_INTEGRITY_LEVEL, label, len(label), ctypes.byref(size)))
    level = security.GetSidSubAuthority(_SidAndAttributes.from_buffer(label).Sid, 0).contents
    if level.value > _MEDIUM_RID:
        level.value = _MEDIUM_RID
        _check(security.SetTokenInformation(token, _TOKEN_INTEGRITY_LEVEL, label, size.value))


@contextmanager
def _restricted_token(kernel, security) -> Iterator[wintypes.HANDLE]:
    source = wintypes.HANDLE()
    token = wintypes.HANDLE()
    access = _TOKEN_ASSIGN_PRIMARY | _TOKEN_DUPLICATE | _TOKEN_QUERY | _TOKEN_ADJUST_DEFAULT | _WRITE_DAC
    _check(security.OpenProcessToken(wintypes.HANDLE(-1), access, ctypes.byref(source)))
    try:
        admin = _well_known_sid(security, _WIN_BUILTIN_ADMINISTRATORS_SID)
        disabled = _SidAndAttributes(ctypes.addressof(admin), 0)
        _check(security.CreateRestrictedToken(
            source, _DISABLE_MAX_PRIVILEGE | _LUA_TOKEN, 1, ctypes.byref(disabled), 0, None, 0, None,
            ctypes.byref(token),
        ))
    finally:
        kernel.CloseHandle(source)
    try:
        _configure_token_security(security, token, admin)
        _limit_integrity(security, token)
        yield token
    finally:
        kernel.CloseHandle(token)


def _launch_restricted(
    argv: Sequence[str], cwd: str, env: Mapping[str, str], flags: int, std_handles: tuple[int, int, int], job: int,
) -> _ProcessInformation:
    """创建时即加入 Job，只继承本次命令的标准流句柄。"""
    kernel, security = _windows_api()
    handles = (wintypes.HANDLE * 3)(*std_handles)
    jobs = (wintypes.HANDLE * 1)(job)
    size = ctypes.c_size_t()
    kernel.InitializeProcThreadAttributeList(None, 2, 0, ctypes.byref(size))
    attributes = ctypes.create_string_buffer(size.value)
    _check(kernel.InitializeProcThreadAttributeList(attributes, 2, 0, ctypes.byref(size)))
    try:
        for key, values in ((_PROC_THREAD_ATTRIBUTE_HANDLE_LIST, handles), (_PROC_THREAD_ATTRIBUTE_JOB_LIST, jobs)):
            _check(kernel.UpdateProcThreadAttribute(attributes, 0, key, values, ctypes.sizeof(values), None, None))
        startup = _StartupInfoEx(cb=ctypes.sizeof(_StartupInfoEx), dwFlags=_STARTF_USESTDHANDLES)
        startup.hStdInput, startup.hStdOutput, startup.hStdError = std_handles
        startup.lpAttributeList = ctypes.addressof(attributes)
        info = _ProcessInformation()
        command = ctypes.create_unicode_buffer(subprocess.list2cmdline(argv))
        block = ctypes.create_unicode_buffer("".join(f"{key}={env[key]}\0" for key in sorted(env, key=str.upper)))
        flags |= _CREATE_UNICODE_ENVIRONMENT | _EXTENDED_STARTUPINFO_PRESENT
        with _restricted_token(kernel, security) as token:
            _check(security.CreateProcessAsUserW(
                token, None, command, None, None, True, flags, block, cwd, ctypes.byref(startup), ctypes.byref(info),
            ))
        kernel.CloseHandle(info.hThread)
        return info
    finally:
        kernel.DeleteProcThreadAttributeList(attributes)


class _RestrictedPopen(subprocess.Popen[bytes]):
    """沿用 Popen 的管道管理、等待和退出码处理，用受限令牌创建进程。"""

    _job: int
    _command: WrappedCommand

    def __init__(self, command: WrappedCommand, job: int, merge_stderr: bool):
        if sys.platform != "win32":
            raise OSError("受限令牌仅适用于 Windows")
        self._job = job
        self._command = command
        super().__init__(
            list(command.argv), cwd=str(command.cwd), env=dict(command.env), stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT if merge_stderr else subprocess.PIPE,
            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP,
        )

    def _execute_child(
        self, args, executable, preexec_fn, close_fds, pass_fds, cwd, env, startupinfo, creationflags, shell,
        p2cread, p2cwrite, c2pread, c2pwrite, errread, errwrite, *unused,
    ):
        try:
            info = _launch_restricted(args, cwd, env, creationflags, (p2cread, c2pwrite, errwrite), self._job)
        finally:
            cast(Any, self)._close_pipe_fds(p2cread, p2cwrite, c2pread, c2pwrite, errread, errwrite)
        self._handle = cast(Any, subprocess).Handle(info.hProcess)
        self.pid = info.dwProcessId
        self._child_created = True


@dataclass(frozen=True)
class _RestrictedCommand(WrappedCommand):
    temporary: tempfile.TemporaryDirectory[str]

    def spawn(self, *, merge_stderr: bool = False) -> tuple[subprocess.Popen[bytes], int]:
        from ..tools.shell import _close_windows_job, _create_windows_job

        job = None
        try:
            job = _create_windows_job()
            return _RestrictedPopen(self, job, merge_stderr), job
        except BaseException:
            if job is not None:
                _close_windows_job(job)
            self.close()
            raise

    def close(self) -> None:
        try:
            self.temporary.cleanup()
        except OSError as exc:
            logger.warning("清理沙箱临时目录 %s 失败：%s", self.temporary.name, exc)


class WindowsSandboxBackend(SandboxBackend):
    name = "Windows Restricted Token"
    _is_windows = True

    def available(self) -> tuple[bool, str]:
        try:
            with _restricted_token(*_windows_api()):
                return True, "Job Object 进程树管理、受限令牌与环境变量清洗，尚无文件系统和网络硬隔离"
        except OSError as exc:
            return False, f"无法启用 Windows 受限令牌：{exc}"

    def _wrap(self, command: WrappedCommand, workspace: Path, policy: SandboxPolicy) -> WrappedCommand:
        removed = {"HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "TEMP", "TMP", "TMPDIR"}
        child_env = {key: value for key, value in command.env.items() if key.upper() not in removed}
        temporary = tempfile.TemporaryDirectory(prefix="mimir-shell-")
        if os.name == "nt":
            try:
                grant_current_user_directory_access(temporary.name)
            except BaseException:
                temporary.cleanup()
                raise
        child_env.update(TEMP=temporary.name, TMP=temporary.name, TMPDIR=temporary.name)
        return _RestrictedCommand(command.argv, command.cwd, child_env, temporary)
