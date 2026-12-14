"""平台沙箱的命令构造、隔离能力和进程启动。"""
from __future__ import annotations

import ctypes
import json
import os
import shutil
import sys
import tempfile
from ctypes import wintypes
from pathlib import Path, PurePosixPath
from unittest.mock import Mock

import pytest

from mimir.sandbox import (
    LinuxSandboxBackend,
    MacOSSandboxBackend,
    SandboxPolicy,
    WindowsSandboxBackend,
    detect_sandbox_backend,
    windows,
)
from mimir.tools import shell

ARGV = ["/bin/sh", "-c", "printf '%s' 'a b'"]


@pytest.mark.parametrize("platform, expected", [
    ("linux", LinuxSandboxBackend), ("darwin", MacOSSandboxBackend), ("win32", WindowsSandboxBackend),
])
def test_detect_current_platform(monkeypatch, platform, expected):
    monkeypatch.setattr(sys, "platform", platform)
    assert isinstance(detect_sandbox_backend(), expected)


def test_unsupported_platform_is_explicit():
    with pytest.raises(RuntimeError, match="freebsd"):
        detect_sandbox_backend("freebsd")


@pytest.mark.parametrize("platform", ["linux", "darwin", "win32"])
def test_full_access_keeps_env_filtering_without_platform_tools(platform, workspace, monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda name: None)
    backend = detect_sandbox_backend(platform, env_passthrough=["BUILD_TOKEN"])
    env = {"TEST_API_KEY": "hidden", "BUILD_TOKEN": "allowed", "HTTPS_PROXY": "proxy"}
    command = backend.wrap_command(
        ARGV, cwd=workspace, workspace=workspace, env=env, policy=SandboxPolicy(mode="danger-full-access"),
    )
    assert command.argv == ARGV and command.cwd == workspace
    assert "TEST_API_KEY" not in command.env
    assert command.env["BUILD_TOKEN"] == "allowed" and command.env["HTTPS_PROXY"] == "proxy"
    assert "TEST_API_KEY" in env
    spawn = Mock(return_value=(object(), None))
    monkeypatch.setattr(shell, "spawn_managed_process", spawn)
    assert command.spawn(merge_stderr=True) == spawn.return_value
    spawn.assert_called_once_with(ARGV, cwd=workspace, env=command.env, merge_stderr=True)
    command.close()


@pytest.mark.parametrize("platform, name", [("linux", "bubblewrap"), ("darwin", "sandbox-exec")])
def test_missing_backend_never_runs_unwrapped(platform, name, workspace, monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda name: None)
    backend = detect_sandbox_backend(platform)
    available, message = backend.available()
    assert not available and name in message
    with pytest.raises(RuntimeError, match=name):
        backend.wrap_command(ARGV, cwd=workspace, workspace=workspace, env={}, policy=SandboxPolicy())


def test_bubblewrap_workspace_mounts_and_private_tmp(monkeypatch, workspace, tmp_path):
    monkeypatch.setattr(shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    backend = detect_sandbox_backend("linux")
    assert backend.available()[0]
    parent = tmp_path.resolve()
    cache = parent / "cache"
    cwd_file = parent / "mimir-cwd-test.txt"
    cwd_file.touch()
    policy = SandboxPolicy(extra_read_dirs=(parent, workspace / "src"), extra_write_dirs=(cache,))
    command = backend.wrap_command(
        ARGV, cwd=workspace / "src", workspace=workspace, policy=policy,
        env={"TMPDIR": "/old", "MIMIR_CWD_FILE": str(cwd_file)},
    )
    args = command.argv
    assert args[0] == "/usr/bin/bwrap"
    assert "--die-with-parent" in args and "--unshare-net" in args
    assert args[args.index("--tmpfs") + 1] == command.env["TMPDIR"] == "/tmp"
    for directory in ("/usr", "/bin", "/lib", "/etc", str(parent)):
        index = args.index(directory)
        assert args[index - 1:index + 2] == ["--ro-bind", directory, directory]
    for path in (workspace.resolve(), cache, cwd_file):
        index = args.index(str(path))
        assert args.index(str(parent)) < index
        assert args[index - 1:index + 2] == ["--bind", str(path), str(path)]
    assert args[args.index("--chdir"):] == ["--chdir", str((workspace / "src").resolve()), "--", *ARGV]
    assert str((workspace / "src").resolve()) not in args[:args.index("--chdir")]


@pytest.mark.parametrize("target", ["outside.txt", "temp"])
def test_bubblewrap_cwd_tracking_cannot_grant_other_mounts(monkeypatch, workspace, tmp_path, target):
    monkeypatch.setattr(shutil, "which", lambda name: "/bin/bwrap")
    (tmp_path / "temp").mkdir()
    (tmp_path / "outside.txt").touch()
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "temp"))
    candidate = str((tmp_path / target).resolve())
    command = detect_sandbox_backend("linux").wrap_command(
        ARGV, cwd=workspace, workspace=workspace, env={"MIMIR_CWD_FILE": candidate}, policy=SandboxPolicy(),
    )
    assert candidate not in command.argv


def test_bubblewrap_read_only_with_network(monkeypatch, workspace):
    monkeypatch.setattr(shutil, "which", lambda name: "/bin/bwrap")
    policy = SandboxPolicy(mode="read-only", network=True, extra_write_dirs=(workspace,))
    command = detect_sandbox_backend("linux").wrap_command(
        ARGV, cwd=workspace, workspace=workspace, env={"MIMIR_CWD_FILE": "/tmp/mimir-cwd.txt"}, policy=policy,
    )
    args = command.argv
    assert "--unshare-net" not in args and "--bind" not in args
    assert args[args.index(str(workspace.resolve())) - 1] == "--ro-bind"
    assert args[args.index("--remount-ro") + 1] == "/tmp"


def test_seatbelt_canonical_paths_and_quoting(monkeypatch, tmp_path):
    monkeypatch.setattr(shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "temp"))
    backend = detect_sandbox_backend("darwin")
    assert backend.available()[0]
    workspace = Mock(spec=Path)
    workspace.resolve.return_value = PurePosixPath('/private/var/项目 "例子"')
    cache, docs = tmp_path / "cache", tmp_path / "docs"
    policy = SandboxPolicy(extra_read_dirs=(docs,), extra_write_dirs=(cache,))
    command = backend.wrap_command(ARGV, cwd=tmp_path, workspace=workspace, env={}, policy=policy)
    assert command.argv[:2] == ["/usr/bin/sandbox-exec", "-p"]
    assert command.argv[3:] == ARGV
    profile = command.argv[2]
    assert "(deny network*)" in profile and "(deny file-read* file-write*)" in profile
    reads = next(line for line in profile.splitlines() if line.startswith("(allow file-read*"))
    writes = next(line for line in profile.splitlines() if line.startswith("(allow file-write* (subpath"))
    assert '"/System"' in reads and '"/System"' not in writes
    docs_path = json.dumps(str(docs.resolve()), ensure_ascii=False)
    assert docs_path in reads and docs_path not in writes
    for path in (str(workspace.resolve()), "/private/tmp", str((tmp_path / "temp").resolve()), str(cache.resolve())):
        assert json.dumps(path, ensure_ascii=False) in writes
        assert json.dumps(path, ensure_ascii=False) in reads


def test_seatbelt_read_only_with_network(monkeypatch, workspace):
    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/sandbox-exec")
    command = detect_sandbox_backend("darwin").wrap_command(
        ARGV, cwd=workspace, workspace=workspace, env={}, policy=SandboxPolicy(mode="read-only", network=True),
    )
    profile = command.argv[2]
    assert "(deny network*)" not in profile
    assert "(allow file-write* (subpath" not in profile
    assert json.dumps(str(workspace.resolve()), ensure_ascii=False) in profile


def test_windows_separate_temporary_dirs_and_proxy_cleanup(workspace, tmp_path, monkeypatch):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    backend = detect_sandbox_backend("win32", env_passthrough=("build_token",))
    env = {
        "http_proxy": "proxy", "Https_Proxy": "proxy", "ALL_PROXY": "proxy", "Temp": "old", "TMPDIR": "old",
        "PRIVATE_TOKEN": "hidden", "BUILD_TOKEN": "allowed", "MIMIR_CWD_FILE": "cwd.txt",
    }
    commands = [
        backend.wrap_command(ARGV, cwd=workspace, workspace=workspace, env=env, policy=SandboxPolicy(mode=mode))
        for mode in ("read-only", "workspace-write")
    ]
    try:
        assert commands[0].env["TEMP"] != commands[1].env["TEMP"]
        for command in commands:
            child = command.env
            assert child["TEMP"] == child["TMP"] == child["TMPDIR"]
            assert Path(child["TEMP"]).is_dir()
            assert not {"http_proxy", "Https_Proxy", "ALL_PROXY", "Temp", "PRIVATE_TOKEN"}.intersection(child)
            assert child["BUILD_TOKEN"] == "allowed" and child["MIMIR_CWD_FILE"] == "cwd.txt"
    finally:
        for command in commands:
            command.close()
    assert all(not Path(command.env["TEMP"]).exists() for command in commands)


def test_windows_token_unavailable(monkeypatch):
    monkeypatch.setattr(windows, "_windows_api", Mock(side_effect=OSError("token unavailable")))
    available, message = detect_sandbox_backend("win32").available()
    assert not available and "token unavailable" in message


@pytest.mark.parametrize("initial", [0x1000, 0x2000, 0x3000])
def test_windows_restricts_admin_and_caps_integrity(monkeypatch, initial):
    kernel, security = Mock(), Mock()
    security.SetSecurityInfo.return_value = 0
    monkeypatch.setattr(windows, "_windows_api", lambda: (kernel, security))
    level = wintypes.DWORD(initial)
    security.GetSidSubAuthority.return_value = ctypes.pointer(level)
    available, message = detect_sandbox_backend("win32").available()
    assert available and "尚无文件系统和网络硬隔离" in message
    sid_types = [call.args[0] for call in security.CreateWellKnownSid.call_args_list]
    assert sid_types == [26, 22]
    assert security.CreateRestrictedToken.call_args.args[1:3] == (5, 1)
    assert level.value == min(initial, 0x2000)
    token_classes = [call.args[1] for call in security.SetTokenInformation.call_args_list]
    expected_classes = [4, 6, 25] if initial > 0x2000 else [4, 6]
    assert token_classes == expected_classes
    security.SetSecurityInfo.assert_called_once()
    assert kernel.CloseHandle.call_count == 2


def test_windows_launch_passes_job_and_only_standard_handles(monkeypatch):
    kernel, security = Mock(), Mock()
    security.SetSecurityInfo.return_value = 0
    monkeypatch.setattr(windows, "_windows_api", lambda: (kernel, security))
    security.GetSidSubAuthority.return_value = ctypes.pointer(wintypes.DWORD(0x2000))

    def init_attributes(buffer, count, flags, size):
        size._obj.value = 64
        return buffer is not None

    kernel.InitializeProcThreadAttributeList.side_effect = init_attributes
    windows._launch_restricted(
        ["cmd.exe", "/c", "echo ok"], "C:\\work", {"TEMP": "tmp", "Path": "bin"}, 0, (3, 4, 5), 12,
    )
    attributes = {call.args[2]: list(call.args[3]) for call in kernel.UpdateProcThreadAttribute.call_args_list}
    assert attributes == {0x20002: [3, 4, 5], 0x2000D: [12]}
    launch = security.CreateProcessAsUserW.call_args.args
    assert launch[0] is security.CreateRestrictedToken.call_args.args[-1]._obj
    assert launch[2].value == 'cmd.exe /c "echo ok"'
    assert launch[5] and launch[6] == 0x80400
    assert launch[7][:] == "Path=bin\0TEMP=tmp\0\0"
    assert launch[8] == "C:\\work"
    startup = launch[9]._obj
    assert (startup.hStdInput, startup.hStdOutput, startup.hStdError) == (3, 4, 5)
    kernel.DeleteProcThreadAttributeList.assert_called_once()


def test_windows_launch_failure_closes_job_and_temp_without_retry(workspace, monkeypatch):
    monkeypatch.setattr(tempfile, "tempdir", str(workspace))
    monkeypatch.setattr(shell, "_create_windows_job", lambda: 123)
    close_job = Mock()
    monkeypatch.setattr(shell, "_close_windows_job", close_job)
    spawn = Mock(side_effect=OSError("restricted launch failed"))
    monkeypatch.setattr(windows, "_RestrictedPopen", spawn)
    monkeypatch.setattr(shell, "spawn_managed_process", Mock(side_effect=AssertionError("意外的沙箱外重试")))
    command = detect_sandbox_backend("win32").wrap_command(
        ARGV, cwd=workspace, workspace=workspace, env={}, policy=SandboxPolicy(),
    )
    with pytest.raises(OSError, match="restricted launch failed"):
        command.spawn(merge_stderr=True)
    spawn.assert_called_once_with(command, 123, True)
    close_job.assert_called_once_with(123)
    assert not Path(command.env["TEMP"]).exists()


@pytest.mark.skipif(sys.platform != "win32", reason="需要 Windows 受限令牌和 Job Object")
@pytest.mark.parametrize("merge_stderr", [False, True])
def test_windows_native_process_is_filtered_and_in_job(workspace, monkeypatch, merge_stderr):
    monkeypatch.setattr(tempfile, "tempdir", str(workspace))
    script = """
import ctypes, os, sys
from ctypes import wintypes
security = ctypes.WinDLL('advapi32')
token = wintypes.HANDLE()
filtered, size = wintypes.DWORD(), wintypes.DWORD()
assert security.OpenProcessToken(wintypes.HANDLE(-1), 8, ctypes.byref(token))
assert security.GetTokenInformation(token, 21, ctypes.byref(filtered), 4, ctypes.byref(size))
assert filtered.value, f'TokenHasRestrictions={filtered.value}'
assert os.path.isdir(os.environ['TEMP']), f'TEMP={os.environ[\"TEMP\"]!r}'
print(sys.argv[1], flush=True)
print('stderr', file=sys.stderr)
sys.exit(7)
"""
    backend = detect_sandbox_backend()
    assert backend.available()[0]
    command = backend.wrap_command(
        [sys.executable, "-I", "-X", "utf8", "-c", script, '中文 "with spaces"'],
        cwd=workspace, workspace=workspace, env=os.environ, policy=SandboxPolicy(),
    )
    try:
        process, job = command.spawn(merge_stderr=merge_stderr)
        try:
            assigned = wintypes.BOOL()
            kernel = ctypes.WinDLL("kernel32")
            assert kernel.IsProcessInJob(wintypes.HANDLE(process._handle), wintypes.HANDLE(job), ctypes.byref(assigned))
            assert assigned.value
            stdout, stderr = process.communicate(timeout=10)
            assert process.returncode == 7, (stdout, stderr)
            assert stdout.decode("utf-8").splitlines() == ['中文 "with spaces"'] + (["stderr"] if merge_stderr else [])
            assert stderr is None if merge_stderr else stderr.strip() == b"stderr"
        finally:
            shell.terminate_managed_process(process, job)
    finally:
        command.close()
    assert not Path(command.env["TEMP"]).exists()
