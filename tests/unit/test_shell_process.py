"""进程执行引擎（run_process / kill_process_tree）单元测试。"""
from __future__ import annotations

import ctypes
import os
import shutil
import sys
import threading
import time
from pathlib import Path

import pytest

from mimir.tools.shell import ShellSpec, _AnsiStripper, _read_process_output, _spawn_process, run_process


def _pid_alive(pid: int) -> bool:
    """跨平台判断指定 PID 对应的进程是否仍在运行。"""
    if os.name == "nt":
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        STILL_ACTIVE = 259
        handle = ctypes.windll.kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if not handle:
            return False
        try:
            code = ctypes.c_ulong()
            if not ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
                return False
            return code.value == STILL_ACTIVE
        finally:
            ctypes.windll.kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _wait_pid_dead(pid: int, timeout: float = 3.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not _pid_alive(pid):
            return True
        time.sleep(0.05)
    return not _pid_alive(pid)


def _wait_for_file(path: Path, timeout: float = 5.0) -> str:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if path.is_file():
            content = path.read_text(encoding="utf-8").strip()
            if content:
                return content
        time.sleep(0.05)
    raise AssertionError(f"超时未等到文件写入：{path}")


def test_stdout_and_stderr_separated(workspace):
    code = "import sys; print('out-line'); print('err-line', file=sys.stderr)"
    res = run_process([sys.executable, "-c", code], cwd=workspace, env=os.environ, timeout=10)
    assert res.returncode == 0
    assert res.timed_out is False and res.cancelled is False
    assert "out-line" in res.stdout and "err-line" not in res.stdout
    assert "err-line" in res.stderr and "out-line" not in res.stderr


def test_timeout_kills_parent_and_grandchild(workspace, tmp_path):
    """超时后父进程与其派生的孙进程都必须被彻底结束（Windows 和 Linux 均适用）。"""
    pid_file = tmp_path / "child.pid"
    script = (
        "import subprocess, sys, time\n"
        f"child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
        f"open({str(pid_file)!r}, 'w', encoding='utf-8').write(str(child.pid))\n"
        "print('started', flush=True)\n"
        "time.sleep(60)\n"
    )
    res = run_process([sys.executable, "-c", script], cwd=workspace, env=os.environ, timeout=1.0)
    assert res.timed_out is True
    assert res.cancelled is False
    assert "started" in res.stdout
    child_pid = int(_wait_for_file(pid_file, timeout=1.0))
    assert _wait_pid_dead(child_pid), f"孙进程 {child_pid} 在超时后仍然存活"


def test_cancel_event_stops_quickly_and_kills_tree(workspace, tmp_path):
    pid_file = tmp_path / "cancel_child.pid"
    script = (
        "import subprocess, sys, time\n"
        f"child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
        f"open({str(pid_file)!r}, 'w', encoding='utf-8').write(str(child.pid))\n"
        "print('ready', flush=True)\n"
        "time.sleep(60)\n"
    )
    cancel = threading.Event()
    ready = threading.Event()

    def on_out(chunk: str):
        if "ready" in chunk:
            ready.set()

    def trigger_cancel():
        assert ready.wait(timeout=5.0)
        cancel.set()

    t = threading.Thread(target=trigger_cancel, daemon=True)
    t.start()
    started = time.monotonic()
    res = run_process(
        [sys.executable, "-c", script],
        cwd=workspace,
        env=os.environ,
        timeout=30.0,
        cancel_event=cancel,
        on_output=on_out,
    )
    t.join(timeout=2.0)
    assert res.cancelled is True
    assert res.timed_out is False
    assert (time.monotonic() - started) < 5.0
    child_pid = int(_wait_for_file(pid_file, timeout=1.0))
    assert _wait_pid_dead(child_pid), f"取消后孙进程 {child_pid} 仍然存活"


def test_on_output_receives_incremental_ansi_chunks(workspace):
    script = (
        "import time\n"
        "print('\\x1b[32mstep1\\x1b[0m', flush=True)\n"
        "time.sleep(0.15)\n"
        "print('\\x1b[33mstep2\\x1b[0m', flush=True)\n"
    )
    seen: list[tuple[float, str]] = []
    res = run_process(
        [sys.executable, "-c", script],
        cwd=workspace,
        env=os.environ,
        timeout=10.0,
        on_output=lambda text: seen.append((time.monotonic(), text)),
    )
    assert res.returncode == 0
    combined = "".join(t for _, t in seen)
    assert "\x1b[32mstep1\x1b[0m" in combined
    assert "\x1b[33mstep2\x1b[0m" in combined
    assert len(seen) >= 2  # 分段实时收到，而不是结束后一次性收到


def test_max_capture_bytes_drains_pipe_without_deadlock(workspace):
    # 生成超过 64KB 的输出，采集上限设为 1024 字节，确认不阻塞且标记 truncated_capture
    script = "import sys; sys.stdout.write('A' * 100000); sys.stdout.flush()"
    res = run_process(
        [sys.executable, "-c", script],
        cwd=workspace,
        env=os.environ,
        timeout=10.0,
        max_capture_bytes=1024,
    )
    assert res.returncode == 0
    assert res.truncated_capture is True
    assert len(res.stdout) == 1024


def test_spawn_process_merges_stdout_and_stderr(workspace):
    script = "import sys; print('out', flush=True); print('err', file=sys.stderr, flush=True)"
    with _spawn_process([sys.executable, "-u", "-c", script], cwd=workspace,
                        env=os.environ, merge_stderr=True) as proc:
        chunks = []
        _read_process_output(proc.stdout, lambda raw, text: chunks.append(text))
        assert proc.wait(timeout=5) == 0
    assert "".join(chunks).replace("\r\n", "\n") == "out\nerr\n"
    assert proc.stderr is None


@pytest.mark.parametrize("encoding", ["utf-8", "gbk"])
def test_output_decodes_chinese_split_between_chunks(monkeypatch, encoding):
    text = "中文末行"
    chunks = iter(bytes([b]) for b in text.encode(encoding))

    class Stream:
        def read(self, size):
            return next(chunks, b"")

    monkeypatch.setattr("mimir.tools.shell.locale.getpreferredencoding", lambda _: "gbk")
    received = []
    _read_process_output(Stream(), lambda raw, decoded: received.append(decoded))
    assert "".join(received) == text


@pytest.mark.parametrize("control", [
    "\x1b[31m", "\x1b[0m", "\x1b]0;窗口标题\x07", "\x1b]8;;https://example.com\x1b\\", "\x1b(B",
])
def test_ansi_stripper_handles_split_sequences(control):
    cleaner = _AnsiStripper()
    assert "".join(cleaner.feed(c) for c in f"前{control}后") == "前后"


def test_streamed_chinese_matches_final_output_without_newline(workspace):
    chunks = []
    script = "import sys; sys.stdout.buffer.write(('中' * 5000).encode('utf-8')); sys.stdout.flush()"
    res = run_process([sys.executable, "-u", "-c", script], cwd=workspace,
                      env=os.environ, timeout=10, on_output=chunks.append)
    assert res.returncode == 0
    assert res.stdout == "中" * 5000
    assert "".join(chunks) == res.stdout


@pytest.mark.skipif(not (shutil.which("pwsh") or shutil.which("powershell")), reason="需要 PowerShell")
@pytest.mark.parametrize("command, expected", [
    ("& '{python}' -c 'import sys; sys.exit(7)'", 7),
    ("exit 9", 9),
    ("Write-Error 'expected error'", 1),
])
def test_powershell_exit_code_without_cwd_tracking(workspace, command, expected):
    executable = shutil.which("pwsh") or shutil.which("powershell")
    spec = ShellSpec(kind="pwsh", executable=executable, display_name="PowerShell")
    python = sys.executable.replace("'", "''")
    argv = spec.build_argv(command.format(python=python), track_cwd=False)
    res = run_process(argv, cwd=workspace, env=os.environ, timeout=10)
    assert res.returncode == expected
