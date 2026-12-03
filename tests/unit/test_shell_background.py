"""后台任务管理：增量输出、运行名额、日志和进程回收。"""
from __future__ import annotations

import os
import sys
import time

import pytest

from mimir.tools.shell import BackgroundTasks
from tests.unit.test_shell_process import _pid_alive, _wait_for_file, _wait_pid_dead


@pytest.fixture
def make_background():
    managers = []

    def create(limit=2):
        manager = BackgroundTasks(limit)
        managers.append(manager)
        return manager

    yield create
    for manager in managers:
        manager.close()


def start(manager, workspace, tmp_path, script, **overrides):
    args = dict(command="测试命令", cwd=workspace, env=os.environ, session_id="session-one",
                call_id="call-one", output_dir=tmp_path / "output", description="测试后台输出")
    args.update(overrides)
    return manager.start([sys.executable, "-u", "-c", script], **args)


def wait_finished(manager, task_id, timeout=5):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        info = next(t for t in manager.list_tasks() if t.task_id == task_id)
        if not info.running:
            return info
        time.sleep(0.02)
    raise AssertionError(f"后台任务 {task_id} 未按时退出")


def test_incremental_read_and_session_metadata(make_background, workspace, tmp_path):
    manager = make_background()
    gate = tmp_path / "continue"
    script = (
        "import pathlib, time\n"
        "print('first', flush=True)\n"
        f"while not pathlib.Path({str(gate)!r}).exists(): time.sleep(0.02)\n"
        "print('second', flush=True)\n"
    )
    before = time.monotonic()
    info = start(manager, workspace, tmp_path, script)
    assert time.monotonic() - before < 2
    assert info.task_id == "bg-1" and info.session_id == "session-one"
    assert info.call_id == "call-one" and info.cwd == workspace
    assert info.log_path.parent.name == "session-one"
    assert info.log_path.name.startswith("call-one-bg-1-")

    first = ""
    deadline = time.monotonic() + 5
    while "first" not in first and time.monotonic() < deadline:
        first += manager.read(info.task_id)[1]
        time.sleep(0.02)
    assert first.strip() == "first"
    manager.list_tasks()
    assert manager.read(info.task_id)[1] == ""
    gate.write_text("go", encoding="utf-8")
    finished = wait_finished(manager, info.task_id)
    assert finished.returncode == 0
    assert manager.running_count() == 0
    state, text, omitted = manager.read(info.task_id)
    assert text.strip() == "second" and omitted is False
    assert state.log_path == info.log_path
    assert info.log_path.read_text(encoding="utf-8") == "first\nsecond\n"


def test_filter_consumes_all_new_output_and_invalid_regex_preserves_cursor(make_background, workspace, tmp_path):
    manager = make_background()
    info = start(manager, workspace, tmp_path, "print('INFO start\\nERROR broken\\nINFO end')")
    wait_finished(manager, info.task_id)
    with pytest.raises(ValueError, match="正则语法错误"):
        manager.read(info.task_id, filter="[")
    assert manager.read(info.task_id, filter="ERROR")[1].strip() == "ERROR broken"
    assert manager.read(info.task_id)[1] == ""


def test_no_filter_matches_still_advances_cursor(make_background, workspace, tmp_path):
    manager = make_background()
    info = start(manager, workspace, tmp_path, "print('INFO only')")
    wait_finished(manager, info.task_id)
    assert manager.read(info.task_id, filter="ERROR")[1] == ""
    assert manager.read(info.task_id)[1] == ""


def test_limit_and_release_after_stop(make_background, workspace, tmp_path):
    manager = make_background(1)
    info = start(manager, workspace, tmp_path, "import time; print('ready', flush=True); time.sleep(60)")
    with pytest.raises(ValueError, match="上限 1.*bg-1"):
        start(manager, workspace, tmp_path, "print('blocked')")
    stopped, _, _ = manager.stop(info.task_id)
    assert stopped.running is False and stopped.stop_reason == "用户结束"
    assert manager.running_count() == 0
    assert not _pid_alive(info.pid)
    again = start(manager, workspace, tmp_path, "print('again')")
    assert again.task_id == "bg-2"
    wait_finished(manager, again.task_id)
    assert manager.stop(info.task_id)[0].returncode == stopped.returncode


def test_quick_failure_keeps_exit_code_and_unread_output(make_background, workspace, tmp_path):
    manager = make_background()
    info = start(manager, workspace, tmp_path, "import sys; print('failed', flush=True); sys.exit(7)")
    wait_finished(manager, info.task_id)
    listed = manager.list_tasks()[0]
    assert listed.returncode == 7 and listed.running is False
    assert manager.read(info.task_id)[1].strip() == "failed"


def test_ring_buffer_is_bounded_and_log_remains_complete(make_background, workspace, tmp_path):
    manager = make_background()
    payload = "中" * 4000000
    script = "import sys; sys.stdout.buffer.write(('中' * 4000000).encode('utf-8')); sys.stdout.flush()"
    info = start(manager, workspace, tmp_path, script)
    wait_finished(manager, info.task_id, timeout=20)
    state, text, omitted = manager.read(info.task_id)
    assert omitted is True
    assert 0 < len(text.encode("utf-8")) <= 1024 * 1024
    assert set(text) == {"中"}
    assert state.log_path.read_text(encoding="utf-8") == payload
    assert manager.read(info.task_id)[1] == ""


def test_merged_output_without_ansi_or_trailing_newline(make_background, workspace, tmp_path):
    manager = make_background()
    script = (
        "import sys\n"
        "sys.stdout.buffer.write('\\x1b[31m中文\\x1b[0m'.encode('utf-8')); sys.stdout.flush()\n"
        "sys.stderr.buffer.write('末行'.encode('utf-8')); sys.stderr.flush()\n"
    )
    info = start(manager, workspace, tmp_path, script)
    wait_finished(manager, info.task_id)
    assert manager.read(info.task_id)[1] == "中文末行"
    assert info.log_path.read_text(encoding="utf-8") == "中文末行"


def test_start_failure_releases_slot_and_removes_log(make_background, workspace, tmp_path, monkeypatch):
    manager = make_background(1)

    def fail_spawn(*args, **kwargs):
        raise OSError("进程启动失败")

    monkeypatch.setattr("mimir.tools.shell._spawn_process", fail_spawn)
    with pytest.raises(OSError, match="进程启动失败"):
        start(manager, workspace, tmp_path, "print('no')")
    assert manager.running_count() == 0 and manager.list_tasks() == []
    assert not list((tmp_path / "output").rglob("*.log"))


def test_log_open_failure_does_not_start_process(make_background, workspace, tmp_path, monkeypatch):
    manager = make_background()

    def fail_log(**kwargs):
        raise PermissionError("日志目录不可写")

    def unexpected_spawn(*args, **kwargs):
        raise AssertionError("日志打开失败时不应启动进程")

    monkeypatch.setattr("mimir.tools.shell.tempfile.NamedTemporaryFile", fail_log)
    monkeypatch.setattr("mimir.tools.shell._spawn_process", unexpected_spawn)
    with pytest.raises(PermissionError, match="日志目录不可写"):
        start(manager, workspace, tmp_path, "print('no')")
    assert manager.running_count() == 0 and manager.list_tasks() == []


def test_stop_and_close_kill_process_tree(make_background, workspace, tmp_path):
    manager = make_background()
    child_pid_file = tmp_path / "child.pid"
    script = (
        "import pathlib, subprocess, sys, time\n"
        "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
        f"pathlib.Path({str(child_pid_file)!r}).write_text(str(child.pid))\n"
        "print('ready', flush=True)\n"
        "time.sleep(60)\n"
    )
    info = start(manager, workspace, tmp_path, script)
    child_pid = int(_wait_for_file(child_pid_file))
    manager.close()
    manager.close()
    assert manager.running_count() == 0
    assert _wait_pid_dead(info.pid) and _wait_pid_dead(child_pid)
    assert manager.list_tasks()[0].stop_reason == "Mimir 退出"
    with pytest.raises(ValueError, match="管理器已关闭"):
        start(manager, workspace, tmp_path, "print('no')")


def test_unknown_task_reports_id(make_background):
    manager = make_background()
    with pytest.raises(ValueError, match="找不到后台任务 bg-99"):
        manager.read("bg-99")
    with pytest.raises(ValueError, match="找不到后台任务 bg-99"):
        manager.stop("bg-99")
