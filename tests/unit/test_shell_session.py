"""环境变量过滤（build_child_env）与 ShellSession 工作目录状态机单元测试。"""
from __future__ import annotations

import os

import pytest

from mimir.tools.shell import ShellSession, build_child_env


# ---------- build_child_env ----------

def test_build_child_env_strips_sensitive_vars():
    base = {
        "PATH": "/usr/bin",
        "HOME": "/home/alice",
        "OPENAI_API_KEY": "sk-1",
        "openai_api_key": "sk-2",
        "GITHUB_TOKEN": "ghp_xxx",
        "AWS_SECRET_ACCESS_KEY": "sec",
        "MY_SECRET": "sec2",
        "DB_PASSWORD": "pw",
        "password_hash": "pw2",
        "MIMIR_HOME": "/tmp/mimir",
        "MIMIR_OPENAI_API_KEY": "sk-3",
        "NORMAL_VAR": "ok",
    }
    env = build_child_env(base, is_windows=False)
    assert env["PATH"] == "/usr/bin"
    assert env["HOME"] == "/home/alice"
    assert env["NORMAL_VAR"] == "ok"
    for blocked in (
        "OPENAI_API_KEY", "openai_api_key", "GITHUB_TOKEN",
        "AWS_SECRET_ACCESS_KEY", "MY_SECRET", "DB_PASSWORD",
        "password_hash", "MIMIR_HOME", "MIMIR_OPENAI_API_KEY",
    ):
        assert blocked not in env
    assert env["PAGER"] == "cat"
    assert env["GIT_PAGER"] == "cat"
    assert env["GIT_TERMINAL_PROMPT"] == "0"
    assert "PYTHONIOENCODING" not in env


def test_build_child_env_passthrough_and_windows_settings(tmp_path):
    base = {
        "GITHUB_TOKEN": "ghp_allowed",
        "OTHER_TOKEN": "ghp_blocked",
        "MIMIR_TEST": "blocked",
    }
    cwd_file = tmp_path / "cwd.txt"
    env_win = build_child_env(base, passthrough=["github_token"], cwd_file=cwd_file, is_windows=True)
    assert env_win["GITHUB_TOKEN"] == "ghp_allowed"
    assert "OTHER_TOKEN" not in env_win
    assert "MIMIR_TEST" not in env_win
    assert env_win["PYTHONIOENCODING"] == "utf-8"
    assert env_win["MIMIR_CWD_FILE"] == cwd_file.as_posix()
    assert "\\" not in env_win["MIMIR_CWD_FILE"]

    # Unix 上 passthrough 区分大小写
    env_unix = build_child_env(base, passthrough=["github_token"], cwd_file=cwd_file, is_windows=False)
    assert "GITHUB_TOKEN" not in env_unix
    env_unix_exact = build_child_env(base, passthrough=["GITHUB_TOKEN"], is_windows=False)
    assert env_unix_exact["GITHUB_TOKEN"] == "ghp_allowed"


# ---------- ShellSession ----------

def test_shell_session_basic_transitions_and_unicode_spaces(workspace, tmp_path):
    sub = workspace / "前端 目录" / "sub dir"
    sub.mkdir(parents=True)
    sess = ShellSession(workspace)
    assert sess.is_at_root is True
    assert sess.relative_cwd == "."
    assert sess.cwd == workspace.resolve()

    cwd_file = tmp_path / "cwd.txt"
    # 带 UTF-8 BOM 也能正确读取
    cwd_file.write_bytes(b"\xef\xbb\xbf" + str(sub).encode("utf-8") + b"\r\n")
    notice = sess.update_from_file(cwd_file)
    assert notice is None
    assert sess.is_at_root is False
    assert sess.cwd == sub.resolve()
    assert sess.relative_cwd == "前端 目录/sub dir"

    # 空文件或不存在的文件保持原目录不变
    cwd_file.write_text("   \n", encoding="utf-8")
    assert sess.update_from_file(cwd_file) is None
    assert sess.cwd == sub.resolve()
    assert sess.update_from_file(tmp_path / "missing.txt") is None
    assert sess.cwd == sub.resolve()

    sess.reset()
    assert sess.is_at_root is True
    assert sess.relative_cwd == "."


def test_shell_session_resets_when_leaving_workspace(workspace, tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    sub = workspace / "sub"
    sub.mkdir()

    sess = ShellSession(workspace)
    cwd_file = tmp_path / "cwd.txt"
    cwd_file.write_text(str(sub), encoding="utf-8")
    assert sess.update_from_file(cwd_file) is None
    assert sess.cwd == sub.resolve()

    cwd_file.write_text(str(outside), encoding="utf-8")
    notice = sess.update_from_file(cwd_file)
    assert notice is not None and "不在工作区内" in notice
    assert sess.is_at_root is True


def test_shell_session_resets_on_symlink_escape(workspace, tmp_path):
    outside = tmp_path / "outside_target"
    outside.mkdir()
    link = workspace / "escape_link"
    try:
        os.symlink(outside, link, target_is_directory=True)
    except OSError:
        pytest.skip("当前环境不能创建目录符号链接")

    sess = ShellSession(workspace)
    cwd_file = tmp_path / "cwd.txt"
    cwd_file.write_text(str(link), encoding="utf-8")
    notice = sess.update_from_file(cwd_file)
    assert notice is not None and "不在工作区内" in notice
    assert sess.is_at_root is True


def test_shell_session_resets_when_directory_deleted(workspace, tmp_path):
    sub = workspace / "temp_dir"
    sub.mkdir()
    sess = ShellSession(workspace)
    cwd_file = tmp_path / "cwd.txt"
    cwd_file.write_text(str(sub), encoding="utf-8")
    assert sess.update_from_file(cwd_file) is None
    assert sess.cwd == sub.resolve()

    sub.rmdir()
    cwd, notice = sess.current_cwd()
    assert cwd == workspace.resolve()
    assert notice is not None and "已重置" in notice
    assert sess.is_at_root is True

    # update_from_file 指向不存在目录也会重置并提示
    cwd_file.write_text(str(sub), encoding="utf-8")
    notice2 = sess.update_from_file(cwd_file)
    assert notice2 is not None and "不存在" in notice2
    assert sess.is_at_root is True
