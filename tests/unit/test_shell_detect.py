"""Shell 检测与命令包装（detect_shell / ShellSpec）纯单元测试。

所有测试通过依赖注入模拟平台、环境变量、PATH 和文件系统，在 Linux 和 Windows CI 上都能完整覆盖两条路径。
"""
from __future__ import annotations

from pathlib import Path

from mimir.tools.shell import ShellSpec, detect_shell


def _make_exists(*paths: str):
    known = {p.replace("/", "\\").lower() for p in paths}
    return lambda p: str(p).replace("/", "\\").lower() in known


def _make_which(mapping: dict[str, str]):
    low = {k.lower(): v for k, v in mapping.items()}
    return lambda name: low.get(name.lower())


# ---------- Windows auto 检测 ----------

def test_windows_auto_prefers_git_exec_path():
    git_bash = r"D:\Apps\Git\bin\bash.exe"
    spec, reason = detect_shell(
        "auto",
        platform_name="win32",
        environ={},
        which=_make_which({"pwsh": r"C:\pwsh\pwsh.exe"}),
        exists=_make_exists(git_bash, r"C:\Program Files\Git\bin\bash.exe"),
        run_git_exec_path=lambda: r"D:\Apps\Git\mingw64\libexec\git-core",
    )
    assert spec.kind == "bash"
    assert spec.executable == git_bash
    assert spec.display_name == "Git Bash"
    assert spec.is_git_bash is True
    assert spec.fallback_from_git_bash is False
    assert reason is None


def test_windows_auto_checks_standard_git_locations():
    local_bash = r"C:\Users\alice\AppData\Local\Programs\Git\bin\bash.exe"
    spec, reason = detect_shell(
        None,
        platform_name="win32",
        environ={"LOCALAPPDATA": r"C:\Users\alice\AppData\Local"},
        which=_make_which({}),
        exists=_make_exists(local_bash),
        run_git_exec_path=lambda: None,
    )
    assert spec.kind == "bash"
    assert spec.executable == local_bash
    assert spec.is_git_bash is True
    assert reason is None


def test_windows_auto_checks_program_files_x86():
    x86_bash = r"C:\Program Files (x86)\Git\bin\bash.exe"
    spec, reason = detect_shell(
        "auto",
        platform_name="win32",
        environ={"ProgramFiles(x86)": r"C:\Program Files (x86)"},
        which=_make_which({}),
        exists=_make_exists(x86_bash),
        run_git_exec_path=lambda: None,
    )
    assert spec.executable == x86_bash
    assert spec.is_git_bash is True
    assert reason is None


def test_windows_auto_excludes_wsl_system32_bash():
    """即使 git --exec-path 指向了奇怪位置或 System32/bash.exe 存在，也不得选中 WSL bash。"""
    spec, reason = detect_shell(
        "auto",
        platform_name="win32",
        environ={},
        which=_make_which({"bash": r"C:\Windows\System32\bash.exe", "powershell": r"C:\Windows\powershell.exe"}),
        exists=_make_exists(r"C:\Windows\System32\bash.exe", r"C:\Windows\Sysnative\bash.exe"),
        run_git_exec_path=lambda: r"C:\Windows\System32\bin",
    )
    assert spec.kind == "pwsh"
    assert spec.is_git_bash is False
    assert spec.fallback_from_git_bash is True
    assert reason is not None and "PowerShell" in reason


def test_windows_auto_fallback_order_pwsh_powershell_cmd():
    spec_pwsh, _ = detect_shell(
        "auto",
        platform_name="win32",
        environ={},
        which=_make_which({"pwsh": r"C:\pwsh.exe", "powershell": r"C:\powershell.exe"}),
        exists=_make_exists(),
        run_git_exec_path=lambda: None,
    )
    assert spec_pwsh.kind == "pwsh" and spec_pwsh.executable == r"C:\pwsh.exe"
    assert spec_pwsh.fallback_from_git_bash is True

    spec_ps, _ = detect_shell(
        "auto",
        platform_name="win32",
        environ={},
        which=_make_which({"powershell": r"C:\powershell.exe"}),
        exists=_make_exists(),
        run_git_exec_path=lambda: None,
    )
    assert spec_ps.kind == "pwsh" and spec_ps.executable == r"C:\powershell.exe"
    assert spec_ps.fallback_from_git_bash is True

    spec_cmd, reason_cmd = detect_shell(
        "auto",
        platform_name="win32",
        environ={"COMSPEC": r"C:\Windows\System32\cmd.exe"},
        which=_make_which({}),
        exists=_make_exists(),
        run_git_exec_path=lambda: None,
    )
    assert spec_cmd.kind == "cmd" and spec_cmd.executable == r"C:\Windows\System32\cmd.exe"
    assert spec_cmd.fallback_from_git_bash is True
    assert reason_cmd is not None and "cmd.exe" in reason_cmd


# ---------- Unix auto 检测 ----------

def test_unix_auto_uses_env_shell_or_bin_sh():
    spec_zsh, reason = detect_shell(
        "auto",
        platform_name="linux",
        environ={"SHELL": "/bin/zsh"},
        exists=lambda p: p == Path("/bin/zsh"),
    )
    assert spec_zsh.kind == "bash" and spec_zsh.executable == "/bin/zsh" and spec_zsh.display_name == "zsh"
    assert reason is None

    spec_sh, reason = detect_shell(
        "auto",
        platform_name="linux",
        environ={"SHELL": "/nonexistent/fish"},
        exists=lambda p: False,
    )
    assert spec_sh.kind == "sh" and spec_sh.executable == "/bin/sh"
    assert reason is None


# ---------- 显式配置 ----------

def test_explicit_shell_valid_by_name_and_path():
    spec_cmd, reason = detect_shell(
        "cmd.exe",
        platform_name="win32",
        which=_make_which({"cmd.exe": r"C:\Windows\System32\cmd.exe"}),
        exists=_make_exists(),
    )
    assert spec_cmd.kind == "cmd" and spec_cmd.executable == r"C:\Windows\System32\cmd.exe"
    assert spec_cmd.fallback_from_git_bash is False
    assert reason is None

    spec_bash, reason = detect_shell(
        "/usr/bin/bash",
        platform_name="linux",
        exists=lambda p: p == Path("/usr/bin/bash"),
    )
    assert spec_bash.kind == "bash" and spec_bash.executable == "/usr/bin/bash"
    assert reason is None


def test_explicit_shell_missing_warns_and_falls_back(caplog):
    with caplog.at_level("WARNING", logger="mimir.tools.shell"):
        spec, reason = detect_shell(
            "/no/such/shell",
            platform_name="linux",
            environ={"SHELL": "/bin/bash"},
            which=_make_which({}),
            exists=lambda p: p == Path("/bin/bash"),
        )
    assert spec.executable == "/bin/bash"
    assert reason is not None and "/no/such/shell" in reason
    assert "/no/such/shell" in caplog.text


# ---------- build_argv 与 syntax_hint ----------

def test_build_argv_all_four_kinds():
    bash = ShellSpec(kind="bash", executable="/bin/bash", display_name="Git Bash", is_git_bash=True)
    argv_raw = bash.build_argv("echo a\r\necho b", track_cwd=False)
    assert argv_raw == ["/bin/bash", "-c", "echo a\necho b"]
    argv_track = bash.build_argv("cd sub && exit 2", track_cwd=True)
    assert argv_track[:2] == ["/bin/bash", "-c"]
    assert "trap " in argv_track[2] and "MIMIR_CWD_FILE" in argv_track[2] and argv_track[2].endswith("cd sub && exit 2")
    assert "/d/..." in bash.syntax_hint()

    sh = ShellSpec(kind="sh", executable="/bin/sh", display_name="sh")
    assert sh.build_argv("echo 1", track_cwd=False) == ["/bin/sh", "-c", "echo 1"]
    assert "trap " in sh.build_argv("echo 1", track_cwd=True)[2]

    pwsh = ShellSpec(kind="pwsh", executable="pwsh", display_name="PowerShell")
    pwsh_raw = pwsh.build_argv("Get-Location", track_cwd=False)
    assert pwsh_raw[:4] == ["pwsh", "-NoProfile", "-NonInteractive", "-Command"]
    assert "Get-Location\n$__mimir_ok = $?" in pwsh_raw[4]
    assert "exit $LASTEXITCODE" in pwsh_raw[4]
    assert "WriteAllText" not in pwsh_raw[4] and "MIMIR_CWD_FILE" not in pwsh_raw[4]
    pwsh_track = pwsh.build_argv("cd sub", track_cwd=True)
    assert pwsh_track[:4] == ["pwsh", "-NoProfile", "-NonInteractive", "-Command"]
    assert "WriteAllText" in pwsh_track[4] and "UTF8Encoding" in pwsh_track[4] and "LASTEXITCODE" in pwsh_track[4]

    cmd = ShellSpec(kind="cmd", executable="cmd.exe", display_name="cmd.exe")
    assert cmd.build_argv("dir", track_cwd=False) == ["cmd.exe", "/d", "/s", "/c", "dir"]
    assert cmd.build_argv("dir", track_cwd=True) == ["cmd.exe", "/d", "/s", "/c", "dir"]
    assert "不保留 cd" in cmd.syntax_hint()
