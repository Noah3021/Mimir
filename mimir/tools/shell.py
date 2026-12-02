"""Shell 命令工具：在工作目录中执行命令。"""
from __future__ import annotations

import locale
import logging
import os
import platform
import re
import shutil
import subprocess
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Annotated, Literal

from langchain_core.tools import BaseTool, tool
from pydantic import Field

from ..config import ToolsConfig
from ._common import fail, set_meta, truncate_output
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
                cmd = (
                    "$global:LASTEXITCODE = 0\n"
                    "$__mimir_ok = $false\n"
                    "try {\n"
                    f"{command}\n"
                    "$__mimir_ok = $?\n"
                    "} finally {\n"
                    f"{_PWSH_CWD_FINALLY}\n"
                    "}\n"
                    "if (-not $__mimir_ok) { "
                    "if ($LASTEXITCODE -and $LASTEXITCODE -ne 0) { exit $LASTEXITCODE } else { exit 1 } "
                    "}"
                )
            else:
                cmd = command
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


def _decode(data: bytes) -> str:
    if not data:
        return ""
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        # Windows 的 cmd 默认输出 GBK 等本地编码
        return data.decode(locale.getpreferredencoding(False) or "utf-8", errors="replace")


# 匹配黑名单前去掉的字符：空白（含制表符、换行），以及 shell 里不改变命令含义、却能把关键字拆开的
# 引号和转义符（sh 的 ' " ` \，cmd 的 ^）。例如 `rm  -rf /`、`r'm' -rf /`、`\rm -rf /` 都归一成 `rm-rf/`。
_IGNORED_CHARS = re.compile(r"[\s'\"`\\^]+")


def _normalize(text: str) -> str:
    return _IGNORED_CHARS.sub("", text).lower()


def find_blocked_pattern(command: str, patterns: list[str]) -> str | None:
    """返回命令命中的第一个黑名单片段，没有命中返回 None。

    双方都去掉空白、引号和转义符后再按子串比较，所以多加空格、拆引号、加反斜杠绕不过去。
    这只是兜底的安全网，不是安全边界：换参数顺序（`rm -fr /`）、用变量拼接（`$IFS`）、
    或者换个命令达到同样效果，仍然拦不住。真正的保护是 run_shell 默认需要人工确认。
    """
    normalized = _normalize(command)
    for pat in patterns:
        key = _normalize(pat)
        if key and key in normalized:
            return pat
    return None


def build_shell_tools(cfg: ToolsConfig, ctx: ToolContext | None = None) -> list[BaseTool]:
    if not cfg.shell_enabled:
        return []

    root = cfg.workspace
    executable = None if cfg.shell_executable in (None, "", "auto") else cfg.shell_executable
    limit = cfg.max_output_chars
    if executable:
        shell_desc = executable
    else:
        shell_desc = "cmd.exe" if os.name == "nt" else os.environ.get("SHELL", "/bin/sh")

    @tool
    def run_shell(
        command: Annotated[str, Field(description="要执行的命令")],
        timeout: Annotated[int, Field(description="超时时间（秒）")] = cfg.shell_timeout,
    ) -> str:
        """在工作目录中执行 shell 命令，返回退出码、标准输出和标准错误。不要执行交互式或长时间常驻的命令。"""
        pat = find_blocked_pattern(command, cfg.blocked_patterns)
        if pat is not None:
            return fail(f"命令包含被禁止的片段 “{pat}”，已拒绝执行。请换一种不包含该片段的写法，或请用户手动执行。")
        timeout = max(1, min(int(timeout), 600))
        try:
            if executable:
                proc = subprocess.run([executable, "-c", command], cwd=root, capture_output=True,
                                      timeout=timeout, stdin=subprocess.DEVNULL)
            else:
                proc = subprocess.run(command, shell=True, cwd=root, capture_output=True,
                                      timeout=timeout, stdin=subprocess.DEVNULL)
        except subprocess.TimeoutExpired:
            return fail(f"命令执行超时（{timeout} 秒），已终止。"
                        "如果命令本身就需要更久，请调大 timeout 参数（最大 600）。")
        out, err = _decode(proc.stdout).strip(), _decode(proc.stderr).strip()
        parts = [f"退出码：{proc.returncode}"]
        if out:
            parts.append(f"[stdout]\n{out}")
        if err:
            parts.append(f"[stderr]\n{err}")
        if not out and not err:
            parts.append("（无输出）")
        text = "\n".join(parts)
        # 阶段 3 改成 keep="head_tail" + spill_to（测试失败的汇总通常在末尾）；本阶段只统一截断实现
        return truncate_output(text, limit, keep="head")

    run_shell.description += f"\n当前系统：{platform.system()}，使用的 shell：{shell_desc}，请使用该 shell 的语法。"
    set_meta(run_shell, read_only=False, approval_default=True)
    return [run_shell]
