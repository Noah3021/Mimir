"""Shell 命令工具：在工作目录中执行命令。"""
from __future__ import annotations

import locale
import os
import platform
import re
import subprocess
from typing import Annotated

from langchain_core.tools import BaseTool, tool
from pydantic import Field

from ..config import ToolsConfig
from ._common import fail, set_meta, truncate_output
from .context import ToolContext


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
