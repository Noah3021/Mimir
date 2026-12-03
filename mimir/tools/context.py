"""工具运行时上下文：每个 AgentRuntime 一份，在所有工具之间共享的运行时状态。"""
from __future__ import annotations

import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from .file_tracker import FileTracker

if TYPE_CHECKING:
    from .shell import BackgroundTasks, ShellSession, ShellSpec


@dataclass
class ToolContext:
    """每个 AgentRuntime 一份，在所有工具之间共享的运行时状态。"""
    files: FileTracker = field(default_factory=FileTracker)
    # ripgrep 的路径（None 表示用内置实现）。build_tools 时确定一次，之后不变；不随会话切换清空
    rg_path: Path | None = None
    # 当前会话 ID，供工具输出落盘按会话分目录；AgentRuntime 在初始化 / 切换会话时同步更新
    session_id: str = ""
    # 本轮中断信号：TurnRunner.run 开始时 clear，cancel() 时 set，前台子进程轮询以立刻中止
    cancel_event: threading.Event = field(default_factory=threading.Event)
    # Shell 会话状态（工作目录保持）与检测到的 ShellSpec
    shell: ShellSession | None = None
    shell_spec: ShellSpec | None = None
    # 后台任务属于整个运行时，切换会话时保留
    background: BackgroundTasks | None = None

    def reset_session(self) -> None:
        """/new、/resume 时调用：清空和具体会话绑定的状态。恢复会话后磁盘内容可能早已变化。"""
        self.files.clear()
        if self.shell is not None:
            self.shell.reset()
