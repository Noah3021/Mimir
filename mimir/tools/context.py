"""工具运行时上下文：每个 AgentRuntime 一份，在所有工具之间共享的运行时状态。"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from .file_tracker import FileTracker


@dataclass
class ToolContext:
    """每个 AgentRuntime 一份，在所有工具之间共享的运行时状态。

    后续阶段在这里加：shell（阶段 3）、background（阶段 4）、cancel_event（阶段 3）……
    """
    files: FileTracker = field(default_factory=FileTracker)
    # ripgrep 的路径（None 表示用内置实现）。build_tools 时确定一次，之后不变；不随会话切换清空
    rg_path: Path | None = None

    def reset_session(self) -> None:
        """/new、/resume 时调用：清空和具体会话绑定的状态。恢复会话后磁盘内容可能早已变化。"""
        self.files.clear()
