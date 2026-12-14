"""工具运行时上下文：每个 AgentRuntime 一份，在所有工具之间共享的运行时状态。"""
from __future__ import annotations

import threading
from dataclasses import dataclass, field, replace
from pathlib import Path
from time import monotonic
from typing import TYPE_CHECKING

from ..sandbox import SandboxMode, SandboxPolicy
from .file_tracker import FileTracker

if TYPE_CHECKING:
    from ..permissions import PermissionEngine
    from ..sandbox import SandboxBackend
    from ..snapshots import TurnSnapshotRecorder
    from ..turn import TurnBridge
    from .shell import BackgroundTasks, ShellSession, ShellSpec


@dataclass(frozen=True)
class WebCacheEntry:
    """网页的完整处理结果，所有调用在返回时各自截断。"""

    source: str
    body: str
    expires_at: float


class WebCache:
    """运行时共享的网页缓存；锁只保护缓存读写，不串行化网络请求。"""

    def __init__(self) -> None:
        self._entries: dict[str, WebCacheEntry] = {}
        self._lock = threading.Lock()

    def get(self, url: str) -> WebCacheEntry | None:
        with self._lock:
            entry = self._entries.get(url)
            if entry is not None and entry.expires_at <= monotonic():
                del self._entries[url]
                return None
            return entry

    def put(self, url: str, source: str, body: str) -> WebCacheEntry:
        with self._lock:
            now = monotonic()
            for expired in [key for key, entry in self._entries.items() if entry.expires_at <= now]:
                del self._entries[expired]
            entry = WebCacheEntry(source, body, now + 15 * 60)
            self._entries[url] = entry
            return entry


@dataclass
class ToolContext:
    """每个 AgentRuntime 一份，在所有工具之间共享的运行时状态。"""
    files: FileTracker = field(default_factory=FileTracker)
    # ripgrep 的路径（None 表示用内置实现）。build_tools 时确定一次，之后不变；不随会话切换清空
    rg_path: Path | None = None
    # 当前会话 ID，供工具输出落盘按会话分目录；AgentRuntime 在初始化 / 切换会话时同步更新
    session_id: str = ""
    is_subagent: bool = False
    # TurnRunner 每轮挂载、结束时卸载；子执行器通过它复用审批与界面事件通道
    turn_bridge: TurnBridge | None = None
    # 本轮中断信号：TurnRunner.run 开始时 clear，cancel() 时 set，前台子进程轮询以立刻中止
    cancel_event: threading.Event = field(default_factory=threading.Event)
    # Shell 会话状态（工作目录保持）与检测到的 ShellSpec
    shell: ShellSession | None = None
    shell_spec: ShellSpec | None = None
    sandbox_backend: SandboxBackend | None = None
    sandbox_mode: SandboxMode | None = None
    # 后台任务属于整个运行时，切换会话时保留
    background: BackgroundTasks | None = None
    # 网页缓存属于整个运行时，/new 和 /resume 不清空
    web_cache: WebCache = field(default_factory=WebCache)
    # 当前轮次的文件快照记录器：TurnRunner 每轮挂载、结束后卸载，主智能体与本轮子智能体共享
    snapshot_recorder: TurnSnapshotRecorder | None = None
    # 权限规则引擎：由 AgentRuntime 挂载，供 run_shell 等工具作为纵深防御兜底检查
    permission_engine: PermissionEngine | None = None

    @property
    def sandbox_policy(self) -> SandboxPolicy:
        """会话只覆盖模式，网络和目录范围始终取自当前配置快照。"""
        policy = self.permission_engine.sandbox_policy if self.permission_engine is not None else SandboxPolicy()
        return replace(policy, mode=self.sandbox_mode) if self.sandbox_mode is not None else policy

    def reset_session(self) -> None:
        """/new、/resume 时调用：清空和具体会话绑定的状态。恢复会话后磁盘内容可能早已变化。"""
        self.files.clear()
        self.snapshot_recorder = None
        self.sandbox_mode = None
        if self.shell is not None:
            self.shell.reset()
