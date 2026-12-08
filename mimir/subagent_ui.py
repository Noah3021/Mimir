"""子智能体选择列表与独立对话视图。"""
from __future__ import annotations

import json
import time
from typing import TYPE_CHECKING, Any

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from prompt_toolkit.formatted_text import StyleAndTextTuples

from .graph import message_text
from .usage import fmt_tokens

if TYPE_CHECKING:
    from .agent import AgentRuntime

_STATUS = {"running": "运行中", "completed": "已完成", "max_steps": "已达步数上限",
           "interrupted": "已中断", "error": "执行失败"}


class SubagentBrowser:
    """界面状态仅在 TUI 线程中修改，数据库快照由后台线程读取。"""

    def __init__(self, runtime: AgentRuntime):
        self.runtime = runtime
        self.parent_thread_id = runtime.thread_id
        self.agent_id: str | None = None
        self.runs: list[Any] = []
        self.active: dict[str, dict] = {}
        self.messages: list[Any] = []
        self.selected = 0
        self.cursor = 0
        self.loaded = False

    def snapshot(self, agent_id: str | None) -> tuple[list, dict, list]:
        runs = self.runtime.store.list_subagent_runs(self.parent_thread_id)
        active = self.runtime.subagents.active_snapshot(self.parent_thread_id)
        messages = []
        if agent_id is not None:
            saved = self.runtime.store.checkpointer.get_tuple({"configurable": {
                "thread_id": f"sub:{self.parent_thread_id}:{agent_id}", "checkpoint_ns": "",
            }})
            if saved:
                messages = list(saved.checkpoint.get("channel_values", {}).get("messages", []))
        return runs, active, messages

    def update(self, snapshot: tuple[list, dict, list]) -> None:
        selected_id = self.runs[self.selected].agent_id if self.runs else None
        self.runs, self.active, self.messages = snapshot
        self.selected = next((i for i, run in enumerate(self.runs) if run.agent_id == selected_id), 0)
        self.loaded = True

    def enter(self) -> None:
        if self.agent_id is None and self.runs:
            self.agent_id = self.runs[self.selected].agent_id
            self.cursor = 0
            self.messages = []

    def move(self, amount: int) -> None:
        if self.agent_id is None and self.runs:
            self.selected = (self.selected + amount) % len(self.runs)
        else:
            self.cursor = max(0, min(self.cursor + amount, max(0, self.body_text().count("\n"))))

    def title(self) -> StyleAndTextTuples:
        if self.agent_id is None:
            return [("class:choice-selected", "  选择子智能体"),
                    ("class:dim", " · ↑↓ 选择 · Enter 打开对话 · Esc / → 返回主对话")]
        run = next((item for item in self.runs if item.agent_id == self.agent_id), None)
        if run is None:
            return [("class:choice-selected", f"  子智能体 #{self.agent_id}")]
        live = self.active.get(run.agent_id)
        activity = f" · {live['activity']}" if live else ""
        elapsed = run.elapsed_ms / 1000 + (max(0, time.monotonic() - live["started_at"]) if live else 0)
        return [("class:choice-selected", f"  {run.agent_name} #{run.agent_id} · {run.description}"),
                ("class:dim", f"\n  {_STATUS.get(run.status, run.status)}{activity} · 模型 {run.model} · "
                 f"↑ {fmt_tokens(run.input_tokens)} ↓ {fmt_tokens(run.output_tokens)} · {elapsed:.0f}s")]

    def body_text(self) -> str:
        if not self.loaded:
            return "正在读取子智能体…"
        if self.agent_id is None:
            if not self.runs:
                return "当前会话暂无子智能体运行记录。"
            return "\n".join(
                f"  {'❯' if i == self.selected else ' '} [{run.agent_name} #{run.agent_id}] "
                f"{run.description} · {_STATUS.get(run.status, run.status)}"
                for i, run in enumerate(self.runs)
            )
        lines = []
        for message in self.messages:
            if isinstance(message, HumanMessage):
                lines.append("› 任务\n" + message_text(message))
            elif isinstance(message, AIMessage):
                if message_text(message).strip():
                    lines.append("● 回复\n" + message_text(message))
                for call in message.tool_calls:
                    lines.append(f"● {call['name']}\n" + json.dumps(call["args"], ensure_ascii=False, indent=2))
            elif isinstance(message, ToolMessage):
                lines.append(f"└ 工具 {message.name or ''} · {'失败' if message.status == 'error' else '完成'}\n"
                             + message_text(message))
        return "\n\n".join(lines) or "等待子智能体产生消息…"

    def body(self) -> StyleAndTextTuples:
        if self.agent_id is not None:
            return [("", self.body_text())]
        return [("class:choice-selected" if i == self.selected else "class:choice", line + "\n")
                for i, line in enumerate(self.body_text().splitlines())]

    def footer(self) -> StyleAndTextTuples:
        return [("class:dim", "  ↑↓ / PgUp / PgDn 滚动 · Home / End 跳转 · Esc / → 返回主对话"
                 if self.agent_id is not None else "  主任务继续运行，运行状态和对话自动刷新")]
