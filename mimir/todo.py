"""任务清单提醒：记录随消息保存，发送时渲染为固定文本。"""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal, TypeVar

from langchain_core.messages import BaseMessage, HumanMessage

_M = TypeVar("_M", bound=BaseMessage)

TODO_REMINDER_KEY = "mimir_todo_reminder"


def with_todo_reminder(message: _M, kind: Literal["snapshot", "nudge"], todos: Sequence[dict]) -> _M:
    """在消息副本上记录当时的清单，保留消息 ID 与其他元数据。"""
    reminder = {"kind": kind, "todos": [dict(item) for item in todos]}
    return message.model_copy(update={"additional_kwargs": {**message.additional_kwargs, TODO_REMINDER_KEY: reminder}})


def todo_reminder_of(message: BaseMessage) -> dict | None:
    reminder = message.additional_kwargs.get(TODO_REMINDER_KEY)
    return reminder if isinstance(reminder, dict) else None


def render_todos(todos: Sequence[dict]) -> str:
    """完整保留任务描述与状态，空清单明确表示已清空。"""
    return "\n".join(f"- [{item['status']}] {item['content']}" for item in todos) or "（清单为空）"


def render_reminder(reminder: dict) -> str:
    if reminder["kind"] == "snapshot":
        text = "当前任务清单如下，请按实际进展继续推进：\n" + render_todos(reminder["todos"])
    else:
        text = "任务清单已有一段时间未更新。若当前任务仍需清单跟踪，请根据实际进展更新；若不适用，可忽略本次提醒。"
    return f"<system-reminder>\n{text}\n</system-reminder>"


def inject_todo_reminders(history: Sequence[BaseMessage]) -> list[BaseMessage]:
    """返回发送用副本：用户消息前置提醒，工具结果后置提醒，并移除内部记录字段。"""
    out = []
    for message in history:
        reminder = todo_reminder_of(message)
        if reminder is not None:
            text = render_reminder(reminder)
            before = isinstance(message, HumanMessage)
            if isinstance(message.content, str):
                content: Any = f"{text}\n\n{message.content}" if before else f"{message.content}\n\n{text}"
            else:
                block = {"type": "text", "text": text}
                content = [block, *message.content] if before else [*message.content, block]
            kwargs = {key: value for key, value in message.additional_kwargs.items() if key != TODO_REMINDER_KEY}
            message = message.model_copy(update={"content": content, "additional_kwargs": kwargs})
        out.append(message)
    return out
