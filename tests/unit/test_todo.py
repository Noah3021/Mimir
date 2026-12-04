"""清单提醒：快照冻结、消息副本、发送渲染与输出清理。"""
from __future__ import annotations

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from mimir.todo import (
    TODO_REMINDER_KEY,
    inject_todo_reminders,
    render_reminder,
    render_todos,
    todo_reminder_of,
    with_todo_reminder,
)


@pytest.mark.parametrize("human", [True, False])
@pytest.mark.parametrize("blocks", [True, False])
@pytest.mark.parametrize("kind", ["snapshot", "nudge"])
def test_render_reminder_keeps_original_message(human, blocks, kind):
    content = [{"type": "text", "text": "正文"}] if blocks else "正文"
    kwargs = {"id": "message-id", "additional_kwargs": {"other": "保留"}}
    message = HumanMessage(content, **kwargs) if human else ToolMessage(
        content, tool_call_id="call-id", name="read_file", status="error", **kwargs,
    )
    todos = [{"content": "修改代码", "status": "in_progress"}]
    recorded = with_todo_reminder(message, kind, todos)
    todos[0]["content"] = "后续任务"
    assert recorded.id == message.id and TODO_REMINDER_KEY not in message.additional_kwargs
    assert todo_reminder_of(recorded)["todos"][0]["content"] == "修改代码"
    rendered = inject_todo_reminders([recorded])[0]
    assert rendered.additional_kwargs == {"other": "保留"}
    assert recorded.content == content and TODO_REMINDER_KEY in recorded.additional_kwargs
    if blocks:
        block = rendered.content[0 if human else -1]
        assert block["text"].startswith("<system-reminder>")
        assert rendered.content[1 if human else 0] == content[0]
    else:
        assert rendered.content.startswith("<system-reminder>" if human else "正文")
        assert rendered.content.endswith("正文" if human else "</system-reminder>")
    if not human:
        assert (rendered.tool_call_id, rendered.name, rendered.status) == ("call-id", "read_file", "error")
    assert inject_todo_reminders([recorded])[0].content == rendered.content


def test_reminder_payload_and_unmarked_history():
    plain = [HumanMessage("用户"), AIMessage("回答")]
    assert inject_todo_reminders(plain) == plain
    assert todo_reminder_of(plain[0]) is None
    todos = [{"content": "验证", "status": "pending"}]
    assert "[pending] 验证" in render_todos(todos)
    assert "清单为空" in render_todos([])
    snapshot = render_reminder({"kind": "snapshot", "todos": todos})
    nudge = render_reminder({"kind": "nudge", "todos": todos})
    assert "[pending] 验证" in snapshot
    assert "根据实际进展更新" in nudge and "[pending] 验证" not in nudge
