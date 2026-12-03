"""清单提醒：调用计数、压缩快照、发送前缀与 token 预算。"""
from __future__ import annotations

import dataclasses

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver

from mimir.config import ContextConfig
from mimir.context import estimate_message_tokens, estimate_text_tokens, plan_context
from mimir.summary import summary_block
from mimir.todo import TODO_REMINDER_KEY, todo_reminder_of, with_todo_reminder
from mimir.tool_clearing import PLACEHOLDER_PREFIX
from mimir.tools._common import set_meta
from mimir.tools.collaboration import build_collaboration_tools
from tests.fakes import ScriptedChatModel, run_config, tool_call, tool_calls
from tests.integration.test_graph_compact import CTX, TEXT, Responder, agent_calls, is_summary_request

TODOS = [{"content": "修改代码", "status": "in_progress"}, {"content": "验证", "status": "pending"}]


def test_nudge_counts_order_reset_and_checkpoint(make_graph):
    @tool
    def read(index: int) -> str:
        """返回读取结果。"""
        if index == 4:
            raise ValueError("读取失败")
        return f"读取 {index}"

    set_meta(read, read_only=True)
    replacement = [{"content": "新任务", "status": "pending"}]
    tools = [*build_collaboration_tools(), read]
    model = ScriptedChatModel(script=[
        tool_call("todo_write", {"todos": TODOS}, "init"),
        tool_calls(("read", {"index": 1}, "r1"), ("read", {"index": 2}, "r2")),
        tool_call("read", {"index": 3}, "r3"),
        tool_calls(("todo_write", {"todos": [{"content": "错误", "status": "done"}]}, "invalid"),
                   ("read", {"index": 4}, "r4")),
        tool_calls(("todo_write", {"todos": replacement}, "reset"), ("read", {"index": 5}, "r5")),
        tool_call("read", {"index": 6}, "r6"),
        "完成",
    ])
    saver = InMemorySaver()
    graph = make_graph(model, tools=tools, checkpointer=saver, todo_nudge_calls=2)
    cfg = run_config()
    updates = list(graph.stream({"messages": [HumanMessage("开始")]}, cfg, stream_mode="updates"))
    batches = [update["tools"] for update in updates if "tools" in update]
    assert [batch["todo_calls_since_update"] for batch in batches] == [0, 2, 3, 4, 1, 2]
    assert [batch["todo_nudge_sent"] for batch in batches] == [False, True, True, True, False, True]
    saved = graph.get_state(cfg).values
    reminders = [m for m in saved["messages"] if todo_reminder_of(m)]
    assert [m.tool_call_id for m in reminders] == ["r2", "r6"]
    assert todo_reminder_of(reminders[0])["todos"] == TODOS
    assert todo_reminder_of(reminders[1])["todos"] == replacement
    assert reminders[0].content == "读取 2"
    sent = [m for call in model.calls for m in call if isinstance(m, ToolMessage) and m.tool_call_id == "r2"]
    assert len(sent) > 1 and all(m.content == sent[0].content for m in sent)
    assert "<system-reminder>" in sent[0].content
    assert all(TODO_REMINDER_KEY not in m.additional_kwargs for call in model.calls for m in call)

    resumed_model = ScriptedChatModel(script=[tool_call("read", {"index": 7}, "r7"), "继续"])
    resumed = make_graph(resumed_model, tools=tools, checkpointer=saver, todo_nudge_calls=2)
    out = resumed.invoke({"messages": [HumanMessage("继续")]}, cfg)
    assert out["todo_calls_since_update"] == 3 and out["todo_nudge_sent"] is True
    assert len([m for m in out["messages"] if todo_reminder_of(m)]) == 2


@pytest.mark.parametrize("todos", [[], [{"content": "已完成", "status": "completed"}]])
def test_empty_or_completed_todos_do_not_nudge(make_graph, todos):
    @tool
    def read() -> str:
        """读取。"""
        return "结果"

    model = ScriptedChatModel(script=[tool_call("read"), "完成"])
    graph = make_graph(model, tools=[read], todo_nudge_calls=1)
    out = graph.invoke({"messages": [HumanMessage("开始")], "todos": todos}, run_config())
    assert out["todo_calls_since_update"] == 1 and out["todo_nudge_sent"] is False
    assert all(todo_reminder_of(m) is None for m in out["messages"])


@pytest.mark.parametrize("fail_summary", [False, True])
def test_compaction_snapshot_reserve_and_stable_human_message(make_graph, fail_summary):
    current = [{"content": "任务描述" * 80, "status": "pending"}]
    messages = []
    for i in range(4):
        messages.extend([HumanMessage(TEXT, id=f"h{i}"), AIMessage(TEXT, id=f"a{i}")])
    messages.append(HumanMessage("当前问题", id="latest-human"))
    responder = Responder(fail=RuntimeError("摘要失败") if fail_summary else None)
    model = ScriptedChatModel(responder=responder)
    graph = make_graph(model, context=CTX)
    cfg = run_config()
    events = list(graph.stream({"messages": messages, "todos": current}, cfg, stream_mode=["updates", "custom"]))
    saved = graph.get_state(cfg).values
    assert saved["summary_cut"] == 8
    recorded = next(m for m in saved["messages"] if m.id == "latest-human")
    assert recorded.content == "当前问题" and todo_reminder_of(recorded)["todos"] == current
    assert len(saved["messages"]) == 10
    request = agent_calls(model)[0]
    assert current[0]["content"] in request[-1].content
    assert TODO_REMINDER_KEY not in request[-1].additional_kwargs
    assert current[0]["content"] in responder.summary_calls[0][1].content
    compact = [data for mode, data in events if mode == "custom" and data.get("type") == "compact"][-1]
    assert compact["stage"] == ("failed" if fail_summary else "done")
    expected = estimate_text_tokens(summary_block(saved["summary"]))
    expected += sum(estimate_message_tokens(m) for m in request[1:])
    assert compact["after"] == expected
    graph.invoke({"messages": [HumanMessage("继续")]}, cfg)
    later = next(m for m in agent_calls(model)[-1] if m.id == "latest-human")
    assert later.content == request[-1].content


def test_compaction_snapshot_replaces_tool_message_without_breaking_pair(make_graph):
    normal_calls = 0

    @tool
    def read_big() -> str:
        """读取较长的结果。"""
        return "字" * 2200

    def respond(messages):
        nonlocal normal_calls
        if is_summary_request(messages):
            return "早期摘要"
        normal_calls += 1
        if normal_calls == 3:
            return tool_call("read_big", {}, "read-call")
        return TEXT if normal_calls <= 2 else "完成"

    model = ScriptedChatModel(responder=respond)
    graph = make_graph(model, tools=[read_big], context=dataclasses.replace(CTX, window=6000))
    cfg = run_config()
    graph.invoke({"messages": [HumanMessage(TEXT)], "todos": TODOS}, cfg)
    graph.invoke({"messages": [HumanMessage(TEXT)]}, cfg)
    updates = list(graph.stream({"messages": [HumanMessage("读文件")]}, cfg, stream_mode="updates"))
    saved = graph.get_state(cfg).values
    tools = [m for m in saved["messages"] if isinstance(m, ToolMessage)]
    assert len(tools) == 1 and len(saved["messages"]) == 8
    recorded = tools[0]
    replacement = next(update["compact"]["messages"][0] for update in updates if "compact" in update)
    assert recorded.id == replacement.id and recorded.id is not None
    assert recorded.content == "字" * 2200 and recorded.tool_call_id == "read-call"
    assert recorded.status == "success" and todo_reminder_of(recorded)["kind"] == "snapshot"
    first = next(m for m in agent_calls(model)[-1] if isinstance(m, ToolMessage))
    graph.invoke({"messages": [HumanMessage("继续")]}, cfg)
    later = next(m for m in agent_calls(model)[-1] if isinstance(m, ToolMessage))
    assert later.content == first.content and TODO_REMINDER_KEY not in later.additional_kwargs


def test_clearing_only_keeps_nudge_and_does_not_add_snapshot(make_graph):
    @tool
    def read_big() -> str:
        """读取长结果。"""
        return "字" * 2500

    responder = Responder()
    model = ScriptedChatModel(script=[tool_call("read_big"), "读完"], responder=responder)
    ctx = dataclasses.replace(CTX, clear_keep_turns=1, clear_min_chars=100)
    graph = make_graph(model, tools=[read_big], context=ctx, todo_nudge_calls=1)
    cfg = run_config()
    graph.invoke({"messages": [HumanMessage("读文件")], "todos": TODOS}, cfg)
    graph.invoke({"messages": [HumanMessage("继续")]}, cfg)
    saved = graph.get_state(cfg).values
    assert saved["clear_before"] > 0 and saved.get("summary_cut", 0) == 0
    assert responder.summary_calls == []
    reminders = [todo_reminder_of(m) for m in saved["messages"] if todo_reminder_of(m)]
    assert len(reminders) == 1 and reminders[0]["kind"] == "nudge"
    sent_tool = next(m for m in agent_calls(model)[-1] if isinstance(m, ToolMessage))
    assert sent_tool.content.startswith(PLACEHOLDER_PREFIX) and "<system-reminder>" in sent_tool.content


@pytest.mark.parametrize("raw_content", ["短结果", "字" * 500])
def test_message_cost_renders_after_clearing(make_graph, monkeypatch, raw_content):
    captured = []

    def capture(messages, **kwargs):
        captured.append(kwargs)
        return plan_context(messages, **kwargs)

    monkeypatch.setattr("mimir.graph.plan_context", capture)
    current = [{"content": "任务" * 100, "status": "pending"}]
    raw_tool = with_todo_reminder(ToolMessage(raw_content, tool_call_id="read", name="read_file"), "snapshot", current)
    messages = [HumanMessage("读取"), tool_call("read_file", {"path": "a.txt"}, "read"), raw_tool, HumanMessage("继续")]
    model = ScriptedChatModel(script=["完成"])
    ctx = ContextConfig(clear_keep_turns=1, clear_min_chars=100)
    graph = make_graph(model, context=ctx)
    graph.invoke({"messages": messages, "clear_before": 3}, run_config())
    sent = next(m for m in model.calls[0] if isinstance(m, ToolMessage))
    assert captured[0]["cleared_cost"](raw_tool) == estimate_message_tokens(sent)
    assert "<system-reminder>" in sent.content
    assert sent.content.startswith("短结果" if len(raw_content) < 100 else PLACEHOLDER_PREFIX)
