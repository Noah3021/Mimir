"""agent ⇄ tools 主循环：工具调用、错误处理、输出截断、最大步数。"""
from __future__ import annotations

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import GraphRecursionError

from mimir.tools._common import ToolResult
from tests.conftest import SYSTEM_PROMPT
from tests.fakes import ScriptedChatModel, run_config, tool_call, tool_calls


@tool
def echo(text: str) -> str:
    """回显文本。"""
    return f"echo:{text}"


@tool
def boom() -> str:
    """总是失败。"""
    raise ValueError("坏了")


@tool
def big() -> str:
    """返回很长的输出。"""
    return "x" * 100


@tool
def as_dict() -> dict:
    """返回字典。"""
    return {"k": "中文"}


def ask(graph, text="你好", thread="t1", **cfg):
    return graph.invoke({"messages": [HumanMessage(text)]}, run_config(thread, **cfg))


def test_plain_reply(make_graph):
    model = ScriptedChatModel(script=["你好呀"])
    out = ask(make_graph(model))
    assert [type(m) for m in out["messages"]] == [HumanMessage, AIMessage]
    assert out["messages"][-1].content == "你好呀"
    sent = model.calls[0]
    assert sent[0].content == SYSTEM_PROMPT
    assert sent[1].content == "你好"
    assert out["messages"][-1].response_metadata["agent_profile"] == "test"


def test_tool_roundtrip(make_graph):
    model = ScriptedChatModel(script=[tool_call("echo", {"text": "hi"}, "c1"), "完成"])
    out = ask(make_graph(model, tools=[echo]))
    tm = out["messages"][2]
    assert isinstance(tm, ToolMessage)
    assert (tm.content, tm.tool_call_id, tm.name, tm.status) == ("echo:hi", "c1", "echo", "success")
    assert out["messages"][-1].content == "完成"
    # 第二次调用时模型看到了工具结果
    assert isinstance(model.calls[1][-1], ToolMessage)


def test_multiple_tool_calls_keep_order(make_graph):
    model = ScriptedChatModel(script=[tool_calls(("echo", {"text": "1"}, "a"), ("echo", {"text": "2"}, "b")), "好"])
    out = ask(make_graph(model, tools=[echo]))
    results = [m for m in out["messages"] if isinstance(m, ToolMessage)]
    assert [(m.tool_call_id, m.content) for m in results] == [("a", "echo:1"), ("b", "echo:2")]


def test_tool_exception_reported_not_raised(make_graph):
    model = ScriptedChatModel(script=[tool_call("boom", {}, "c1"), "知道了"])
    out = ask(make_graph(model, tools=[boom]))
    tm = out["messages"][2]
    assert tm.status == "error"
    assert "工具执行出错：ValueError: 坏了" in tm.content
    assert out["messages"][-1].content == "知道了"


def test_unknown_tool(make_graph):
    model = ScriptedChatModel(script=[tool_call("nope", {}, "c1"), "好"])
    out = ask(make_graph(model, tools=[echo]))
    assert out["messages"][2].status == "error"
    assert "不存在工具 nope" in out["messages"][2].content


def test_tool_output_truncated(make_graph):
    """与 _common.truncate_output 统一后的截断：真正守住上限，不会二次截断（第 3.2 节）。"""
    model = ScriptedChatModel(script=[tool_call("big", {}, "c1"), "好"])
    out = ask(make_graph(model, tools=[big], max_tool_output_chars=50))
    content = out["messages"][2].content
    assert len(content) <= 50
    assert "已截断，共 100 字符" in content


def test_non_string_output_serialized(make_graph):
    model = ScriptedChatModel(script=[tool_call("as_dict", {}, "c1"), "好"])
    out = ask(make_graph(model, tools=[as_dict]))
    assert out["messages"][2].content == '{"k": "中文"}'


def test_recursion_limit(make_graph):
    model = ScriptedChatModel(responder=lambda msgs: tool_call("echo", {"text": "again"}, f"c{len(msgs)}"))
    with pytest.raises(GraphRecursionError):
        ask(make_graph(model, tools=[echo]), recursion_limit=6)


def test_history_persists_across_turns(make_graph):
    model = ScriptedChatModel(script=["一", "二"])
    graph = make_graph(model)
    ask(graph, "第一轮")
    out = ask(graph, "第二轮")
    assert [m.content for m in out["messages"]] == ["第一轮", "一", "第二轮", "二"]
    assert [m.content for m in model.calls[1][1:]] == ["第一轮", "一", "第二轮"]
    # 其他会话互不影响
    model.script.append("三")
    other = ask(graph, "别的会话", thread="t2")
    assert [m.content for m in other["messages"]] == ["别的会话", "三"]


def test_tool_result_is_error_sets_status_error(make_graph):
    """工具返回 ToolResult(is_error=True)（可预期的失败）时 ToolMessage.status 为 error，文字原样传回。"""
    from mimir.tools._common import ToolResult, fail

    @tool
    def expected_fail() -> str:
        """可预期的失败。"""
        return fail("文件不存在：x.txt")

    @tool
    def ok_result() -> str:
        """成功的 ToolResult。"""
        return ToolResult("好的")

    model = ScriptedChatModel(script=[tool_calls(("expected_fail", {}, "c1"), ("ok_result", {}, "c2")), "完成"])
    out = ask(make_graph(model, tools=[expected_fail, ok_result]))
    r = {m.tool_call_id: m for m in out["messages"] if isinstance(m, ToolMessage)}
    assert r["c1"].status == "error" and r["c1"].content == "错误：文件不存在：x.txt"
    assert r["c2"].status == "success" and r["c2"].content == "好的"


@pytest.mark.parametrize("first_error, last_error, expected_summary, expected_cut", [
    (False, False, "第二次更新", 1),
    (False, True, "第一次更新", 1),
    (True, False, "第二次更新", 0),
    (True, True, "原摘要", 0),
])
def test_tool_state_updates_order_and_checkpoint(
    make_graph, first_error, last_error, expected_summary, expected_cut,
):
    executed = []
    updates = [{"summary": "第一次更新", "summary_cut": 1}, {"summary": "第二次更新"}]
    errors = [first_error, last_error]

    @tool
    def update_summary(index: int) -> ToolResult:
        """返回摘要状态更新。"""
        executed.append(index)
        return ToolResult(f"更新 {index}", is_error=errors[index], state_update=updates[index])

    @tool
    def plain_mapping() -> dict:
        """返回普通字典，不更新图状态。"""
        return {"summary": "普通字典"}

    model = ScriptedChatModel(script=[tool_calls(
        ("update_summary", {"index": 0}, "first"),
        ("boom", {}, "failed"),
        ("update_summary", {"index": 1}, "last"),
        ("plain_mapping", {}, "plain"),
    ), "完成"])
    saver = InMemorySaver()
    tools = [update_summary, boom, plain_mapping]
    graph = make_graph(model, tools=tools, checkpointer=saver)
    out = graph.invoke({"messages": [HumanMessage("更新摘要")], "summary": "原摘要"}, run_config())

    assert executed == [0, 1]
    assert out["summary"] == expected_summary
    assert out.get("summary_cut", 0) == expected_cut
    results = [m for m in out["messages"] if isinstance(m, ToolMessage)]
    assert [m.tool_call_id for m in results] == ["first", "failed", "last", "plain"]
    assert [m.status for m in results] == [
        "error" if first_error else "success", "error", "error" if last_error else "success", "success",
    ]
    assert results[-1].content == '{"summary": "普通字典"}'
    restored = make_graph(ScriptedChatModel(), tools=tools, checkpointer=saver)
    saved = restored.get_state(run_config()).values
    assert saved["summary"] == expected_summary
    assert saved.get("summary_cut", 0) == expected_cut


def test_tool_call_context_isolated_after_success_and_error(make_graph):
    from mimir.tools._common import current_tool_call_id

    observed = []

    @tool
    def probe(fail: bool = False) -> str:
        """记录当前调用身份。"""
        observed.append(current_tool_call_id.get())
        if fail:
            raise ValueError("失败")
        return current_tool_call_id.get()

    model = ScriptedChatModel(script=[tool_calls(
        ("probe", {}, "first"), ("probe", {"fail": True}, "failed"), ("probe", {}, "last"),
    ), "完成"])
    token = current_tool_call_id.set("outer")
    try:
        out = ask(make_graph(model, tools=[probe]))
        assert current_tool_call_id.get() == "outer"
    finally:
        current_tool_call_id.reset(token)
    assert observed == ["first", "failed", "last"]
    results = [m for m in out["messages"] if isinstance(m, ToolMessage)]
    assert [(m.tool_call_id, m.status) for m in results] == [
        ("first", "success"), ("failed", "error"), ("last", "success"),
    ]
