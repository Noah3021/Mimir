"""任务清单在工具节点中的替换、错误保留与审批恢复。"""
from __future__ import annotations

import pytest
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.types import Command

from mimir.approval import ApprovalPolicy
from mimir.tools.collaboration import build_collaboration_tools
from tests.fakes import ScriptedChatModel, pending_interrupts, run_config, tool_calls


@pytest.mark.parametrize("replacement", [[], [{"content": "验证", "status": "completed"}]])
def test_todo_batch_replaces_in_order_and_error_preserves_last_success(make_graph, replacement):
    original = [{"content": "旧任务", "status": "pending"}]
    first = [{"content": "读取", "status": "completed"}, {"content": "修改", "status": "in_progress"}]
    calls = tool_calls(
        ("todo_write", {"todos": first}, "first"),
        ("todo_write", {"todos": replacement}, "replacement"),
        ("todo_write", {"todos": [{"content": "错误更新", "status": "done"}]}, "invalid"),
    )
    graph = make_graph(ScriptedChatModel(script=[calls, "完成"]), tools=build_collaboration_tools())
    cfg = run_config()
    out = graph.invoke({"messages": [HumanMessage("更新清单")], "todos": original}, cfg)
    assert out["todos"] == replacement
    assert graph.get_state(cfg).values["todos"] == replacement
    assert pending_interrupts(graph, cfg) == []
    results = [m for m in out["messages"] if isinstance(m, ToolMessage)]
    assert [(m.tool_call_id, m.status) for m in results] == [
        ("first", "success"), ("replacement", "success"), ("invalid", "error"),
    ]
    assert results[0].content == "清单已更新（1/2 完成）"
    assert results[1].content == ("清单已更新（1/1 完成）" if replacement else "清单已清空")
    assert results[2].content.startswith("错误：")


def test_todo_state_changes_only_after_all_approvals(make_graph):
    written = []

    @tool
    def write_step() -> str:
        """执行需要审批的修改。"""
        written.append("完成")
        return "完成"

    original = [{"content": "旧任务", "status": "pending"}]
    updated = [{"content": "新任务", "status": "in_progress"}]
    calls = tool_calls(("todo_write", {"todos": updated}, "todos"), ("write_step", {}, "write"))
    model = ScriptedChatModel(script=[calls, "完成"])
    graph = make_graph(model, tools=[*build_collaboration_tools(), write_step], approval=ApprovalPolicy(["write_step"]))
    cfg = run_config()
    graph.invoke({"messages": [HumanMessage("更新并修改")], "todos": original}, cfg)
    assert pending_interrupts(graph, cfg)[0].value["id"] == "write"
    assert graph.get_state(cfg).values["todos"] == original and written == []
    out = graph.invoke(Command(resume={"approved": True}), cfg)
    assert out["todos"] == updated and written == ["完成"]
    results = [m for m in out["messages"] if isinstance(m, ToolMessage)]
    assert [m.tool_call_id for m in results] == ["todos", "write"]
    assert len(model.calls) == 2 and pending_interrupts(graph, cfg) == []
