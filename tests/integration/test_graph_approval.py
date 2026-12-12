"""人工确认：interrupt / resume。核心是“副作用只发生一次”和多个确认的顺序。"""
from __future__ import annotations

import dataclasses
import json

import pytest
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.types import Command

from mimir.approval import ApprovalPolicy
from mimir.tools.collaboration import build_collaboration_tools
from mimir.tools.context import ToolContext
from mimir.tools.shell import build_shell_tools
from mimir.tools.web import FetchResult, build_web_tools, web_fetch_needs_approval
from tests.fakes import ScriptedChatModel, pending_interrupts, run_config, tool_call, tool_calls
from tests.unit.test_tools_shell import _default_test_shell, _py_exec


@pytest.fixture
def side_effects():
    return []


@pytest.fixture
def tools(side_effects):
    @tool
    def danger(n: int = 0) -> str:
        """有副作用的操作。"""
        side_effects.append(n)
        return f"done {n}"

    @tool
    def safe() -> str:
        """无需确认的操作。"""
        side_effects.append("safe")
        return "safe ok"

    return [danger, safe]


@pytest.fixture
def approval():
    return ApprovalPolicy(["danger"])


CFG = run_config("t1")


def results(graph):
    msgs = graph.get_state(CFG).values["messages"]
    return {m.tool_call_id: m for m in msgs if isinstance(m, ToolMessage)}


def test_interrupt_then_approve_runs_once(make_graph, tools, approval, side_effects):
    model = ScriptedChatModel(script=[tool_call("danger", {"n": 1}, "c1"), "完成"])
    graph = make_graph(model, tools=tools, approval=approval)
    graph.invoke({"messages": [HumanMessage("做")]}, CFG)

    ints = pending_interrupts(graph, CFG)
    assert len(ints) == 1
    assert ints[0].value == {"type": "approval", "tool": "danger", "args": {"n": 1}, "id": "c1"}
    assert side_effects == []  # 确认前不执行

    out = graph.invoke(Command(resume={"approved": True}), CFG)
    assert side_effects == [1]  # 恢复重放节点后只执行一次
    assert results(graph)["c1"].content == "done 1"
    assert out["messages"][-1].content == "完成"
    assert pending_interrupts(graph, CFG) == []
    assert len(model.calls) == 2  # 恢复时不会重新调用模型


@pytest.mark.parametrize("decision, expected", [
    ({"approved": False}, "不要重复尝试"),
    ({"approved": False, "feedback": "换个文件名"}, "用户反馈：换个文件名"),
    ("n", "不要重复尝试"),
])
def test_reject(make_graph, tools, approval, side_effects, decision, expected):
    model = ScriptedChatModel(script=[tool_call("danger", {"n": 1}, "c1"), "好的"])
    graph = make_graph(model, tools=tools, approval=approval)
    graph.invoke({"messages": [HumanMessage("做")]}, CFG)
    graph.invoke(Command(resume=decision), CFG)
    assert side_effects == []
    tm = results(graph)["c1"]
    assert tm.status == "error"
    assert "用户拒绝执行此操作" in tm.content and expected in tm.content


def test_multiple_calls_in_order(make_graph, tools, approval, side_effects):
    calls = tool_calls(("danger", {"n": 1}, "c1"), ("safe", {}, "c2"), ("danger", {"n": 2}, "c3"))
    model = ScriptedChatModel(script=[calls, "好"])
    graph = make_graph(model, tools=tools, approval=approval)
    graph.invoke({"messages": [HumanMessage("做")]}, CFG)

    assert [i.value["id"] for i in pending_interrupts(graph, CFG)] == ["c1"]
    graph.invoke(Command(resume={"approved": True}), CFG)
    assert [i.value["id"] for i in pending_interrupts(graph, CFG)] == ["c3"]
    assert side_effects == []  # 全部确认完才开始执行

    graph.invoke(Command(resume={"approved": False, "feedback": "第二个不要"}), CFG)
    assert side_effects == [1, "safe"]
    r = results(graph)
    assert r["c1"].content == "done 1"
    assert r["c2"].content == "safe ok"
    assert r["c3"].status == "error" and "第二个不要" in r["c3"].content
    # ToolMessage 顺序与调用顺序一致
    msgs = graph.get_state(CFG).values["messages"]
    assert [m.tool_call_id for m in msgs if isinstance(m, ToolMessage)] == ["c1", "c2", "c3"]


def test_argument_rules_interrupt_in_order_before_any_side_effects(make_graph, tools, side_effects):
    approval = ApprovalPolicy([], arg_rules={"danger": lambda args: args["n"] >= 3})
    model = ScriptedChatModel(script=[tool_calls(
        ("danger", {"n": 1}, "unconditional"),
        ("safe", {}, "safe"),
        ("danger", {"n": 3}, "approved"),
        ("danger", {"n": 4}, "rejected"),
    ), "完成"])
    graph = make_graph(model, tools=tools, approval=approval)
    graph.invoke({"messages": [HumanMessage("按参数确认")]}, CFG)
    assert pending_interrupts(graph, CFG)[0].value == {
        "type": "approval", "tool": "danger", "args": {"n": 3}, "id": "approved",
    }
    assert side_effects == []

    graph.invoke(Command(resume={"approved": True}), CFG)
    assert pending_interrupts(graph, CFG)[0].value["id"] == "rejected"
    assert side_effects == []

    final = graph.invoke(Command(resume={"approved": False}), CFG)
    assert side_effects == [1, "safe", 3]
    messages = [m for m in final["messages"] if isinstance(m, ToolMessage)]
    assert [m.tool_call_id for m in messages] == ["unconditional", "safe", "approved", "rejected"]
    assert [m.status for m in messages] == ["success", "success", "success", "error"]
    assert pending_interrupts(graph, CFG) == [] and len(model.calls) == 2


def test_allowed_tool_skips_interrupt(make_graph, tools, approval, side_effects):
    approval.allow("danger")
    model = ScriptedChatModel(script=[tool_call("danger", {"n": 5}, "c1"), "好"])
    graph = make_graph(model, tools=tools, approval=approval)
    graph.invoke({"messages": [HumanMessage("做")]}, CFG)
    assert pending_interrupts(graph, CFG) == []
    assert side_effects == [5]


def test_approval_disabled(make_graph, tools, side_effects):
    model = ScriptedChatModel(script=[tool_call("danger", {"n": 7}, "c1"), "好"])
    graph = make_graph(model, tools=tools, approval=ApprovalPolicy(["danger"], enabled=False))
    graph.invoke({"messages": [HumanMessage("做")]}, CFG)
    assert side_effects == [7]


def test_background_start_waits_for_all_approvals_and_is_not_replayed(make_graph, tools_config, tmp_path):
    cfg = dataclasses.replace(tools_config, shell_executable=_default_test_shell(), shell_output_dir=tmp_path / "logs")
    ctx = ToolContext(session_id="approval-session")
    shell_tools = build_shell_tools(cfg, ctx)
    command = _py_exec(ctx.shell_spec.kind, "print('once')")
    args = {"command": command, "run_in_background": True}
    model = ScriptedChatModel(script=[tool_calls(("run_shell", args, "b1"), ("run_shell", args, "b2")), "完成"])
    graph = make_graph(model, tools=shell_tools, approval=ApprovalPolicy(["run_shell"]))
    try:
        graph.invoke({"messages": [HumanMessage("启动两个任务")]}, CFG)
        assert pending_interrupts(graph, CFG)[0].value["id"] == "b1"
        assert ctx.background.list_tasks() == []
        graph.invoke(Command(resume={"approved": True}), CFG)
        assert pending_interrupts(graph, CFG)[0].value["id"] == "b2"
        assert ctx.background.list_tasks() == []
        final = graph.invoke(Command(resume={"approved": True}), CFG)
        assert final["messages"][-1].content == "完成"
        assert [t.task_id for t in ctx.background.list_tasks()] == ["bg-1", "bg-2"]
        assert [t.call_id for t in ctx.background.list_tasks()] == ["b1", "b2"]
        assert [m.tool_call_id for m in final["messages"] if isinstance(m, ToolMessage)] == ["b1", "b2"]
    finally:
        ctx.background.close()


def test_questions_and_approvals_interrupt_in_call_order(make_graph, tools, approval, side_effects):
    calls = tool_calls(
        ("ask_user", {
            "question": "先选一项",
            "options": [{"label": "A", "description": "甲"}, {"label": "B", "description": "乙"}],
            "multi_select": True,
        }, "q1"),
        ("danger", {"n": 7}, "d1"),
        ("ask_user", {
            "question": "再选一项",
            "options": [{"label": "是", "description": "继续"}, {"label": "否", "description": "停止"}],
        }, "q2"),
    )
    model = ScriptedChatModel(script=[calls, "完成"])
    graph = make_graph(model, tools=[*build_collaboration_tools(), *tools], approval=approval)
    graph.invoke({"messages": [HumanMessage("需要选择")]}, CFG)

    assert pending_interrupts(graph, CFG)[0].value == {
        "type": "question", "question": "先选一项",
        "options": [{"label": "A", "description": "甲"}, {"label": "B", "description": "乙"}],
        "multi_select": True, "id": "q1",
    }
    assert side_effects == []

    graph.invoke(Command(resume={"selected": ["B", "A"], "text": "补充"}), CFG)
    assert pending_interrupts(graph, CFG)[0].value["type"] == "approval"
    assert pending_interrupts(graph, CFG)[0].value["id"] == "d1"
    assert side_effects == []

    graph.invoke(Command(resume={"approved": True}), CFG)
    assert pending_interrupts(graph, CFG)[0].value["id"] == "q2"
    assert side_effects == []

    final = graph.invoke(Command(resume={"selected": ["是"], "text": ""}), CFG)
    result_by_id = {m.tool_call_id: m for m in final["messages"] if isinstance(m, ToolMessage)}
    assert json.loads(result_by_id["q1"].content) == {"selected": ["A", "B"], "text": "补充"}
    assert result_by_id["q2"].content == '{"selected": ["是"], "text": ""}'
    assert result_by_id["d1"].content == "done 7"
    assert side_effects == [7]


@pytest.mark.parametrize(("registered_tools", "args", "expected"), [
    ([], {"question": "选什么", "options": [{"label": "A", "description": "a"},
                                             {"label": "B", "description": "b"}]}, "不存在工具"),
    (True, {"question": "选什么", "options": [{"label": "A", "description": "a"}]}, "参数不合法"),
])
def test_unavailable_or_invalid_question_does_not_interrupt(make_graph, registered_tools, args, expected):
    registered = build_collaboration_tools() if registered_tools is True else registered_tools
    model = ScriptedChatModel(script=[tool_call("ask_user", args, "q1"), "完成"])
    graph = make_graph(model, tools=registered)
    graph.invoke({"messages": [HumanMessage("选择")]}, CFG)
    assert pending_interrupts(graph, CFG) == []
    message = next(m for m in graph.get_state(CFG).values["messages"] if isinstance(m, ToolMessage))
    assert message.status == "error" and expected in message.content


def test_question_interrupt_is_independent_of_approval_switch(make_graph):
    model = ScriptedChatModel(script=[tool_call("ask_user", {
        "question": "继续吗？",
        "options": [{"label": "继续", "description": "继续执行"},
                    {"label": "停止", "description": "停止执行"}],
    }, "q1"), "完成"])
    graph = make_graph(
        model,
        tools=build_collaboration_tools(),
        approval=ApprovalPolicy(["ask_user"], enabled=False),
    )
    graph.invoke({"messages": [HumanMessage("需要选择")]}, CFG)
    assert pending_interrupts(graph, CFG)[0].value["type"] == "question"


def test_long_web_urls_wait_for_all_approvals_without_replaying_side_effects(
    make_graph, tools_config, tools, side_effects, monkeypatch,
):
    requested = []

    def fetch(url, **kwargs):
        requested.append(url)
        return FetchResult(url, content_type="text/plain", text="文档正文")

    monkeypatch.setattr("mimir.tools.web.fetch_url", fetch)
    first_url = "https://example.com/?" + "q" * 501
    second_url = "https://example.com/" + "x" * 2001
    model = ScriptedChatModel(script=[tool_calls(
        ("danger", {"n": 1}, "write"),
        ("web_fetch", {"url": first_url}, "first-web"),
        ("web_fetch", {"url": second_url}, "second-web"),
    ), "完成"])
    policy = ApprovalPolicy(["danger"], arg_rules={"web_fetch": web_fetch_needs_approval})
    graph = make_graph(model, tools=[*tools, *build_web_tools(tools_config)], approval=policy)
    graph.invoke({"messages": [HumanMessage("读取文档并写入")]}, CFG)
    for call_id in ("write", "first-web", "second-web"):
        assert pending_interrupts(graph, CFG)[0].value["id"] == call_id
        assert side_effects == [] and requested == []
        final = graph.invoke(Command(resume={"approved": call_id != "second-web"}), CFG)
    assert side_effects == [1] and requested == [first_url]
    messages = [m for m in final["messages"] if isinstance(m, ToolMessage)]
    assert [(m.tool_call_id, m.status) for m in messages] == [
        ("write", "success"), ("first-web", "success"), ("second-web", "error"),
    ]
    assert messages[1].content.endswith("</external-data>")
    assert pending_interrupts(graph, CFG) == [] and len(model.calls) == 2


@pytest.mark.parametrize("long_url,enabled,allowed,required,interrupts", [
    (False, True, False, False, False),
    (True, True, False, False, True),
    (True, False, False, False, False),
    (True, True, True, False, False),
    (False, True, False, True, True),
    (True, True, False, True, True),
])
def test_web_url_approval_obeys_switch_session_allow_and_required_list(
    make_graph, tools_config, monkeypatch, long_url, enabled, allowed, required, interrupts,
):
    requested = []

    def fetch(url, **kwargs):
        requested.append(url)
        return FetchResult(url, content_type="text/plain", text="正文")

    monkeypatch.setattr("mimir.tools.web.fetch_url", fetch)
    url = "https://example.com/" + ("?" + "q" * 501 if long_url else "doc")
    policy = ApprovalPolicy(["web_fetch"] if required else [], enabled=enabled,
                            arg_rules={"web_fetch": web_fetch_needs_approval})
    if allowed:
        policy.allow("web_fetch")
    model = ScriptedChatModel(script=[tool_call("web_fetch", {"url": url}, "web"), "完成"])
    graph = make_graph(model, tools=build_web_tools(tools_config), approval=policy)
    final = graph.invoke({"messages": [HumanMessage("读取文档")]}, CFG)
    assert bool(pending_interrupts(graph, CFG)) is interrupts
    if interrupts:
        assert requested == []
        final = graph.invoke(Command(resume={"approved": True}), CFG)
    assert requested == [url]
    message = next(m for m in final["messages"] if isinstance(m, ToolMessage))
    assert message.status == "success" and message.content.endswith("</external-data>")


def test_invalid_web_budget_does_not_request_approval_or_fetch(make_graph, tools_config, monkeypatch):
    monkeypatch.setattr("mimir.tools.web.fetch_url", lambda *a, **kw: pytest.fail("无效参数不应抓取网页"))
    url = "https://example.com/" + "x" * 2001
    model = ScriptedChatModel(script=[tool_call("web_fetch", {"url": url, "max_chars": 0}, "web"), "完成"])
    graph = make_graph(model, tools=build_web_tools(tools_config),
                       approval=ApprovalPolicy([], arg_rules={"web_fetch": web_fetch_needs_approval}))
    final = graph.invoke({"messages": [HumanMessage("读取文档")]}, CFG)
    assert pending_interrupts(graph, CFG) == []
    message = next(m for m in final["messages"] if isinstance(m, ToolMessage))
    assert message.status == "error" and "max_chars" in message.content


@pytest.mark.parametrize("http_error", [False, True])
def test_web_wrapper_survives_graph_final_output_limit(make_graph, tools_config, monkeypatch, http_error):
    cfg = dataclasses.replace(tools_config, max_output_chars=200)
    url = "https://example.com/doc"

    def fetch(url, **kwargs):
        return FetchResult(url, content_type="text/plain", text="正文" * 5000,
                           message="错误：HTTP 500 Internal Server Error" if http_error else "", is_error=http_error)

    monkeypatch.setattr("mimir.tools.web.fetch_url", fetch)
    model = ScriptedChatModel(script=[tool_call("web_fetch", {"url": url, "max_chars": 5000}, "web"), "完成"])
    graph = make_graph(model, tools=build_web_tools(cfg), max_tool_output_chars=200)
    final = graph.invoke({"messages": [HumanMessage("读取网页")]}, CFG)
    message = next(m for m in final["messages"] if isinstance(m, ToolMessage))
    assert message.status == ("error" if http_error else "success")
    assert len(message.content) <= 200 and message.content.endswith("</external-data>")
    assert message.content.count("</external-data>") == 1


def test_permission_engine_deny_ask_allow_in_graph(make_graph, tmp_path):
    import yaml

    from mimir.permissions import PermissionEngine, project_settings_path

    executed: list[str] = []

    @tool
    def run_shell(command: str) -> str:
        """模拟执行 shell。"""
        executed.append(command)
        return f"ran: {command}"

    @tool
    def read_file(path: str) -> str:
        """模拟读取文件。"""
        executed.append(f"read:{path}")
        return f"content:{path}"

    ws = tmp_path / "ws"
    (ws / ".mimir").mkdir(parents=True)
    project_settings_path(ws).write_text(
        yaml.safe_dump(
            {
                "permissions": {
                    "allow": ["run_shell(pytest*)"],
                    "ask": ["run_shell(git push*)"],
                    "deny": ["read_file(.env*)"],
                }
            }
        ),
        encoding="utf-8",
    )
    engine = PermissionEngine.from_workspace(ws, mimir_home_dir=tmp_path / "home")
    policy = ApprovalPolicy(["run_shell"], engine=engine)

    calls = tool_calls(
        ("read_file", {"path": "./src/../.env"}, "c_deny"),
        ("run_shell", {"command": "pytest -q"}, "c_allow"),
        ("run_shell", {"command": "git push origin feat"}, "c_ask"),
    )
    model = ScriptedChatModel(script=[calls, "已汇报"])
    graph = make_graph(model, tools=[run_shell, read_file], approval=policy)

    graph.invoke({"messages": [HumanMessage("执行三项")]}, CFG)
    ints = pending_interrupts(graph, CFG)
    # 只有 c_ask 触发 interrupt；c_deny 不弹确认，c_allow 直接放行；且确认完成前均未产生副作用
    assert len(ints) == 1
    assert ints[0].value["id"] == "c_ask"
    assert ints[0].value["suggested_rule"] == "run_shell(git push*)"
    assert ints[0].value["matched_rule"] == "run_shell(git push*)"
    assert ints[0].value["matched_source"] == "project"
    assert executed == []

    final = graph.invoke(Command(resume={"approved": True}), CFG)
    assert executed == ["pytest -q", "git push origin feat"]
    r = results(graph)
    assert r["c_deny"].status == "error"
    assert "read_file(.env*)" in r["c_deny"].content
    assert "project" in r["c_deny"].content
    assert r["c_allow"].status == "success" and r["c_allow"].content == "ran: pytest -q"
    assert r["c_ask"].status == "success" and r["c_ask"].content == "ran: git push origin feat"
    assert final["messages"][-1].content == "已汇报"
