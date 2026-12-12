"""TurnRunner：一轮对话产生的事件、危险操作确认回调、中断和出错。"""
from __future__ import annotations

import signal
import threading

import pytest
from langchain_core.messages import ToolMessage
from langchain_core.tools import tool

from mimir import turn
from mimir.agent import AgentRuntime
from mimir.approval import ApprovalPolicy
from mimir.config import load_settings
from mimir.tools._common import ToolResult, set_meta
from tests.fakes import ScriptedChatModel, tool_call, tool_calls

CONFIG = """
agent:
  name: Mimir
  default_model: m1
  system_prompt: "测试"
  project:
    git_status: false
models:
  m1: {provider: openai, model: model-one, api_key: x}
tools:
  require_approval: [write_file]
memory:
  db_path: data/sessions.db
  transcripts: {enabled: true, dir: data/transcripts}
cli:
  history_file: ""
logging:
  file: ""
"""


@pytest.fixture
def model():
    return ScriptedChatModel(responder=lambda m: "你好呀")


@pytest.fixture
def rt(tmp_path, workspace, model, monkeypatch):
    monkeypatch.setattr("mimir.agent.create_llm", lambda mc, **kw: model)
    cfg = tmp_path / "config.yaml"
    cfg.write_text(CONFIG, encoding="utf-8")
    runtime = AgentRuntime(load_settings(cfg, workspace=workspace))
    yield runtime
    runtime.close()


def run(rt, text="你好", *, ask=None, ask_question=None, allow_questions=False, streaming=False, setup=None):
    events: list = []
    asked: list[dict] = []

    def default_ask(value):
        asked.append(value)
        return {"approved": True}, False

    runner = turn.TurnRunner(
        rt, events.append, ask or default_ask, ask_question=ask_question,
        allow_questions=allow_questions, streaming=streaming,
    )
    if setup:
        setup(runner)
    end = runner.run(text)
    return end, events, asked


def texts(events) -> str:
    return "".join(e.text for e in events if isinstance(e, turn.TextDelta))


@pytest.mark.parametrize("streaming", [False, True])
def test_plain_answer(rt, streaming):
    end, events, _ = run(rt, streaming=streaming)
    assert isinstance(events[0], turn.Status) and events[0].text == turn.THINKING
    assert texts(events) == "你好呀"
    assert events[-1] is end
    assert end.error is None and not end.interrupted
    assert end.usage is not None


def test_tool_call_with_approval(rt, model, workspace):
    model.script = [tool_call("write_file", {"path": "a.txt", "content": "hi"}), "写好了"]
    end, events, asked = run(rt, "写个文件")
    assert [v["tool"] for v in asked] == ["write_file"]
    assert (workspace / "a.txt").read_text(encoding="utf-8") == "hi"
    kinds = [type(e) for e in events]
    assert kinds.index(turn.ToolCall) < kinds.index(turn.ToolResult)
    assert any(isinstance(e, turn.Status) and e.text == turn.RUNNING_TOOLS for e in events)
    assert texts(events) == "写好了"
    assert end.error is None


def test_always_allow_applies_after_turn(rt, model):
    model.script = [tool_call("write_file", {"path": "a.txt", "content": "1"}), "ok"]
    seen = []

    def ask(value):
        seen.append(rt.approval.needs("write_file", value["args"]))
        return {"approved": True}, True

    run(rt, ask=ask)
    assert seen == [True]  # 本轮内策略不变
    assert "write_file" in rt.approval.session_allowed


def test_argument_rule_always_allow_applies_only_after_turn(rt, model, workspace):
    rt.approval = ApprovalPolicy([], arg_rules={"write_file": lambda args: args["path"].endswith(".txt")})
    rt.switch_model(rt.model_name)
    model.script = [tool_calls(
        ("write_file", {"path": "first.txt", "content": "第一次"}, "first"),
        ("write_file", {"path": "second.txt", "content": "第二次"}, "second"),
    ), "完成"]
    seen = []

    def ask(value):
        seen.append((value["id"], rt.approval.needs("write_file", value["args"])))
        return {"approved": True}, True

    end, _, _ = run(rt, ask=ask)
    assert end.error is None and seen == [("first", True), ("second", True)]
    assert "write_file" in rt.approval.session_allowed
    assert (workspace / "first.txt").read_text(encoding="utf-8") == "第一次"
    assert (workspace / "second.txt").read_text(encoding="utf-8") == "第二次"

    model.script = [tool_call("write_file", {"path": "third.txt", "content": "下一轮"}), "完成"]
    end, _, _ = run(rt, ask=ask)
    assert end.error is None and len(seen) == 2
    assert (workspace / "third.txt").read_text(encoding="utf-8") == "下一轮"


def test_cancel_before_run(rt, model):
    end, events, _ = run(rt, setup=lambda r: r.cancel())
    assert end.interrupted
    assert model.calls == []
    assert events == [end]


def test_cancel_during_approval_skips_tool(rt, model, workspace):
    model.script = [tool_call("write_file", {"path": "a.txt", "content": "hi"}), "写好了"]
    holder = {}

    def ask(value):
        holder["runner"].cancel()  # 例如用户在确认框里按了 Esc
        return {"approved": True}, True

    end, _, _ = run(rt, ask=ask, setup=lambda r: holder.setdefault("runner", r))
    assert end.interrupted
    assert not (workspace / "a.txt").exists()
    assert "write_file" not in rt.approval.session_allowed


def test_question_callback_returns_structured_answer(rt, model):
    model.script = [tool_call("ask_user", {
        "question": "选择方案",
        "options": [{"label": "A", "description": "第一项"}, {"label": "B", "description": "第二项"}],
    }, "question-1"), "已按选择继续"]
    asked = []

    def ask_question(value):
        asked.append(value)
        return {"selected": ["B"], "text": ""}

    end, events, _ = run(rt, ask_question=ask_question, allow_questions=True)
    result = next(m for m in rt.messages() if isinstance(m, ToolMessage))
    assert asked[0]["type"] == "question" and asked[0]["id"] == "question-1"
    assert result.content == '{"selected": ["B"], "text": ""}' and result.status == "success"
    assert not end.interrupted and end.error is None
    assert texts(events) == "已按选择继续"


def test_question_escape_preserves_answer_and_cancels_rest_of_batch(rt, model, workspace):
    model.script = [tool_calls(
        ("ask_user", {
            "question": "第一问",
            "options": [{"label": "A", "description": "甲"}, {"label": "B", "description": "乙"}],
        }, "question-1"),
        ("ask_user", {
            "question": "第二问",
            "options": [{"label": "C", "description": "丙"}, {"label": "D", "description": "丁"}],
        }, "question-2"),
        ("write_file", {"path": "never.txt", "content": "no"}, "write-1"),
    ), "继续"]
    asked = []

    def ask_question(value):
        asked.append(value["id"])
        return {"selected": ["B"], "text": ""} if value["id"] == "question-1" else None

    end, _, _ = run(rt, ask_question=ask_question, allow_questions=True)
    results = {m.tool_call_id: m for m in rt.messages() if isinstance(m, ToolMessage)}
    assert asked == ["question-1", "question-2"]
    assert results["question-1"].content == '{"selected": ["B"], "text": ""}'
    assert results["question-1"].status == "success"
    assert results["question-2"].content == '{"selected": [], "text": "用户未回答"}'
    assert results["question-2"].status == "error"
    assert results["write-1"].status == "error" and "未执行" in results["write-1"].content
    assert not (workspace / "never.txt").exists()
    assert end.interrupted and end.error is None
    assert rt.state().next == () and rt.repair_dangling_tool_calls() == 0

    model.script = ["继续执行"]
    end2, _, _ = run(rt, "继续任务")
    assert not end2.interrupted and end2.error is None
    assert len(model.calls) == 2


def test_noninteractive_question_returns_assumption_prompt_without_waiting(rt, model):
    model.script = [tool_call("ask_user", {
        "question": "选择方案",
        "options": [{"label": "A", "description": "第一项"}, {"label": "B", "description": "第二项"}],
    }, "question-1"), "我会说明假设"]
    callback_calls = []
    end, events, _ = run(
        rt, ask_question=lambda value: callback_calls.append(value), allow_questions=False,
    )
    result = next(m for m in rt.messages() if isinstance(m, ToolMessage))
    assert result.content == "当前无法询问用户，请根据已有信息自行做出合理选择，并在回答中说明你的假设"
    assert result.status == "success" and callback_calls == []
    assert not end.interrupted and end.error is None and texts(events) == "我会说明假设"


def test_todo_updates_emit_saved_snapshots_and_clear_even_without_streaming(rt, model):
    todos = [{"content": "等待用户确认", "status": "in_progress"}]
    model.script = [
        tool_call("todo_write", {"todos": todos}),
        tool_call("todo_write", {"todos": [{"content": "无效状态", "status": "unknown"}]}),
        tool_call("todo_write", {"todos": []}),
        "完成",
    ]
    end, events, _ = run(rt)
    updates = [event for event in events if isinstance(event, turn.TodosUpdated)]
    assert [event.todos for event in updates] == [todos, []]
    assert rt.todos() == [] and end.error is None
    assert events.index(updates[0]) < events.index(updates[1]) < events.index(end)


def test_keyboard_interrupt_counts_as_interrupted(rt, model):
    model.script = [KeyboardInterrupt()]
    end, _, _ = run(rt)
    assert end.interrupted and end.error is None


def test_model_error_is_reported(rt, model):
    model.script = [RuntimeError("接口挂了")]
    end, _, _ = run(rt)
    assert isinstance(end.error, RuntimeError)
    assert not end.interrupted


def test_tool_output_streamed_and_cancel_interrupts_subprocess(rt, model):
    """run_shell 的实时输出经 ToolOutput 转发，且 TurnRunner.cancel() 能穿透中断正在运行的子进程。"""
    import sys
    import threading
    import time
    from pathlib import Path

    kind = rt.tool_ctx.shell_spec.kind
    exe = Path(sys.executable).as_posix() if kind in ("bash", "sh") else sys.executable
    py = f'& "{exe}"' if kind == "pwsh" else f'"{exe}"'
    cmd = f'{py} -c "import time; print(\'LIVE_READY\', flush=True); time.sleep(30)"'

    model.script = [tool_call("run_shell", {"command": cmd}, "call-shell-1"), "不应到达"]
    events: list = []
    runner_box: list[turn.TurnRunner] = []

    def on_event(ev):
        events.append(ev)
        if isinstance(ev, turn.ToolOutput) and "LIVE_READY" in ev.text:
            # 收到实时输出后从外部线程取消本轮（模拟用户在 TUI 按 Esc）
            threading.Thread(target=runner_box[0].cancel, daemon=True).start()

    runner = turn.TurnRunner(rt, on_event, lambda v: ({"approved": True}, False), streaming=False)
    runner_box.append(runner)
    started = time.monotonic()
    end = runner.run("跑一个长命令")
    elapsed = time.monotonic() - started

    assert end.interrupted is True
    assert end.error is None
    assert elapsed < 5.0
    assert rt.tool_ctx.cancel_event.is_set()
    outputs = [e for e in events if isinstance(e, turn.ToolOutput)]
    assert outputs and outputs[0].call_id == "call-shell-1"
    assert "LIVE_READY" in "".join(e.text for e in outputs)
    results = [m for m in rt.messages() if isinstance(m, ToolMessage)]
    assert len(results) == 1 and results[0].tool_call_id == "call-shell-1"
    assert results[0].status == "error" and "已被用户中断" in results[0].content
    assert rt.state().next == () and len(model.calls) == 1
    assert rt.repair_dangling_tool_calls() == 0

    # 下一轮开始时 cancel_event 自动清空，不影响后续执行
    model.script = ["恢复正常"]
    end2, _, _ = run(rt, "下一轮")
    assert not end2.interrupted
    assert not rt.tool_ctx.cancel_event.is_set()


@pytest.mark.parametrize("streaming", [False, True])
def test_cancel_parallel_batch_preserves_completed_results(rt, model, workspace, streaming):
    barrier = threading.Barrier(8)
    lock = threading.Lock()
    entered = []
    writes = []
    events = []

    @tool
    def write_step(index: int) -> ToolResult:
        """写入当前步骤并返回状态更新。"""
        writes.append(index)
        (workspace / f"step-{index}.txt").write_text("完成", encoding="utf-8")
        return ToolResult(f"写入 {index}", state_update={"summary": f"写入 {index}"})

    @tool
    def read_step(index: int) -> ToolResult:
        """八个读取开始后取消，排队读取不应进入。"""
        with lock:
            entered.append(index)
        barrier.wait(5)
        if index == 0:
            runner.cancel()
        assert rt.tool_ctx.cancel_event.wait(5)
        return ToolResult(f"读取 {index}", state_update={"summary": f"读取 {index}"})

    set_meta(write_step, read_only=False)
    set_meta(read_step, read_only=True)
    rt.tools.extend([write_step, read_step])
    rt.switch_model(rt.model_name)
    calls = tool_calls(
        ("write_step", {"index": 0}, "written"),
        *(("read_step", {"index": i}, f"read-{i}") for i in range(12)),
        ("write_step", {"index": 1}, "not-written"),
    )
    model.script = [calls, "不应请求"]
    runner = turn.TurnRunner(rt, events.append, lambda value: ({"approved": True}, False), streaming=streaming)
    end = runner.run("执行后取消")

    assert end.interrupted and end.error is None
    assert set(entered) == set(range(8))
    assert writes == [0]
    assert (workspace / "step-0.txt").read_text(encoding="utf-8") == "完成"
    assert not (workspace / "step-1.txt").exists()
    results = [m for m in rt.messages() if isinstance(m, ToolMessage)]
    assert [m.tool_call_id for m in results] == ["written", *(f"read-{i}" for i in range(12)), "not-written"]
    assert all(m.status == "success" for m in results[:9])
    assert all(m.status == "error" and "未执行" in m.content for m in results[9:])
    assert len([e for e in events if isinstance(e, turn.ToolResult)]) == 14
    assert rt.state().values["summary"] == "读取 7"
    assert rt.state().next == () and len(model.calls) == 1
    assert rt.repair_dangling_tool_calls() == 0

    model.script = ["继续"]
    end2, _, _ = run(rt, "下一轮")
    assert not end2.interrupted and end2.error is None
    assert writes == [0] and len(model.calls) == 2


@pytest.mark.parametrize("require_approval", [False, True])
def test_sigint_during_tools_saves_results_and_restores_handler(rt, model, workspace, require_approval):
    original_handler = signal.getsignal(signal.SIGINT)
    written = []

    @tool
    def write_step(index: int) -> ToolResult:
        """模拟工具执行期间的 Ctrl+C。"""
        written.append(index)
        (workspace / f"step-{index}.txt").write_text("完成", encoding="utf-8")
        handler = signal.getsignal(signal.SIGINT)
        assert handler is not original_handler and callable(handler)
        handler(signal.SIGINT, None)
        return ToolResult("写入完成", state_update={"summary": "已完成写入"})

    set_meta(write_step, read_only=False)
    rt.tools.append(write_step)
    rt.switch_model(rt.model_name)
    if require_approval:
        rt.approval.required.add("write_step")
    model.script = [tool_calls(
        ("write_step", {"index": 0}, "written"), ("write_step", {"index": 1}, "cancelled"),
    ), "不应请求"]
    end, events, asked = run(rt, "写入时取消")

    assert end.interrupted and end.error is None
    assert written == [0] and not (workspace / "step-1.txt").exists()
    assert len(asked) == (2 if require_approval else 0)
    results = [m for m in rt.messages() if isinstance(m, ToolMessage)]
    assert [(m.tool_call_id, m.status) for m in results] == [("written", "success"), ("cancelled", "error")]
    assert rt.state().values["summary"] == "已完成写入"
    assert rt.state().next == () and len(model.calls) == 1
    assert len([e for e in events if isinstance(e, turn.ToolResult)]) == 2
    assert signal.getsignal(signal.SIGINT) is original_handler


def test_resume_snapshot_once_combines_project_update_and_keeps_records_raw(rt, model, workspace):
    from mimir.project_context import PROJECT_UPDATE_KEY
    from mimir.todo import TODO_REMINDER_KEY, todo_reminder_of

    todos = [{"content": "继续修改", "status": "in_progress"}]
    rt.settings.agent.todo_nudge_calls = 1
    rt.switch_model(rt.model_name)
    model.script = [tool_call("todo_write", {"todos": todos}),
                    tool_call("calculator", {"expression": "1+1"}), "已记录"]
    run(rt, "开始任务")
    assert rt.state().values["todo_nudge_sent"] is True
    rt.resume_session(rt.thread_id)
    (workspace / "MIMIR.md").write_text("新增项目规则", encoding="utf-8")
    model.script = ["继续执行"]
    run(rt, "恢复后问题")
    snapshot = next(m for m in rt.messages() if m.content == "恢复后问题")
    assert todo_reminder_of(snapshot) == {"kind": "snapshot", "todos": todos}
    assert PROJECT_UPDATE_KEY in snapshot.additional_kwargs
    first_sent = next(m for m in model.calls[-1] if m.id == snapshot.id)
    assert "<system-reminder>" in first_sent.content and "新增项目规则" in first_sent.content
    assert TODO_REMINDER_KEY not in first_sent.additional_kwargs
    assert PROJECT_UPDATE_KEY not in first_sent.additional_kwargs

    rt.switch_model(rt.model_name)
    run(rt, "下一条问题")
    later = next(m for m in model.calls[-1] if m.id == snapshot.id)
    assert later.content == first_sent.content
    snapshots = [m for m in rt.messages() if (todo_reminder_of(m) or {}).get("kind") == "snapshot"]
    assert len(snapshots) == 1
    assert rt.state().values["todo_calls_since_update"] == 1 and rt.state().values["todo_nudge_sent"] is True
    assert all(TODO_REMINDER_KEY not in m.additional_kwargs for call in model.calls for m in call)
    transcript = rt.transcript.path(rt.thread_id).read_text(encoding="utf-8")
    assert TODO_REMINDER_KEY not in transcript and "<system-reminder>" not in transcript


def test_cancel_before_resume_turn_keeps_pending_snapshot(rt, model):
    from mimir.todo import todo_reminder_of

    todos = [{"content": "继续任务", "status": "pending"}]
    model.script = [tool_call("todo_write", {"todos": todos}), "已记录"]
    run(rt)
    rt.resume_session(rt.thread_id)
    previous_count = len(rt.messages())
    end, _, _ = run(rt, setup=lambda runner: runner.cancel())
    assert end.interrupted and len(rt.messages()) == previous_count
    run(rt, "恢复后的第一条")
    message = next(m for m in rt.messages() if m.content == "恢复后的第一条")
    assert todo_reminder_of(message)["todos"] == todos


def test_new_session_clears_pending_resume_snapshot(rt, model):
    from mimir.todo import todo_reminder_of

    model.script = [tool_call("todo_write", {"todos": [{"content": "旧任务", "status": "pending"}]}), "已记录"]
    run(rt)
    rt.resume_session(rt.thread_id)
    rt.new_session()
    run(rt, "新会话")
    assert all(todo_reminder_of(m) is None for m in rt.messages())
    rt.resume_session(rt.thread_id)
    run(rt, "恢复空清单")
    assert all(todo_reminder_of(m) is None for m in rt.messages())


def child_approval(index=0, tool_name="write_file"):
    return {"tool": tool_name, "args": {"path": f"child-{index}.txt"}, "id": f"child-{index}",
            "subagent": {"agent": "general", "agent_id": f"{index:08x}", "description": "写入子任务结果"}}


@pytest.mark.parametrize("outcome", ["complete", "cancel", "model-error", "begin-error"])
def test_turn_bridge_is_attached_at_start_and_removed_on_every_exit(rt, model, monkeypatch, outcome):
    bridges = []
    begin_turn = rt.begin_turn

    def begin():
        bridges.append(rt.tool_ctx.turn_bridge)
        assert bridges[-1] is not None
        begin_turn()
        if outcome == "begin-error":
            raise RuntimeError("无法开始本轮")

    monkeypatch.setattr(rt, "begin_turn", begin)
    if outcome == "model-error":
        model.script = [RuntimeError("模型失败")]
    end, _, _ = run(rt, setup=(lambda runner: runner.cancel()) if outcome == "cancel" else None)
    assert end.interrupted is (outcome == "cancel")
    assert (end.error is not None) is (outcome in {"model-error", "begin-error"})
    assert rt.tool_ctx.turn_bridge is None
    if outcome == "complete":
        run(rt, "下一轮")
        assert len(bridges) == 2 and bridges[0] is not bridges[1]
        assert rt.tool_ctx.turn_bridge is None


@pytest.mark.parametrize("first_source", ["parent", "child"])
def test_always_allow_is_immediate_for_children_and_preserves_parent_replay(rt, model, workspace, first_source):
    decisions = []

    @tool
    def child_step(index: int) -> str:
        """通过本轮通道审批子任务。"""
        assert rt.approval.needs("write_file", {})
        decision, always = rt.tool_ctx.turn_bridge.request_approval(child_approval(index))
        decisions.append((decision, always))
        return "已允许" if decision["approved"] else "已拒绝"

    rt.tools.append(child_step)
    rt.switch_model(rt.model_name)
    calls = [tool_call("child_step", {"index": index}, f"child-{index}") for index in range(2)]
    if first_source == "parent":
        calls.insert(0, tool_call("write_file", {"path": "first.txt", "content": "首次写入"}, "parent-first"))
    model.script = [*calls, tool_call("write_file", {"path": "last.txt", "content": "最后写入"}, "parent-last"), "完成"]
    asked = []

    def ask(value):
        assert rt.approval.needs("write_file", {})
        asked.append(value)
        return {"approved": True}, len(asked) == 1

    end, _, _ = run(rt, ask=ask)
    assert end.error is None and not end.interrupted
    assert len(asked) == 2 and asked[-1]["id"] == "parent-last"
    assert bool(asked[0].get("subagent")) is (first_source == "child")
    assert decisions == [({"approved": True}, first_source == "child"), ({"approved": True}, False)]
    assert (workspace / "last.txt").read_text(encoding="utf-8") == "最后写入"
    assert "write_file" in rt.approval.session_allowed
    assert rt.tool_ctx.turn_bridge is None


def test_child_approval_rejection_preserves_feedback_and_does_not_allow_later_calls(rt, model):
    responses = []

    @tool
    def child_step(index: int) -> ToolResult:
        """把子任务审批结果交回模型。"""
        decision, always = rt.tool_ctx.turn_bridge.request_approval(child_approval(index))
        responses.append((decision, always))
        return ToolResult(decision.get("feedback", "已允许"), is_error=not decision["approved"])

    rt.tools.append(child_step)
    rt.switch_model(rt.model_name)
    model.script = [tool_calls(("child_step", {"index": 0}, "c0"), ("child_step", {"index": 1}, "c1")), "已调整"]
    asked = []

    def ask(value):
        asked.append(value)
        return ({"approved": False, "feedback": "请先缩小修改范围"}, False) if len(asked) == 1 else (
            {"approved": True}, False,
        )

    end, _, _ = run(rt, ask=ask)
    assert end.error is None and len(asked) == 2
    results = [message for message in rt.messages() if isinstance(message, ToolMessage)]
    assert results[0].status == "error" and results[0].content == "请先缩小修改范围"
    assert results[1].status == "success"
    assert responses == [({"approved": False, "feedback": "请先缩小修改范围"}, False), ({"approved": True}, False)]
    assert "write_file" not in rt.approval.session_allowed


def test_parallel_child_approvals_and_events_use_serial_callbacks(rt, model):
    barrier = threading.Barrier(8)
    event_entered, release_event = threading.Event(), threading.Event()
    approval_entered, release_approval = threading.Event(), threading.Event()
    event_guard, approval_guard = threading.Lock(), threading.Lock()
    events, asked = [], []

    @tool
    def child_step(index: int) -> str:
        """并发请求界面事件和审批。"""
        barrier.wait(5)
        bridge = rt.tool_ctx.turn_bridge
        bridge.emit_event(turn.Status(f"子任务状态 {index}"))
        decision, _ = bridge.request_approval(child_approval(index))
        return "已允许" if decision["approved"] else "已拒绝"

    set_meta(child_step, read_only=True)
    rt.tools.append(child_step)
    rt.switch_model(rt.model_name)
    model.script = [tool_calls(*(("child_step", {"index": i}, f"c{i}") for i in range(8))), "完成"]

    def emit(event):
        assert event_guard.acquire(blocking=False), "界面事件回调不能并发执行"
        try:
            if isinstance(event, turn.Status) and event.text.startswith("子任务状态"):
                event_entered.set()
                assert release_event.wait(5)
            events.append(event)
        finally:
            event_guard.release()

    def ask(value):
        assert approval_guard.acquire(blocking=False), "同一时刻只能显示一个审批框"
        try:
            asked.append(value)
            approval_entered.set()
            assert release_approval.wait(5)
            return {"approved": True}, False
        finally:
            approval_guard.release()

    runner = turn.TurnRunner(rt, emit, ask, streaming=False)
    results = []
    worker = threading.Thread(target=lambda: results.append(runner.run("并发审批")), daemon=True)
    worker.start()
    try:
        assert event_entered.wait(10)
        release_event.set()
        assert approval_entered.wait(10)
        release_approval.set()
    finally:
        release_event.set()
        release_approval.set()
        worker.join(10)
    assert not worker.is_alive()
    assert len(results) == 1 and results[0].error is None
    assert {value["id"] for value in asked} == {f"child-{index}" for index in range(8)}
    assert {
        event.text for event in events if isinstance(event, turn.Status) and event.text.startswith("子任务状态")
    } == {
        f"子任务状态 {index}" for index in range(8)
    }
    messages = [message for message in rt.messages() if isinstance(message, ToolMessage)]
    assert [message.tool_call_id for message in messages] == [f"c{index}" for index in range(8)]
    assert all(message.content == "已允许" for message in messages)
    assert events[-1] is results[0] and rt.tool_ctx.turn_bridge is None


def test_cancelling_child_approval_denies_waiting_requests_without_saving_allow(rt, model):
    barrier = threading.Barrier(8)
    decisions = []

    @tool
    def child_step(index: int) -> ToolResult:
        """取消后所有待审批请求都停止。"""
        barrier.wait(5)
        decision, always = rt.tool_ctx.turn_bridge.request_approval(child_approval(index))
        decisions.append((decision, always))
        return ToolResult("已拒绝", is_error=not decision["approved"])

    set_meta(child_step, read_only=True)
    rt.tools.append(child_step)
    rt.switch_model(rt.model_name)
    model.script = [tool_calls(*(("child_step", {"index": i}, f"c{i}") for i in range(8))), "不应执行"]
    asked, holder = [], {}

    def ask(value):
        asked.append(value)
        holder["runner"].cancel()
        return {"approved": True}, True

    end, _, _ = run(rt, ask=ask, setup=lambda runner: holder.setdefault("runner", runner))
    assert end.interrupted and end.error is None and len(asked) == 1
    assert decisions == [({"approved": False}, False)] * 8
    assert "write_file" not in rt.approval.session_allowed
    assert rt.tool_ctx.turn_bridge is None
    assert len([message for message in rt.messages() if isinstance(message, ToolMessage)]) == 8


def test_cancel_during_retry_wait_exits_immediately(rt, model):
    """模型请求触发 Retry-After 退避等待时，TurnRunner.cancel() 应立即唤醒并返回 interrupted=True。"""
    import time

    class RateLimitError(Exception):
        def __init__(self):
            super().__init__("rate limited")
            self.status_code = 429
            self.headers = {"Retry-After": "30"}

    model.script = [RateLimitError(), "不应到达"]
    events: list = []
    holder: dict[str, turn.TurnRunner] = {}

    def on_event(ev):
        events.append(ev)
        if isinstance(ev, turn.Retry):
            threading.Thread(target=holder["runner"].cancel, daemon=True).start()

    runner = turn.TurnRunner(rt, on_event, lambda v: ({"approved": True}, False), streaming=False)
    holder["runner"] = runner
    started = time.monotonic()
    end = runner.run("你好")
    elapsed = time.monotonic() - started

    assert end.interrupted is True
    assert end.error is None
    assert elapsed < 2.0
    assert len(model.calls) == 1
    assert any(isinstance(ev, turn.Retry) and ev.delay == 30.0 for ev in events)
