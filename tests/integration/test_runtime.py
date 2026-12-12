"""AgentRuntime：组装、中断修复、切换模型、MIMIR.md 变化检测。create_llm 替换为假模型。"""
from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from mimir.agent import AgentRuntime
from mimir.config import ContextConfig, load_settings
from mimir.summary import SUMMARY_SYSTEM
from mimir.tools.web import FetchResult
from tests.fakes import ScriptedChatModel, tool_call
from tests.unit.test_shell_process import _pid_alive, _wait_pid_dead
from tests.unit.test_tools_shell import _py_exec

CONFIG = """
agent:
  default_model: m1
  system_prompt: "当前模型：{model}"
  project:
    git_status: false
models:
  m1: {provider: openai, model: model-one, api_key: x}
  m2: {provider: openai, model: model-two, api_key: x}
tools:
  require_approval: [write_file]
memory:
  db_path: data/sessions.db
  transcripts: {enabled: true, dir: data/transcripts}
cli:
  stream: false
logging:
  file: ""
"""


@pytest.fixture
def models():
    return {"m1": ScriptedChatModel(responder=lambda m: "来自 m1"),
            "m2": ScriptedChatModel(responder=lambda m: "来自 m2")}


@pytest.fixture
def rt(tmp_path, workspace, models, monkeypatch):
    monkeypatch.setattr("mimir.agent.create_llm", lambda mc, **kw: models[mc.name])
    cfg = tmp_path / "config.yaml"
    cfg.write_text(CONFIG, encoding="utf-8")
    runtime = AgentRuntime(load_settings(cfg, workspace=workspace))
    yield runtime
    runtime.close()


def turn(rt, text):
    rt.begin_turn()
    rt.graph.invoke({"messages": [HumanMessage(text)]}, rt.run_config())
    rt.sync_transcript()
    return rt.finish_turn()


def test_basic_turn(rt, models):
    turn(rt, "你好")
    assert [m.content for m in rt.messages()] == ["你好", "来自 m1"]
    assert models["m1"].calls[0][0].content == "当前模型：m1（model-one）"
    assert rt.transcript.path(rt.thread_id).is_file()


def test_switch_model_keeps_history(rt, models):
    turn(rt, "第一轮")
    background = rt.tool_ctx.background
    rt.switch_model("m2")
    assert rt.tool_ctx.background is background
    turn(rt, "第二轮")
    assert [m.content for m in rt.messages()] == ["第一轮", "来自 m1", "第二轮", "来自 m2"]
    sent = models["m2"].calls[0]
    assert sent[0].content == "当前模型：m2（model-two）"  # 切换模型后重新渲染系统提示词
    assert [m.content for m in sent[1:]] == ["第一轮", "来自 m1", "第二轮"]


def test_system_prompt_stable_within_session(rt, models):
    turn(rt, "一")
    turn(rt, "二")
    assert models["m1"].calls[0][0].content == models["m1"].calls[1][0].content


def test_web_policy_is_registered_and_cache_survives_session_and_model_changes(rt, monkeypatch):
    requested = []

    def fetch(url, **kwargs):
        requested.append(url)
        return FetchResult(url, content_type="text/html", text="<h1>文档</h1>")

    monkeypatch.setattr("mimir.tools.web.fetch_url", fetch)
    tool = next(t for t in rt.tools if t.name == "web_fetch")
    original_schema = tool.args
    original_description = tool.description
    url = "https://example.com/doc"
    first = tool.invoke({"url": url})
    original_session = rt.thread_id
    rt.new_session()
    assert tool.invoke({"url": url}).text == first.text
    rt.resume_session(original_session)
    assert tool.invoke({"url": url}).text == first.text
    rt.switch_model("m2")
    assert tool.invoke({"url": url}).text == first.text and requested == [url]
    assert tool.args == original_schema and tool.description == original_description
    assert not rt.approval.requires("web_fetch")
    assert not rt.approval.needs("web_fetch", {"url": url})
    assert rt.approval.needs("web_fetch", {"url": url + "?" + "q" * 501})
    reopened = AgentRuntime(rt.settings)
    try:
        assert reopened.tool_ctx.web_cache.get(url) is None
    finally:
        reopened.close()


def test_unknown_model(rt):
    with pytest.raises(Exception, match="未知模型"):
        rt.switch_model("m9")
    assert rt.model_name == "m1"


def test_repair_dangling_tool_calls(rt, models):
    assert rt.repair_dangling_tool_calls() == 0
    rt.graph.update_state(rt.run_config(), {"messages": [HumanMessage("写文件"), tool_call("write_file", {}, "c1")]},
                          as_node="agent")
    assert rt.repair_dangling_tool_calls() == 1
    last = rt.messages()[-1]
    assert isinstance(last, ToolMessage) and last.tool_call_id == "c1" and last.status == "error"
    assert rt.repair_dangling_tool_calls() == 0

    turn(rt, "算了")  # 修复后下一轮请求格式合法：每个工具调用都有结果
    sent = models["m1"].calls[-1]
    assert isinstance(sent[2], AIMessage) and isinstance(sent[3], ToolMessage)


def test_repair_dangling_invalid_tool_calls(rt, models):
    bad_ai = AIMessage(
        content="",
        tool_calls=[{"name": "write_file", "args": {}, "id": "c1", "type": "tool_call"}],
        invalid_tool_calls=[
            {"name": "edit_file", "args": "{bad", "id": "c2", "error": "Expecting property name",
             "type": "invalid_tool_call"},
            # 与有效调用重复的 id 应被去重跳过
            {"name": "write_file", "args": "{dup", "id": "c1", "error": "dup", "type": "invalid_tool_call"},
        ],
    )
    rt.graph.update_state(rt.run_config(), {"messages": [HumanMessage("改代码"), bad_ai]}, as_node="agent")
    assert rt.repair_dangling_tool_calls() == 2
    msgs = rt.messages()
    repaired = [m for m in msgs[-2:] if isinstance(m, ToolMessage)]
    assert [m.tool_call_id for m in repaired] == ["c1", "c2"]
    assert all(m.status == "error" for m in repaired)
    assert "JSON 解析失败" in repaired[1].content
    assert rt.repair_dangling_tool_calls() == 0


def test_invalid_tool_calls_routed_to_error_and_recovered(rt, models):
    """仅有 invalid_tool_calls 时也进入 tools 节点生成错误 ToolMessage，让模型在下一轮自行修正。"""
    bad_only = AIMessage(
        content="",
        invalid_tool_calls=[
            {"name": "read_file", "args": '{"path": ', "id": "bad-1", "error": "JSONDecodeError",
             "type": "invalid_tool_call"},
        ],
    )
    models["m1"].script = [bad_only, "已修正参数并完成"]
    turn(rt, "读文件")
    msgs = rt.messages()
    tool_msgs = [m for m in msgs if isinstance(m, ToolMessage)]
    assert len(tool_msgs) == 1
    assert tool_msgs[0].tool_call_id == "bad-1"
    assert tool_msgs[0].status == "error"
    assert "JSON 解析失败" in tool_msgs[0].content
    assert msgs[-1].content == "已修正参数并完成"
    assert len(models["m1"].calls) == 2


def test_mixed_valid_and_invalid_tool_calls(rt, models, workspace):
    """同一回复同时包含有效 tool_calls 和 invalid_tool_calls 时，有效调用正常执行且不漏配对。"""
    (workspace / "hello.txt").write_text("hi\n", encoding="utf-8")
    mixed = AIMessage(
        content="",
        tool_calls=[{"name": "read_file", "args": {"path": "hello.txt"}, "id": "ok-1", "type": "tool_call"}],
        invalid_tool_calls=[
            {"name": "write_file", "args": "{broken", "id": "bad-2", "error": "Invalid JSON",
             "type": "invalid_tool_call"},
        ],
    )
    models["m1"].script = [mixed, "处理完毕"]
    turn(rt, "先读再写")
    tool_msgs = [m for m in rt.messages() if isinstance(m, ToolMessage)]
    assert [m.tool_call_id for m in tool_msgs] == ["ok-1", "bad-2"]
    assert tool_msgs[0].status == "success" and "hi" in tool_msgs[0].content
    assert tool_msgs[1].status == "error" and "write_file" in tool_msgs[1].content
    assert rt.messages()[-1].content == "处理完毕"


def test_new_session(rt):
    turn(rt, "旧会话")
    old = rt.thread_id
    assert rt.tool_ctx.session_id == old
    new_id = rt.new_session()
    assert new_id != old
    assert rt.tool_ctx.session_id == new_id
    assert rt.messages() == []
    rt.resume_session(old)
    assert rt.tool_ctx.session_id == old


def test_todos_follow_session_model_and_runtime_restart(rt, models):
    assert rt.todos() == []
    turn(rt, "已有会话")
    assert "todos" not in rt.state().values and rt.todos() == []

    first = [{"content": "读取代码", "status": "completed"}, {"content": "修改", "status": "in_progress"}]
    models["m1"].script = [tool_call("todo_write", {"todos": first}), "已记录"]
    turn(rt, "安排任务")
    original_session = rt.thread_id
    assert rt.todos() == first

    rt.switch_model("m2")
    assert rt.todos() == first
    updated = [{"content": "验证修改", "status": "pending"}]
    models["m2"].script = [tool_call("todo_write", {"todos": updated}), "已更新"]
    turn(rt, "继续任务")
    assert rt.todos() == updated

    other_session = rt.new_session()
    assert rt.todos() == []
    other = [{"content": "另一个任务", "status": "pending"}]
    models["m2"].script = [tool_call("todo_write", {"todos": other}), "已记录"]
    turn(rt, "另一项任务")
    assert rt.todos() == other
    rt.resume_session(original_session)
    assert rt.todos() == updated
    rt.resume_session(other_session)
    assert rt.todos() == other
    models["m2"].script = [tool_call("todo_write", {"todos": []}), "已清空"]
    turn(rt, "清空任务")
    assert rt.todos() == []

    reopened = AgentRuntime(rt.settings)
    try:
        reopened.resume_session(original_session)
        assert reopened.todos() == updated
        reopened.resume_session(other_session)
        assert reopened.todos() == []
    finally:
        reopened.close()


@pytest.mark.parametrize("operation", ["new", "resume"])
def test_session_switch_keeps_background_and_resets_file_and_shell(rt, workspace, tmp_path, operation):
    turn(rt, "原会话")
    original_id = rt.thread_id
    rt.new_session()
    background = rt.tool_ctx.background
    assert background is not None
    assert background.max_background == 4

    path = workspace / "read.txt"
    path.write_text("hello", encoding="utf-8")
    read = next(t for t in rt.tools if t.name == "read_file")
    read.invoke({"path": "read.txt"})
    assert rt.tool_ctx.files.is_tracked(path.resolve())
    sub = workspace / "sub"
    sub.mkdir()
    cwd_file = tmp_path / "cwd.txt"
    cwd_file.write_text(str(sub), encoding="utf-8")
    rt.tool_ctx.shell.update_from_file(cwd_file)
    assert not rt.tool_ctx.shell.is_at_root

    if operation == "new":
        rt.new_session()
    else:
        rt.resume_session(original_id)
    assert rt.tool_ctx.background is background
    assert not rt.tool_ctx.files.is_tracked(path.resolve())
    assert rt.tool_ctx.shell.is_at_root


def start_background(rt):
    run = next(t for t in rt.tools if t.name == "run_shell")
    command = _py_exec(rt.tool_ctx.shell_spec.kind, "import time; time.sleep(60)")
    run.invoke({"command": command, "run_in_background": True})
    return rt.tool_ctx.background.list_tasks()[-1]


def test_running_background_survives_session_and_model_changes_and_closes(rt):
    original_id = rt.thread_id
    first = start_background(rt)
    assert _pid_alive(first.pid)
    rt.new_session()
    rt.resume_session(original_id)
    rt.switch_model("m2")
    assert rt.tool_ctx.background.running_count() == 1
    assert _pid_alive(first.pid)
    second = start_background(rt)
    assert second.task_id == "bg-2"
    rt.close()
    rt.close()
    assert rt.tool_ctx.background.running_count() == 0
    assert _wait_pid_dead(first.pid) and _wait_pid_dead(second.pid)
    first.log_path.unlink()  # Windows 下同时确认日志文件句柄已释放


def test_background_cleanup_registered_for_exit(rt, monkeypatch):
    registered, removed = [], []
    with monkeypatch.context() as patch:
        patch.setattr("mimir.agent.atexit.register", registered.append)
        patch.setattr("mimir.agent.atexit.unregister", removed.append)
        runtime = AgentRuntime(rt.settings)
        try:
            assert runtime._close_background in registered
            info = start_background(runtime)
            registered[0]()
            assert runtime.tool_ctx.background.running_count() == 0
            assert _wait_pid_dead(info.pid)
        finally:
            runtime.close()
        assert runtime._close_background in removed


def test_tool_context_reset_resets_shell_and_tools_node_sets_call_id(make_graph):
    from langchain_core.tools import tool as lc_tool

    from mimir.tools._common import current_tool_call_id
    from mimir.tools.context import ToolContext

    class DummyShell:
        def __init__(self):
            self.resets = 0

        def reset(self):
            self.resets += 1

    ctx = ToolContext(shell=DummyShell())
    ctx.reset_session()
    assert ctx.shell.resets == 1

    seen = []

    @lc_tool
    def echo_id() -> str:
        """返回当前工具调用 ID。"""
        cid = current_tool_call_id.get()
        seen.append(cid)
        return cid

    model = ScriptedChatModel(script=[tool_call("echo_id", {}, "call-xyz"), AIMessage("done")])
    g = make_graph(model, tools=[echo_id])
    g.invoke({"messages": [HumanMessage("go")]}, {"configurable": {"thread_id": "t1"}})
    assert seen == ["call-xyz"]
    assert current_tool_call_id.get() == ""


def test_check_project_update(rt, workspace):
    mimir_md = workspace / "MIMIR.md"
    mimir_md.write_text("规则 v1", encoding="utf-8")
    rt.new_session()
    assert rt.project_info().project_text == "规则 v1"
    assert rt.check_project_update() is None

    mimir_md.write_text("规则 v2", encoding="utf-8")
    assert rt.check_project_update() == {"file": "MIMIR.md", "text": "规则 v2", "truncated": False}
    assert rt.project_info().project_text == "规则 v1"  # 会话开始时的快照不变

    mimir_md.unlink()
    assert rt.check_project_update()["text"] == ""


def test_usage_recorded(rt, models):
    models["m1"].responder = lambda m: AIMessage("好", usage_metadata={
        "input_tokens": 10, "output_tokens": 2, "total_tokens": 12})
    u = turn(rt, "你好")
    assert (u.input, u.output, u.calls) == (10, 2, 1)
    assert rt.session_usage().input == 10
    rows = rt.usage.by_model(thread_id=rt.thread_id)
    assert rows[0].profile == "m1" and rows[0].usage.calls == 1


def test_extra_usage_from_workers_is_counted_without_entering_main_history(rt, models):
    assert rt.usage.lock is rt.store.lock is rt.store.checkpointer.lock
    models["m1"].responder = lambda msgs: AIMessage("主回复", usage_metadata={
        "input_tokens": 10, "output_tokens": 2, "total_tokens": 12,
    })
    rt.record_extra_call(AIMessage("上一轮用量", usage_metadata={
        "input_tokens": 999, "output_tokens": 1, "total_tokens": 1000,
    }))
    rt.begin_turn()
    rt.graph.invoke({"messages": [HumanMessage("主任务")]}, rt.run_config())
    workers, calls_per_worker = 8, 3
    barrier = threading.Barrier(workers)

    def record(index):
        barrier.wait(10)
        for step in range(calls_per_worker):
            rt.record_extra_call(AIMessage(
                "子回复", id=f"sub-{index}-{step}",
                response_metadata={"agent_profile": "explore", "model_name": "fast"},
                usage_metadata={"input_tokens": 100, "output_tokens": 20, "total_tokens": 120},
            ))

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(record, range(workers)))
    total = rt.finish_turn()
    assert (total.calls, total.input, total.output) == (25, 2410, 482)
    assert [msg.content for msg in rt.messages()] == ["主任务", "主回复"]
    assert rt.session_usage().input == 10
    rows = {row.profile: row for row in rt.usage.by_model(thread_id=rt.thread_id)}
    assert rows["m1"].usage.calls == 1
    assert rows["explore"].model == "fast" and rows["explore"].usage.calls == 24

    rt.switch_model("m2")
    models["m2"].responder = models["m1"].responder
    next_turn = turn(rt, "继续")
    assert (next_turn.calls, next_turn.input, next_turn.output) == (1, 10, 2)


def test_summary_callback_records_usage_after_model_switch(rt, models):
    rt.settings.agent.context = ContextConfig(
        window=4000, high=0.5, low=0.25, output_reserve=0, clear_keep_turns=0, summary_chars=200,
    )
    rt.tools = []

    def respond(messages):
        summary = messages[0].content == SUMMARY_SYSTEM
        return AIMessage("对话摘要" if summary else "字" * 300, usage_metadata={
            "input_tokens": 100 if summary else 10,
            "output_tokens": 20 if summary else 2,
            "total_tokens": 120 if summary else 12,
        })

    models["m2"].responder = respond
    rt.switch_model("m2")
    turns = [turn(rt, f"第 {index} 轮" + "字" * 300) for index in range(4)]
    assert [usage.calls for usage in turns] == [1, 1, 1, 2]
    assert (turns[-1].input, turns[-1].output) == (110, 22)
    assert rt.context_info()[0] == "对话摘要"
    assert len(rt.messages()) == 8
    recorded = rt.usage.by_model(thread_id=rt.thread_id)[0].usage
    assert (recorded.calls, recorded.input, recorded.output) == (5, 140, 28)
