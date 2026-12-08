"""连续只读调用并行、串行屏障、调用上下文与结果顺序。"""
from __future__ import annotations

import dataclasses
import threading
from contextvars import ContextVar

from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.config import get_config, get_stream_writer

from mimir.graph import _group_tool_calls
from mimir.tools._common import ToolResult, current_tool_call_id, set_meta
from mimir.tools.context import ToolContext
from mimir.tools.shell import build_shell_tools
from mimir.tools.web import FetchResult, build_web_tools
from tests.fakes import ScriptedChatModel, run_config, tool_calls
from tests.unit.test_tools_background import wait_finished
from tests.unit.test_tools_shell import _default_test_shell, _py_exec


def test_grouping_preserves_serial_barriers():
    @tool
    def probe() -> str:
        """供分组使用的工具。"""
        return "ok"

    tools = {
        name: probe.model_copy(update={"name": name, "metadata": metadata})
        for name, metadata in (
            ("read", {"read_only": True}),
            ("write", {"read_only": False}),
            ("undeclared", None),
            ("shell_output", {"read_only": True}),
        )
    }
    names = ["read", "read", "write", "read", "shell_output", "read", "undeclared", "unknown", "read"]
    calls = [{"name": name, "args": {}, "id": str(i)} for i, name in enumerate(names)]
    groups = _group_tool_calls(calls, tools)
    assert [[call["id"] for call in group] for group in groups] == [
        ["0", "1"], ["2"], ["3"], ["4"], ["5"], ["6"], ["7"], ["8"],
    ]
    assert _group_tool_calls([], tools) == []


def test_grouping_supports_dynamic_read_only_when():
    @tool
    def dynamic(mode: str) -> str:
        """按参数动态区分只读和可写。"""
        return mode

    def predicate(args: dict) -> bool:
        if args.get("mode") == "boom":
            raise RuntimeError("判定出错时按非只读串行")
        return args.get("mode") == "ro"

    set_meta(dynamic, read_only=False, read_only_when=predicate)

    @tool
    def reader() -> str:
        """静态只读工具。"""
        return "ok"

    set_meta(reader, read_only=True)
    tools = {"dynamic": dynamic, "reader": reader}
    calls = [
        {"name": "reader", "args": {}, "id": "0"},
        {"name": "dynamic", "args": {"mode": "ro"}, "id": "1"},
        {"name": "dynamic", "args": {"mode": "rw"}, "id": "2"},
        {"name": "dynamic", "args": {"mode": "ro"}, "id": "3"},
        {"name": "dynamic", "args": {"mode": "boom"}, "id": "4"},
        {"name": "reader", "args": {}, "id": "5"},
    ]
    groups = _group_tool_calls(calls, tools)
    assert [[call["id"] for call in group] for group in groups] == [
        ["0", "1"], ["2"], ["3"], ["4"], ["5"],
    ]


def test_parallel_reads_wait_for_write_barrier(make_graph):
    barriers = [threading.Barrier(2), threading.Barrier(2)]
    lock = threading.Lock()
    finished = []
    phase = 0

    @tool
    def read(index: int) -> str:
        """同步读取当前阶段。"""
        assert phase == index // 2
        barriers[index // 2].wait(5)
        with lock:
            finished.append(f"read-{index}")
        return f"read-{index}"

    @tool
    def write() -> str:
        """在两组读取之间修改状态。"""
        nonlocal phase
        assert set(finished) == {"read-0", "read-1"}
        finished.append("write")
        phase = 1
        return "written"

    set_meta(read, read_only=True)
    set_meta(write, read_only=False)
    calls = tool_calls(
        ("read", {"index": 0}, "r0"), ("read", {"index": 1}, "r1"), ("write", {}, "w"),
        ("read", {"index": 2}, "r2"), ("read", {"index": 3}, "r3"),
    )
    graph = make_graph(ScriptedChatModel(script=[calls, "完成"]), tools=[read, write])
    out = graph.invoke({"messages": [HumanMessage("分组执行")]}, run_config())
    results = [m for m in out["messages"] if isinstance(m, ToolMessage)]
    assert [m.tool_call_id for m in results] == ["r0", "r1", "w", "r2", "r3"]
    assert all(m.status == "success" for m in results)
    assert finished[2] == "write"
    assert set(finished[3:]) == {"read-2", "read-3"}


def test_parallel_reads_use_at_most_eight_workers(make_graph):
    barrier = threading.Barrier(8)
    lock = threading.Lock()
    active = peak = 0

    @tool
    def read(index: int) -> str:
        """八个读取同时到达后继续。"""
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        try:
            barrier.wait(5)
            return str(index)
        finally:
            with lock:
                active -= 1

    set_meta(read, read_only=True)
    calls = tool_calls(*(("read", {"index": i}, f"r{i}") for i in range(24)))
    graph = make_graph(ScriptedChatModel(script=[calls, "完成"]), tools=[read])
    out = graph.invoke({"messages": [HumanMessage("并行读取")]}, run_config())
    results = [m for m in out["messages"] if isinstance(m, ToolMessage)]
    assert peak == 8 and active == 0
    assert [m.content for m in results] == [str(i) for i in range(24)]
    assert all(m.status == "success" for m in results)


def test_parallel_context_stream_and_state_follow_call_order(make_graph):
    tag = ContextVar("parallel-test-tag", default="outside")
    barrier = threading.Barrier(2)
    second_done = threading.Event()
    finished = []

    @tool
    def read(index: int) -> ToolResult:
        """继承调用上下文，并返回状态更新与流事件。"""
        assert tag.get() == "parent"
        tag.set(f"local-{index}")
        assert get_config()["configurable"]["thread_id"] == "parallel-context"
        barrier.wait(5)
        assert tag.get() == f"local-{index}"
        call_id = current_tool_call_id.get()
        get_stream_writer()({"type": "tool_output", "id": call_id, "text": f"live-{index}"})
        if index == 0:
            assert second_done.wait(5)
        finished.append(index)
        if index == 1:
            second_done.set()
        return ToolResult(call_id, state_update={"summary": f"summary-{index}"})

    set_meta(read, read_only=True)
    calls = tool_calls(("read", {"index": 0}, "first"), ("read", {"index": 1}, "second"))
    graph = make_graph(ScriptedChatModel(script=[calls, "完成"]), tools=[read])
    cfg = run_config("parallel-context")
    token = tag.set("parent")
    try:
        events = list(graph.stream({"messages": [HumanMessage("读取")]}, cfg, stream_mode=["updates", "custom"]))
        assert tag.get() == "parent"
    finally:
        tag.reset(token)
    assert finished == [1, 0]
    live = [value for mode, value in events if mode == "custom"]
    assert {(v["id"], v["text"]) for v in live} == {("first", "live-0"), ("second", "live-1")}
    saved = graph.get_state(cfg).values
    assert saved["summary"] == "summary-1"
    results = [m for m in saved["messages"] if isinstance(m, ToolMessage)]
    assert [(m.tool_call_id, m.content, m.status) for m in results] == [
        ("first", "first", "success"), ("second", "second", "success"),
    ]


def test_parallel_exception_does_not_cancel_other_reads(make_graph):
    barrier = threading.Barrier(2)

    @tool
    def read(fail: bool) -> str:
        """一个读取失败，另一个仍成功。"""
        barrier.wait(5)
        if fail:
            raise ValueError("读取失败")
        return "读取成功"

    set_meta(read, read_only=True)
    calls = tool_calls(("read", {"fail": True}, "bad"), ("read", {"fail": False}, "ok"))
    model = ScriptedChatModel(script=[calls, "完成"])
    out = make_graph(model, tools=[read]).invoke({"messages": [HumanMessage("读取")]}, run_config())
    results = [m for m in out["messages"] if isinstance(m, ToolMessage)]
    assert [(m.tool_call_id, m.status) for m in results] == [("bad", "error"), ("ok", "success")]
    assert results[1].content == "读取成功"
    assert out["messages"][-1].content == "完成"


def test_web_fetches_run_in_parallel_and_keep_result_order(make_graph, tools_config, monkeypatch):
    barrier = threading.Barrier(2)
    second_done = threading.Event()
    finished = []

    def fetch(url, **kwargs):
        barrier.wait(5)
        if url.endswith("/first"):
            assert second_done.wait(5)
        finished.append(url)
        if url.endswith("/second"):
            second_done.set()
        return FetchResult(url, content_type="text/plain", text=url.rsplit("/", 1)[1])

    monkeypatch.setattr("mimir.tools.web.fetch_url", fetch)
    urls = ["https://example.com/first", "https://example.com/second"]
    calls = tool_calls(*(("web_fetch", {"url": url}, str(i)) for i, url in enumerate(urls)))
    graph = make_graph(ScriptedChatModel(script=[calls, "完成"]), tools=build_web_tools(tools_config))
    final = graph.invoke({"messages": [HumanMessage("读取两份文档")]}, run_config())
    messages = [m for m in final["messages"] if isinstance(m, ToolMessage)]
    assert finished == urls[::-1]
    assert [m.tool_call_id for m in messages] == ["0", "1"]
    assert all(m.status == "success" and url in m.content for m, url in zip(messages, urls, strict=True))


def test_web_cancellation_skips_requests_not_started(make_graph, tools_config, monkeypatch):
    ctx = ToolContext()
    barrier = threading.Barrier(8)
    requested = []

    def fetch(url, **kwargs):
        requested.append(url)
        barrier.wait(5)
        if url.endswith("/0"):
            ctx.cancel_event.set()
        assert ctx.cancel_event.wait(5)
        return FetchResult(url, content_type="text/plain", text="已读取")

    monkeypatch.setattr("mimir.tools.web.fetch_url", fetch)
    urls = [f"https://example.com/{i}" for i in range(10)]
    calls = tool_calls(*(("web_fetch", {"url": url}, str(i)) for i, url in enumerate(urls)))
    graph = make_graph(ScriptedChatModel(script=[calls]), tools=build_web_tools(tools_config, ctx),
                       cancel_event=ctx.cancel_event)
    final = graph.invoke({"messages": [HumanMessage("抓取时中断")]}, run_config())
    messages = [m for m in final["messages"] if isinstance(m, ToolMessage)]
    assert set(requested) == set(urls[:8])
    assert [m.tool_call_id for m in messages] == [str(i) for i in range(10)]
    assert all(m.status == "success" for m in messages[:8])
    assert all(m.status == "error" and "中断" in m.content for m in messages[8:])


def test_consecutive_shell_output_consumes_log_in_call_order(make_graph, tools_config, tmp_path):
    cfg = dataclasses.replace(tools_config, shell_executable=_default_test_shell(), shell_output_dir=tmp_path / "logs")
    ctx = ToolContext(session_id="parallel-logs")
    tools = build_shell_tools(cfg, ctx)
    run_shell = next(t for t in tools if t.name == "run_shell")
    try:
        run_shell.invoke({
            "command": _py_exec(ctx.shell_spec.kind, "print('ORDERED_BACKGROUND_LOG')"),
            "run_in_background": True,
        })
        wait_finished(ctx, "bg-1")
        calls = tool_calls(
            ("shell_output", {"task_id": "bg-1"}, "first"), ("shell_output", {"task_id": "bg-1"}, "second"),
        )
        graph = make_graph(ScriptedChatModel(script=[calls, "完成"]), tools=tools)
        out = graph.invoke({"messages": [HumanMessage("读取日志")]}, run_config())
        results = [m for m in out["messages"] if isinstance(m, ToolMessage)]
        assert "ORDERED_BACKGROUND_LOG" in results[0].content
        assert "ORDERED_BACKGROUND_LOG" not in results[1].content
        assert "暂无新增输出" in results[1].content
        assert all(m.status == "success" for m in results)
    finally:
        ctx.background.close()
