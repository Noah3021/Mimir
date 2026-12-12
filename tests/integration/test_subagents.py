"""子智能体执行器与 subagent 工具集成测试：并发、隔离、审批、中断、续聊、步数上限与用量。"""
from __future__ import annotations

import re
import threading
import time

from langchain_core.messages import AIMessage, ToolMessage

from mimir import turn
from mimir.agent import AgentRuntime
from mimir.config import ModelConfig, load_settings
from tests.fakes import ScriptedChatModel, tool_call, tool_calls

CONFIG = """
agent:
  default_model: main-model
  system_prompt: "当前模型：{model}"
  project:
    git_status: false
  subagents:
    max_steps: 12
    models:
      explore: fast-model
models:
  main-model: {provider: openai, model: gpt-main, api_key: x}
  fast-model: {provider: openai, model: gpt-fast, api_key: x}
tools:
  require_approval: [write_file, edit_file, run_shell]
  max_output_chars: 4000
memory:
  db_path: data/sessions.db
  transcripts: {enabled: true, dir: data/transcripts}
cli:
  stream: false
logging:
  file: ""
"""


def _extract_agent_id(text: str) -> str:
    match = re.search(r"agent_id:\s*([a-f0-9]+)", text)
    assert match, f"返回中未找到 agent_id：{text!r}"
    return match.group(1)


def _make_runtime(tmp_path, workspace, monkeypatch, llm_factory, config_text: str = CONFIG) -> AgentRuntime:
    monkeypatch.setattr("mimir.agent.create_llm", llm_factory)
    cfg = tmp_path / "config.yaml"
    cfg.write_text(config_text, encoding="utf-8")
    return AgentRuntime(load_settings(cfg, workspace=workspace))


def test_subagent_tool_registered_and_respects_disabled(tmp_path, workspace, monkeypatch):
    main_llm = ScriptedChatModel(responder=lambda msgs: "ok")
    rt = _make_runtime(tmp_path, workspace, monkeypatch, lambda mc, **kw: main_llm)
    try:
        sub_tool = next(t for t in rt.tools if t.name == "subagent")
        assert "explore（只读）" in sub_tool.description
        assert "plan（只读）" in sub_tool.description
        assert "general（可写）" in sub_tool.description
        assert callable((sub_tool.metadata or {}).get("read_only_when"))
        assert rt.subagents.is_call_read_only({"agent": "explore"}) is True
        assert rt.subagents.is_call_read_only({"agent": "plan"}) is True
        assert rt.subagents.is_call_read_only({"agent": "general"}) is False
        assert rt.subagents.is_call_read_only({"agent": "missing"}) is False
    finally:
        rt.close()

    disabled_cfg = CONFIG.replace("require_approval: [write_file, edit_file, run_shell]",
                                  "disabled: [subagent]\n  require_approval: [write_file]")
    cfg2 = tmp_path / "config_disabled.yaml"
    cfg2.write_text(disabled_cfg, encoding="utf-8")
    rt_disabled = AgentRuntime(load_settings(cfg2, workspace=workspace))
    try:
        assert all(t.name != "subagent" for t in rt_disabled.tools)
    finally:
        rt_disabled.close()


def test_parallel_explore_subagents_and_usage_isolation(tmp_path, workspace, monkeypatch):
    """多个连续 explore 子智能体真正并行执行、结果保序，用量汇总且不污染主会话与 /sessions。"""
    (workspace / "a.txt").write_text("alpha", encoding="utf-8")
    (workspace / "b.txt").write_text("beta", encoding="utf-8")
    (workspace / "c.txt").write_text("gamma", encoding="utf-8")

    barrier = threading.Barrier(3)
    entered: list[str] = []
    lock = threading.Lock()

    main_llm = ScriptedChatModel(script=[
        tool_calls(
            ("subagent", {"agent": "explore", "prompt": "查 a.txt", "description": "调研模块A"}, "sub-1"),
            ("subagent", {"agent": "explore", "prompt": "查 b.txt", "description": "调研模块B"}, "sub-2"),
            ("subagent", {"agent": "explore", "prompt": "查 c.txt", "description": "调研模块C"}, "sub-3"),
        ),
        AIMessage("主汇总完成", usage_metadata={"input_tokens": 50, "output_tokens": 10, "total_tokens": 60}),
    ])
    main_llm.script[0].usage_metadata = {"input_tokens": 40, "output_tokens": 20, "total_tokens": 60}

    def create_llm(mc, **kw):
        if mc.name == "main-model":
            return main_llm

        def respond(msgs):
            if len(msgs) == 2:
                text = msgs[-1].content
                filename = "a.txt" if "a.txt" in text else ("b.txt" if "b.txt" in text else "c.txt")
                with lock:
                    entered.append(filename)
                barrier.wait(5)
                return AIMessage(
                    "",
                    tool_calls=[{
                        "name": "read_file", "args": {"path": filename},
                        "id": f"r-{filename}", "type": "tool_call",
                    }],
                    usage_metadata={"input_tokens": 100, "output_tokens": 15, "total_tokens": 115},
                )
            content = msgs[-1].content
            return AIMessage(
                f"结论：{content.strip()}",
                usage_metadata={"input_tokens": 120, "output_tokens": 25, "total_tokens": 145},
            )

        return ScriptedChatModel(responder=respond)

    rt = _make_runtime(tmp_path, workspace, monkeypatch, create_llm)
    events: list = []
    try:
        runner = turn.TurnRunner(rt, events.append, lambda v: ({"approved": True}, False), streaming=False)
        end = runner.run("并行调研三个文件")
        assert end.error is None and not end.interrupted
        assert len(entered) == 3

        tool_msgs = [m for m in rt.messages() if isinstance(m, ToolMessage)]
        assert [m.tool_call_id for m in tool_msgs] == ["sub-1", "sub-2", "sub-3"]
        assert "alpha" in tool_msgs[0].content
        assert "beta" in tool_msgs[1].content
        assert "gamma" in tool_msgs[2].content

        # 主会话列表与主会话消息不被子智能体污染
        sessions = rt.store.list(20)
        assert [s.thread_id for s in sessions] == [rt.thread_id]
        runs = rt.store.list_subagent_runs(rt.thread_id)
        assert len(runs) == 3
        assert all(r.status == "completed" and r.model == "fast-model" and r.steps == 1 for r in runs)

        # 子 JSONL 落在独立目录，不混入主 JSONL
        for run in runs:
            sub_jsonl = rt.transcript.path(f"sub:{rt.thread_id}:{run.agent_id}")
            assert sub_jsonl.is_file()
        assert rt.transcript.path(rt.thread_id).is_file()

        # 用量统计：finish_turn 与 UsageStore 均含主 + 子且不重复计数；session_usage 只看主会话
        assert end.usage is not None
        assert end.usage.calls == 2 + 6
        assert end.usage.input == 90 + 3 * 220
        assert end.usage.output == 30 + 3 * 40
        assert rt.session_usage().calls == 2
        assert rt.session_usage().input == 90

        rows = {row.profile: row for row in rt.usage.by_model(thread_id=rt.thread_id)}
        assert rows["main-model"].usage.calls == 2
        assert rows["fast-model"].usage.calls == 6
        assert rows["fast-model"].usage.input == 660

        # SubagentProgress 事件完整覆盖启动与完成
        progress = [e for e in events if isinstance(e, turn.SubagentProgress)]
        assert len({p.agent_id for p in progress}) == 3
        assert len([p for p in progress if p.done and not p.error]) == 3
        completed = [p for p in progress if p.done]
        assert all((p.input_tokens, p.output_tokens) == (220, 40) and p.elapsed_ms >= 0 for p in completed)

        # /delete 级联清理子 checkpoint、subagent_runs 与子 JSONL
        parent_id = rt.thread_id
        rt.store.delete(parent_id)
        rt.transcript.delete(parent_id)
        assert rt.store.list_subagent_runs(parent_id) == []
        for run in runs:
            assert not rt.transcript.path(f"sub:{parent_id}:{run.agent_id}").exists()
    finally:
        rt.close()


def test_general_subagent_approval_isolated_from_parent_and_always_allow(tmp_path, workspace, monkeypatch):
    """可写子智能体通过审批锁复用主界面审批框，不触发父图 interrupt 重放，且始终允许生效。"""
    main_llm = ScriptedChatModel(script=[
        tool_call("subagent", {
            "agent": "general", "prompt": "写入两个文件", "description": "批量写文件",
        }, "sub-write"),
        "全部写入完成",
    ])
    sub_llm = ScriptedChatModel(script=[
        tool_call("write_file", {"path": "one.txt", "content": "1"}, "w1"),
        tool_call("write_file", {"path": "two.txt", "content": "2"}, "w2"),
        "已写入 one.txt 和 two.txt",
    ])

    def create_llm(mc, **kw):
        return main_llm if mc.name == "main-model" else sub_llm

    cfg_text = CONFIG.replace("explore: fast-model", "general: fast-model")
    rt = _make_runtime(tmp_path, workspace, monkeypatch, create_llm, config_text=cfg_text)
    approvals: list[dict] = []

    def ask(value: dict):
        approvals.append(value)
        return {"approved": True}, True  # 选“本次运行始终允许 write_file”

    try:
        runner = turn.TurnRunner(rt, lambda e: None, ask, streaming=False)
        end = runner.run("派 general 写两个文件")
        assert end.error is None and not end.interrupted
        assert (workspace / "one.txt").read_text(encoding="utf-8") == "1"
        assert (workspace / "two.txt").read_text(encoding="utf-8") == "2"

        # 第一次审批标注了子智能体来源，第二次同轮内因 always=True 直接放行不再弹窗
        assert len(approvals) == 1
        assert approvals[0]["tool"] == "write_file"
        assert approvals[0]["subagent"]["agent"] == "general"
        assert approvals[0]["subagent"]["description"] == "批量写文件"
        # 父图主模型只被调用两次（发起 subagent + 总结），未发生父图 interrupt 重放
        assert len(main_llm.calls) == 2
        # 本轮结束后写入主 ApprovalPolicy
        assert "write_file" in rt.approval.session_allowed
    finally:
        rt.close()


def test_subagent_isolated_file_tracker_and_resume_preserves_state(tmp_path, workspace, monkeypatch):
    """子智能体拥有独立 FileTracker，resume 保留上下文与已读记录；跨父会话或角色不匹配被拒。"""
    target = workspace / "demo.txt"
    target.write_text("hello world\n", encoding="utf-8")

    # 主会话先读 demo.txt，不影响子智能体的“先读后改”校验
    sub_scripts = [
        # 第 1 次：未读直接 edit 失败 -> 再 read -> 回复
        ScriptedChatModel(script=[
            tool_call("edit_file", {"path": "demo.txt", "old_text": "hello", "new_text": "hi"}, "e1"),
            tool_call("read_file", {"path": "demo.txt"}, "r1"),
            "已阅读 demo.txt",
        ]),
        # 第 2 次（resume）：无需重新 read 即可直接 edit 成功
        ScriptedChatModel(script=[
            tool_call("edit_file", {"path": "demo.txt", "old_text": "hello", "new_text": "hi"}, "e2"),
            "已修改为 hi world",
        ]),
    ]
    main_llm = ScriptedChatModel(responder=lambda msgs: "ok")
    idx = 0

    def create_llm(mc, **kw):
        nonlocal idx
        if mc.name == "main-model":
            return main_llm
        m = sub_scripts[idx]
        idx += 1
        return m

    cfg_text = CONFIG.replace("require_approval: [write_file, edit_file, run_shell]",
                              "require_approval: []")
    cfg_text = cfg_text.replace("explore: fast-model", "general: fast-model")
    rt = _make_runtime(tmp_path, workspace, monkeypatch, create_llm, config_text=cfg_text)
    try:
        read_tool = next(t for t in rt.tools if t.name == "read_file")
        read_tool.invoke({"path": "demo.txt"})
        assert rt.tool_ctx.files.is_tracked(target.resolve())

        sub_tool = next(t for t in rt.tools if t.name == "subagent")
        first = sub_tool.invoke({
            "agent": "general", "prompt": "先尝试改再读", "description": "初次调研",
        })
        assert isinstance(first, str)
        # 子智能体第一步 edit_file 应当因未读而被拒
        first_tool_msgs = [m for m in sub_scripts[0].calls[1] if isinstance(m, ToolMessage)]
        assert first_tool_msgs[0].status == "error"
        assert "read_file" in first_tool_msgs[0].content

        agent_id = _extract_agent_id(first)
        # resume 同一个 agent_id：FileTracker 保留，直接 edit 成功，且看到历史消息
        resumed = sub_tool.invoke({
            "agent": "general", "prompt": "把 hello 改成 hi", "description": "续聊修改", "resume": agent_id,
        })
        assert isinstance(resumed, str) and "hi world" in resumed
        assert target.read_text(encoding="utf-8") == "hi world\n"
        assert any("已阅读 demo.txt" in str(m.content) for m in sub_scripts[1].calls[0])

        # 角色不匹配被拒
        mismatch = sub_tool.invoke({
            "agent": "explore", "prompt": "继续", "description": "错角色", "resume": agent_id,
        })
        assert mismatch.is_error and "不匹配" in mismatch.text

        # 未知角色被拒
        unknown = sub_tool.invoke({
            "agent": "no-such-role", "prompt": "任务", "description": "未知",
        })
        assert unknown.is_error and "explore" in unknown.text

        # 切换主会话后伪造跨父会话 agent_id 被拒
        rt.new_session()
        cross = sub_tool.invoke({
            "agent": "general", "prompt": "窃取旧子会话", "description": "跨会话", "resume": agent_id,
        })
        assert cross.is_error and "找不到" in cross.text
    finally:
        rt.close()


def test_general_subagent_rejects_background_shell(tmp_path, workspace, monkeypatch):
    """子智能体内调用 run_shell(run_in_background=True) 直接被拒。"""
    main_llm = ScriptedChatModel(responder=lambda msgs: "ok")
    sub_llm = ScriptedChatModel(script=[
        tool_call("run_shell", {"command": "echo hi", "run_in_background": True}, "bg1"),
        "收到拒绝提示",
    ])
    cfg_text = CONFIG.replace("require_approval: [write_file, edit_file, run_shell]", "require_approval: []")
    cfg_text = cfg_text.replace("explore: fast-model", "general: fast-model")
    rt = _make_runtime(
        tmp_path, workspace, monkeypatch,
        lambda mc, **kw: main_llm if mc.name == "main-model" else sub_llm,
        config_text=cfg_text,
    )
    try:
        sub_tool = next(t for t in rt.tools if t.name == "subagent")
        out = sub_tool.invoke({"agent": "general", "prompt": "后台跑命令", "description": "测后台拒绝"})
        assert isinstance(out, str) and "收到拒绝提示" in out
        second_call_msgs = sub_llm.calls[1]
        tool_msg = next(m for m in second_call_msgs if isinstance(m, ToolMessage))
        assert tool_msg.status == "error"
        assert "不支持后台运行" in tool_msg.content
    finally:
        rt.close()


def test_subagent_max_steps_produces_summary_and_allows_resume(tmp_path, workspace, monkeypatch):
    """达到 max_steps 不抛异常，自动生成阶段性总结并注明可用 resume 继续。"""
    role_dir = workspace / ".mimir" / "agents"
    role_dir.mkdir(parents=True)
    (role_dir / "short.md").write_text(
        "---\ndescription: 最多两步的只读角色\ntools: [get_current_time]\nmax_steps: 2\n---\n尽量查清信息。\n",
        encoding="utf-8",
    )
    main_llm = ScriptedChatModel(responder=lambda msgs: "ok")
    sub_llm = ScriptedChatModel(script=[
        tool_call("get_current_time", {}, "t1"),
        tool_call("get_current_time", {}, "t2"),
        tool_call("get_current_time", {}, "t3"),  # 第 3 步超上限，不应执行
        AIMessage(
            "阶段性总结：已获取两次时间。",
            usage_metadata={"input_tokens": 30, "output_tokens": 10, "total_tokens": 40},
        ),
    ])
    resume_llm = ScriptedChatModel(script=["续聊完成最终结论"])
    calls = 0

    def create_llm(mc, **kw):
        nonlocal calls
        if kw.get("reasoning") is not None and calls == 0:
            calls += 1
            return main_llm
        calls += 1
        return sub_llm if calls == 2 else resume_llm

    rt = _make_runtime(tmp_path, workspace, monkeypatch, create_llm)
    try:
        sub_tool = next(t for t in rt.tools if t.name == "subagent")
        out = sub_tool.invoke({"agent": "short", "prompt": "一直查时间", "description": "步数上限测试"})
        assert isinstance(out, str)
        assert "已达步数上限 2" in out
        assert "可用 resume 继续" in out
        assert "阶段性总结：已获取两次时间。" in out

        agent_id = _extract_agent_id(out)
        run = rt.store.get_subagent_run(rt.thread_id, agent_id)
        assert run is not None and run.status == "max_steps" and run.steps == 2

        # 续聊能够接着上一个检查点继续完成
        continued = sub_tool.invoke({
            "agent": "short", "prompt": "给最终结论", "description": "继续完成", "resume": agent_id,
        })
        assert isinstance(continued, str) and "续聊完成最终结论" in continued
        assert rt.store.get_subagent_run(rt.thread_id, agent_id).status == "completed"
    finally:
        rt.close()


def test_subagent_cancel_propagates_from_parent_turn(tmp_path, workspace, monkeypatch):
    """父 TurnRunner.cancel() 立即穿透中止运行中的子智能体。"""
    started = threading.Event()
    main_llm = ScriptedChatModel(script=[
        tool_call("subagent", {"agent": "explore", "prompt": "慢任务", "description": "长调研"}, "sub-slow"),
        "不应到达",
    ])
    runner_box: list[turn.TurnRunner] = []

    def slow_sub(msgs):
        started.set()
        for _ in range(100):
            if runner_box and runner_box[0].cancelled:
                break
            time.sleep(0.01)
        return tool_call("get_current_time", {}, "never-run")

    sub_llm = ScriptedChatModel(responder=slow_sub)
    rt = _make_runtime(
        tmp_path, workspace, monkeypatch,
        lambda mc, **kw: main_llm if mc.name == "main-model" else sub_llm,
    )
    events: list = []
    try:
        runner = turn.TurnRunner(rt, events.append, lambda v: ({"approved": True}, False), streaming=False)
        runner_box.append(runner)

        def trigger_cancel():
            assert started.wait(5)
            runner.cancel()

        t = threading.Thread(target=trigger_cancel, daemon=True)
        t.start()
        end = runner.run("开始慢调研")
        t.join(5)
        assert end.interrupted is True
        runs = rt.store.list_subagent_runs(rt.thread_id)
        assert len(runs) == 1 and runs[0].status == "interrupted"
        assert any(isinstance(e, turn.SubagentProgress) and e.done and e.error for e in events)
    finally:
        rt.close()


def test_subagent_dynamic_model_reload_and_fallback_warning(tmp_path, workspace, monkeypatch, caplog):
    """动态解析模型：支持 v1.3.0 reload_models 热更新，未知模型回退主会话模型并打警告。"""
    role_dir = workspace / ".mimir" / "agents"
    role_dir.mkdir(parents=True)
    (role_dir / "hot.md").write_text(
        "---\ndescription: 使用热添加模型\nmodel: hot-model\n---\n测试热更新模型。\n",
        encoding="utf-8",
    )
    used_models: list[str] = []

    def create_llm(mc, **kw):
        used_models.append(mc.name)
        return ScriptedChatModel(responder=lambda msgs: f"from:{mc.name}")

    rt = _make_runtime(tmp_path, workspace, monkeypatch, create_llm)
    try:
        used_models.clear()
        sub_tool = next(t for t in rt.tools if t.name == "subagent")
        # 此时 hot-model 尚未配置 -> 打警告并回退主模型 main-model
        res1 = sub_tool.invoke({"agent": "hot", "prompt": "首次测试", "description": "回退测试"})
        assert "from:main-model" in res1
        assert used_models == ["main-model"]
        assert "hot-model" in caplog.text

        # 模拟对话内 /provider add 热重载出 hot-model -> 子智能体立即可用
        new_models = dict(rt.settings.models)
        new_models["hot-model"] = ModelConfig(name="hot-model", model="gpt-hot", api_key="x")
        rt.reload_models(rt.settings.providers, new_models)
        used_models.clear()
        res2 = sub_tool.invoke({"agent": "hot", "prompt": "热更新后测试", "description": "热更新测试"})
        assert "from:hot-model" in res2
        assert used_models == ["hot-model"]
    finally:
        rt.close()


def test_subagent_long_output_spills_to_tool_output_file(tmp_path, workspace, monkeypatch):
    """子智能体超长回复按 max_output_chars 截断并落盘到 tool-output，保留头部与路径。"""
    main_llm = ScriptedChatModel(responder=lambda msgs: "ok")
    sub_llm = ScriptedChatModel(script=["A" * 5000])
    cfg_text = CONFIG.replace("max_output_chars: 4000", "max_output_chars: 500")
    rt = _make_runtime(
        tmp_path, workspace, monkeypatch,
        lambda mc, **kw: main_llm if mc.name == "main-model" else sub_llm,
        config_text=cfg_text,
    )
    try:
        sub_tool = next(t for t in rt.tools if t.name == "subagent")
        out = sub_tool.invoke({"agent": "explore", "prompt": "输出很长内容", "description": "长输出"})
        assert isinstance(out, str)
        assert len(out) <= 500
        assert "[subagent: explore | agent_id:" in out
        assert "完整输出已保存到" in out
    finally:
        rt.close()


def test_subagent_without_turn_bridge_denies_approval_safely(tmp_path, workspace, monkeypatch):
    """无 TurnBridge 时，可写子智能体遇到审批安全拒绝，不向父图泄漏 GraphBubbleUp。"""
    main_llm = ScriptedChatModel(responder=lambda msgs: "ok")
    sub_llm = ScriptedChatModel(script=[
        tool_call("write_file", {"path": "blocked.txt", "content": "nope"}, "w1"),
        "审批被拒绝，已停止写入",
    ])
    cfg_text = CONFIG.replace("explore: fast-model", "general: fast-model")
    rt = _make_runtime(
        tmp_path, workspace, monkeypatch,
        lambda mc, **kw: main_llm if mc.name == "main-model" else sub_llm,
        config_text=cfg_text,
    )
    try:
        sub_tool = next(t for t in rt.tools if t.name == "subagent")
        out = sub_tool.invoke({"agent": "general", "prompt": "写文件", "description": "无桥接审批"})
        assert isinstance(out, str) and "审批被拒绝" in out
        assert not (workspace / "blocked.txt").exists()
    finally:
        rt.close()


def test_subagent_mixed_parallel_explore_and_serial_general(tmp_path, workspace, monkeypatch):
    """连续 explore 并行、夹在中间的 general 严格串行，互不污染独立上下文。"""
    order: list[str] = []
    lock = threading.Lock()
    barrier = threading.Barrier(2)

    main_llm = ScriptedChatModel(script=[
        tool_calls(
            ("subagent", {"agent": "explore", "prompt": "e1", "description": "探查1"}, "c1"),
            ("subagent", {"agent": "explore", "prompt": "e2", "description": "探查2"}, "c2"),
            ("subagent", {"agent": "general", "prompt": "g1", "description": "修改1"}, "c3"),
            ("subagent", {"agent": "explore", "prompt": "e3", "description": "探查3"}, "c4"),
        ),
        "全部结束",
    ])

    def create_llm(mc, **kw):
        if mc.name == "main-model":
            return main_llm

        def respond(msgs):
            p = msgs[-1].content.strip()
            if p in ("e1", "e2"):
                barrier.wait(5)
                with lock:
                    order.append(p)
                return f"done:{p}"
            with lock:
                if p == "g1":
                    assert set(order) == {"e1", "e2"}
                elif p == "e3":
                    assert "g1" in order
                order.append(p)
            return f"done:{p}"

        return ScriptedChatModel(responder=respond)

    cfg_text = CONFIG.replace("explore: fast-model", "explore: fast-model\n      general: fast-model")
    rt = _make_runtime(tmp_path, workspace, monkeypatch, create_llm, config_text=cfg_text)
    try:
        runner = turn.TurnRunner(rt, lambda e: None, lambda v: ({"approved": True}, False), streaming=False)
        end = runner.run("混排执行")
        assert end.error is None
        assert set(order[:2]) == {"e1", "e2"}
        assert order[2:] == ["g1", "e3"]
        # 每个子智能体拥有独立的 ToolContext（独立 FileTracker 与 ShellSession）
        assert len(rt.subagents._contexts) == 4
        ctxs = list(rt.subagents._contexts.values())
        assert len({id(c.files) for c in ctxs}) == 4
        assert all(c.files is not rt.tool_ctx.files for c in ctxs)
        assert all(c.shell is not rt.tool_ctx.shell for c in ctxs)
        assert all(c.is_subagent for c in ctxs)
        assert all(c.web_cache is rt.tool_ctx.web_cache for c in ctxs)
        assert all(c.cancel_event is rt.tool_ctx.cancel_event for c in ctxs)
        # 切换主会话时清空子智能体上下文缓存
        rt.new_session()
        assert rt.subagents._contexts == {}
    finally:
        rt.close()


def test_subagent_error_and_empty_prompt_handled_cleanly(tmp_path, workspace, monkeypatch):
    """空 prompt 或子模型抛异常时返回 error ToolResult 而非崩溃，并落库 error 状态。"""
    main_llm = ScriptedChatModel(responder=lambda msgs: "ok")
    sub_llm = ScriptedChatModel(script=[RuntimeError("模拟上游接口失败")])
    rt = _make_runtime(
        tmp_path, workspace, monkeypatch,
        lambda mc, **kw: main_llm if mc.name == "main-model" else sub_llm,
    )
    try:
        sub_tool = next(t for t in rt.tools if t.name == "subagent")
        empty = sub_tool.invoke({"agent": "explore", "prompt": "   ", "description": "空任务"})
        assert empty.is_error and "prompt" in empty.text

        failed = sub_tool.invoke({"agent": "explore", "prompt": "触发异常", "description": "异常测试"})
        assert failed.is_error and "RuntimeError" in failed.text
        runs = rt.store.list_subagent_runs(rt.thread_id)
        assert len(runs) == 1 and runs[0].status == "error"
    finally:
        rt.close()


def test_render_agents_supports_index_prefix_all_and_no_warning_spam(tmp_path, workspace, monkeypatch, caplog):
    """验证 /agents 支持序号、前缀、all 参数、工具名标记，且不重复输出模型回退警告。"""
    import io

    from rich.console import Console

    from mimir.subagents import render_agents

    role_dir = workspace / ".mimir" / "agents"
    role_dir.mkdir(parents=True)
    (role_dir / "missing.md").write_text(
        "---\ndescription: 引用不存在模型\nmodel: nope-model\n---\n测试。\n", encoding="utf-8",
    )
    (workspace / "note.txt").write_text("正文内容\n", encoding="utf-8")
    main_llm = ScriptedChatModel(responder=lambda msgs: "ok")
    sub_llm = ScriptedChatModel(script=[
        tool_call("read_file", {"path": "note.txt"}, "r1"),
        "读完 note.txt",
    ])
    rt = _make_runtime(
        tmp_path, workspace, monkeypatch,
        lambda mc, **kw: main_llm if mc.name == "main-model" else sub_llm,
    )
    try:
        sub_tool = next(t for t in rt.tools if t.name == "subagent")
        assert "同一次回复中一次性发出全部 subagent 工具调用" in sub_tool.description
        out = sub_tool.invoke({"agent": "explore", "prompt": "读 note.txt", "description": "查记录"})
        agent_id = _extract_agent_id(out)

        def render_str(arg: str = "") -> str:
            buf = io.StringIO()
            Console(file=buf, width=140, force_terminal=False).print(render_agents(rt, arg))
            return buf.getvalue()

        caplog.clear()
        overview = render_str("")
        assert "当前会话子智能体运行记录" in overview and agent_id in overview
        assert "nope-model" not in caplog.text  # 展示角色列表不刷回退警告日志

        by_index = render_str("1")
        assert f"#{agent_id}" in by_index and "工具(read_file)" in by_index
        by_prefix = render_str(agent_id[:4])
        assert f"#{agent_id}" in by_prefix
        by_all = render_str(f"#{agent_id[:4]} all")
        assert "完整对话记录" in by_all and "读完 note.txt" in by_all
    finally:
        rt.close()


def test_project_rule_deferred_in_parent_immediate_in_same_turn_subagent(tmp_path, workspace, monkeypatch):
    """审批框选择项目始终允许：写盘 settings.local.yaml、同轮不改父策略快照、同轮子智能体即时生效、轮末重载父引擎。"""
    import yaml

    from mimir.permissions import local_settings_path

    main_llm = ScriptedChatModel(script=[
        tool_call("write_file", {"path": "src/a.txt", "content": "A"}, "w_parent"),
        tool_call("subagent", {
            "agent": "general", "prompt": "写 src/b.txt", "description": "子写入",
        }, "sub_w"),
        "第一轮完成",
        tool_call("write_file", {"path": "src/c.txt", "content": "C"}, "w_next"),
        "第二轮完成",
    ])
    sub_llm = ScriptedChatModel(script=[
        tool_call("write_file", {"path": "src/b.txt", "content": "B"}, "w_sub"),
        "子写入完成",
    ])

    cfg_text = CONFIG.replace("explore: fast-model", "general: fast-model")
    rt = _make_runtime(
        tmp_path, workspace, monkeypatch,
        lambda mc, **kw: main_llm if mc.name == "main-model" else sub_llm,
        config_text=cfg_text,
    )
    approvals: list[dict] = []
    engine_before = rt.approval.engine
    engine_during_ask: list[object] = []

    def ask(value: dict):
        approvals.append(value)
        engine_during_ask.append(rt.approval.engine)
        return {"approved": True, "project_rule": value.get("suggested_rule")}, False

    try:
        runner = turn.TurnRunner(rt, lambda e: None, ask, streaming=False)
        end1 = runner.run("先写 src/a.txt 再派子智能体写 src/b.txt")
        assert end1.error is None and not end1.interrupted
        assert (workspace / "src" / "a.txt").read_text(encoding="utf-8") == "A"
        assert (workspace / "src" / "b.txt").read_text(encoding="utf-8") == "B"
        # 仅父调用弹了一次确认；同轮子智能体因 TurnBridge 刷新了独立子快照而不再弹窗
        assert len(approvals) == 1
        assert approvals[0]["suggested_rule"] == "write_file(src/**)"
        assert engine_during_ask[0] is engine_before
        # settings.local.yaml 已原子落盘且轮次结束后主引擎已重载为新快照
        local_file = local_settings_path(workspace)
        assert local_file.is_file()
        assert "write_file(src/**)" in yaml.safe_load(local_file.read_text(encoding="utf-8"))["permissions"]["allow"]
        assert rt.approval.engine is not engine_before

        # 第二轮父调用写 src/c.txt 直接放行，不再弹窗
        end2 = runner.run("再写 src/c.txt")
        assert end2.error is None and not end2.interrupted
        assert (workspace / "src" / "c.txt").read_text(encoding="utf-8") == "C"
        assert len(approvals) == 1
    finally:
        rt.close()


def test_subagent_inherits_accept_edits_and_deny_rules(tmp_path, workspace, monkeypatch):
    """启动读取 settings.yaml 的 default_mode=accept-edits；子智能体继承自动编辑，同时仍受 deny 强制拦截。"""
    import yaml

    from mimir.permissions import project_settings_path

    proj = project_settings_path(workspace)
    proj.parent.mkdir(parents=True, exist_ok=True)
    proj.write_text(
        yaml.safe_dump({
            "permissions": {
                "default_mode": "accept-edits",
                "deny": ["write_file(.env*)"],
            }
        }),
        encoding="utf-8",
    )

    main_llm = ScriptedChatModel(script=[
        tool_call("subagent", {
            "agent": "general", "prompt": "写 src/ok.txt 和 .env", "description": "测试权限继承",
        }, "sub_perm"),
        "汇报完成",
    ])
    sub_llm = ScriptedChatModel(script=[
        tool_call("write_file", {"path": "src/ok.txt", "content": "OK"}, "w_ok"),
        tool_call("write_file", {"path": ".env", "content": "SECRET=1"}, "w_env"),
        "ok 已写，.env 被拒绝",
    ])

    cfg_text = CONFIG.replace("explore: fast-model", "general: fast-model")
    rt = _make_runtime(
        tmp_path, workspace, monkeypatch,
        lambda mc, **kw: main_llm if mc.name == "main-model" else sub_llm,
        config_text=cfg_text,
    )
    approvals: list[dict] = []
    try:
        assert rt.mode == "accept-edits"
        runner = turn.TurnRunner(rt, lambda e: None, lambda v: (approvals.append(v) or {"approved": True}, False),
                                 streaming=False)
        end = runner.run("执行")
        assert end.error is None and not end.interrupted
        assert approvals == []
        assert (workspace / "src" / "ok.txt").read_text(encoding="utf-8") == "OK"
        assert not (workspace / ".env").exists()
    finally:
        rt.close()
