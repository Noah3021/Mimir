"""会话元信息（SessionStore）与明文对话记录（TranscriptWriter）。"""
from __future__ import annotations

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from mimir.memory import SessionStore
from mimir.transcript import TranscriptWriter, workspace_dirname
from mimir.usage import UsageStore
from tests.fakes import ScriptedChatModel, run_config


@pytest.fixture
def store(tmp_path):
    s = SessionStore(tmp_path / "db" / "sessions.db")
    yield s
    s.close()


def test_session_ids_unique():
    ids = {SessionStore.new_session_id() for _ in range(100)}
    assert len(ids) == 100
    assert all(len(i) == 12 for i in ids)


def test_touch_list_find_delete(store):
    store.touch("abc111", "第一个", "m1")
    store.touch("abc222", "第二个", "m1")
    store.touch("xyz333", "第三个", "m2")
    assert {s.thread_id for s in store.list()} == {"abc111", "abc222", "xyz333"}
    assert {s.thread_id for s in store.find("abc")} == {"abc111", "abc222"}
    assert [s.thread_id for s in store.find("xyz")] == ["xyz333"]

    store.touch("abc111", "新标题", "m2")  # 已存在：更新模型和时间，标题不变
    s = store.find("abc111")[0]
    assert (s.title, s.model) == ("第一个", "m2")

    store.delete("abc111")
    assert store.find("abc111") == []
    assert len(store.list(limit=1)) == 1


def test_subagent_runs_upsert_parent_isolation_and_persistence(store, tmp_path, monkeypatch):
    now = datetime(2026, 12, 8, 10)

    class Clock:
        @staticmethod
        def now():
            return now

    monkeypatch.setattr("mimir.memory.datetime", Clock)
    store.touch("parent", "主会话", "main")
    store.save_subagent_run("parent", "a1b2c3d4", agent_name="explore", description="梳理存储", model="fast")
    first = store.get_subagent_run("parent", "a1b2c3d4")
    assert first.parent_thread_id == "parent" and first.agent_id == "a1b2c3d4"
    assert (first.agent_name, first.description, first.model, first.status) == (
        "explore", "梳理存储", "fast", "running",
    )
    assert (first.steps, first.input_tokens, first.output_tokens, first.elapsed_ms) == (0, 0, 0, 0)
    assert first.created_at == first.updated_at == "2026-12-08 10:00:00"

    now += timedelta(seconds=30)
    store.save_subagent_run(
        "parent", "a1b2c3d4", agent_name="explore", description="梳理完成", model="other",
        status="completed", steps=4, input_tokens=120, output_tokens=30, elapsed_ms=900,
    )
    updated = store.get_subagent_run("parent", "a1b2c3d4")
    assert updated.created_at == first.created_at
    assert updated.updated_at == "2026-12-08 10:00:30"
    assert (updated.description, updated.model, updated.status) == ("梳理完成", "other", "completed")
    assert (updated.steps, updated.input_tokens, updated.output_tokens, updated.elapsed_ms) == (4, 120, 30, 900)
    assert store.list_subagent_runs("parent") == [updated]
    assert store.get_subagent_run("other-parent", "a1b2c3d4") is None
    assert store.get_subagent_run("parent", "unknown") is None
    assert store.list_subagent_runs("other-parent") == []

    store.save_subagent_run("other-parent", "a1b2c3d4", agent_name="plan", description="独立记录", model="main")
    assert store.get_subagent_run("other-parent", "a1b2c3d4").agent_name == "plan"
    assert [session.thread_id for session in store.list(1)] == ["parent"]
    assert store.find("sub:") == []
    fresh = SessionStore(tmp_path / "db" / "sessions.db")
    try:
        assert fresh.get_subagent_run("parent", "a1b2c3d4") == updated
    finally:
        fresh.close()


def test_store_checkpointer_and_usage_share_reentrant_lock(store):
    usage = UsageStore(store.conn, lock=store.lock)
    assert usage.conn is store.checkpointer.conn is store.conn
    assert usage.lock is store.checkpointer.lock is store.lock
    with store.lock:
        acquired = store.lock.acquire(blocking=False)
        assert acquired, "数据库共享锁必须可重入"
        store.lock.release()
        store.touch("parent", "主会话", "main")
        assert usage.by_model() == []
        assert store.checkpointer.get_tuple(run_config("parent")) is None


def test_concurrent_subagent_metadata_usage_and_checkpoints(store, make_graph):
    workers, turns = 8, 3
    barrier = threading.Barrier(workers)
    usage = UsageStore(store.conn, lock=store.lock)
    store.touch("parent", "主会话", "main")
    graphs = [make_graph(ScriptedChatModel(responder=lambda msgs: AIMessage("已完成", usage_metadata={
        "input_tokens": 10, "output_tokens": 2, "total_tokens": 12,
    })), checkpointer=store.checkpointer) for _ in range(workers)]

    def run(index):
        agent_id = f"{index:08x}"
        config = run_config(f"sub:parent:{agent_id}")
        barrier.wait(10)
        for step in range(1, turns + 1):
            result = graphs[index].invoke({"messages": [HumanMessage(f"第 {step} 轮")]}, config)
            usage.record("parent", result["messages"], profile="explore", model_id="fast")
            store.touch("parent", "主会话", "main")
            store.save_subagent_run(
                "parent", agent_id, agent_name="explore", description=f"任务 {index}", model="fast",
                status="completed" if step == turns else "running", steps=step,
                input_tokens=step * 10, output_tokens=step * 2,
            )
            assert store.get_subagent_run("parent", agent_id).steps == step
            assert store.find("parent")
            assert store.list_subagent_runs("parent")
            assert usage.by_model(thread_id="parent")
        return config

    with ThreadPoolExecutor(max_workers=workers) as pool:
        configs = list(pool.map(run, range(workers)))
    assert [session.thread_id for session in store.list()] == ["parent"]
    runs = store.list_subagent_runs("parent")
    assert len(runs) == workers
    assert all(run.status == "completed" and run.steps == turns for run in runs)
    total = usage.by_model(thread_id="parent")[0].usage
    assert (total.calls, total.input, total.output) == (workers * turns, workers * turns * 10, workers * turns * 2)
    for config in configs:
        assert len(store.checkpointer.get_tuple(config).checkpoint["channel_values"]["messages"]) == turns * 2


def test_delete_cascades_child_checkpoints_and_writes_but_preserves_usage(store, make_graph):
    usage = UsageStore(store.conn, lock=store.lock)
    graph = make_graph(ScriptedChatModel(responder=lambda msgs: AIMessage("回复", usage_metadata={
        "input_tokens": 10, "output_tokens": 2, "total_tokens": 12,
    })), checkpointer=store.checkpointer)
    for parent in ("parent", "parent-other"):
        store.touch(parent, "主会话", "main")
        for agent_id in ("a1b2c3d4", "b1c2d3e4"):
            store.save_subagent_run(parent, agent_id, agent_name="explore", description="调研", model="fast")
            graph.invoke({"messages": [HumanMessage("子任务")]}, run_config(f"sub:{parent}:{agent_id}"))
        result = graph.invoke({"messages": [HumanMessage("主任务")]}, run_config(parent))
        usage.record(parent, result["messages"], profile="main", model_id="main")

    removed = ("parent", "sub:parent:a1b2c3d4", "sub:parent:b1c2d3e4")
    with store.lock:
        for table in ("checkpoints", "writes"):
            assert all(store.conn.execute(f"SELECT COUNT(*) FROM {table} WHERE thread_id = ?", (tid,)).fetchone()[0]
                       for tid in removed)
    store.delete("parent")
    assert [session.thread_id for session in store.find("parent")] == ["parent-other"]
    assert store.list_subagent_runs("parent") == []
    assert len(store.list_subagent_runs("parent-other")) == 2
    with store.lock:
        for table in ("checkpoints", "writes"):
            assert all(not store.conn.execute(f"SELECT COUNT(*) FROM {table} WHERE thread_id = ?", (tid,)).fetchone()[0]
                       for tid in removed)
    assert all(store.checkpointer.get_tuple(run_config(tid)) is None for tid in removed)
    assert store.checkpointer.get_tuple(run_config("sub:parent-other:a1b2c3d4")) is not None
    assert usage.by_model(thread_id="parent")[0].usage.calls == 1


def test_workspace_dirname():
    assert workspace_dirname(Path("D:\\a\\b c")) == "D-a-b-c"
    assert workspace_dirname(Path("/")) == "default"


def conversation():
    return [
        HumanMessage("读一下 a.py", id="h1"),
        AIMessage("", id="a1", tool_calls=[{"name": "read_file", "args": {"path": "a.py"}, "id": "c1"}],
                  usage_metadata={"input_tokens": 10, "output_tokens": 2, "total_tokens": 12},
                  response_metadata={"agent_profile": "deepseek", "finish_reason": "tool_calls"}),
        ToolMessage("内容", tool_call_id="c1", name="read_file", id="t1"),
        AIMessage([{"type": "thinking", "thinking": "想"}, {"type": "text", "text": "读完了"}], id="a2"),
    ]


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_transcript_sync(tmp_path, workspace):
    tw = TranscriptWriter(tmp_path / "tr", workspace)
    msgs = conversation()
    assert tw.sync("s1", msgs, profile="p", model_id="m", user_time="T0") == 4
    recs = read_jsonl(tw.path("s1"))
    assert [r["type"] for r in recs] == ["user", "assistant", "tool", "assistant"]
    assert recs[0]["timestamp"] == "T0" and recs[0]["content"] == "读一下 a.py"
    assert recs[1]["profile"] == "deepseek" and recs[1]["model"] == "m"
    assert recs[1]["tool_calls"][0]["name"] == "read_file"
    assert recs[1]["usage"]["input_tokens"] == 10
    assert recs[1]["finish_reason"] == "tool_calls"
    assert recs[2]["tool_call_id"] == "c1" and recs[2]["status"] == "success"
    assert recs[3]["content"] == "读完了" and recs[3]["reasoning"] == "想"
    assert all(r["session_id"] == "s1" and r["cwd"] == str(workspace) for r in recs)

    assert tw.sync("s1", msgs, profile="p", model_id="m") == 0  # 已写入的不重复
    assert tw.sync("s1", [*msgs, HumanMessage("下一轮", id="h2")], profile="p", model_id="m") == 1

    fresh = TranscriptWriter(tmp_path / "tr", workspace)  # 新实例从文件恢复已写入的 ID
    assert fresh.sync("s1", msgs, profile="p", model_id="m") == 0


def test_transcript_backfill(tmp_path, workspace):
    tw = TranscriptWriter(tmp_path / "tr", workspace)
    tw.sync("s2", conversation()[:3], profile="p", model_id="m", backfill_before=2, user_time="T0")
    recs = read_jsonl(tw.path("s2"))
    assert [r.get("backfilled", False) for r in recs] == [True, True, False]
    assert recs[0]["timestamp"] != "T0"  # 补写的用户消息不用本轮时间


def test_transcript_disabled_and_delete(tmp_path, workspace):
    off = TranscriptWriter(tmp_path / "tr", workspace, enabled=False)
    assert off.sync("s3", conversation(), profile="p", model_id="m") == 0
    assert not off.path("s3").exists()

    tw = TranscriptWriter(tmp_path / "tr", workspace)
    tw.sync("s3", conversation(), profile="p", model_id="m")
    tw.delete("s3")
    assert not tw.path("s3").exists()
    assert tw.sync("s3", conversation(), profile="p", model_id="m") == 4


def test_subagent_transcripts_are_separate_and_resume_without_duplicates(tmp_path, workspace):
    writer = TranscriptWriter(tmp_path / "tr", workspace)
    child_id = "sub:parent:a1b2c3d4"
    assert writer.path(child_id) == writer.dir / "parent.subagents" / "a1b2c3d4.jsonl"
    assert writer.sync("parent", [HumanMessage("主任务", id="h1")], profile="main", model_id="main") == 1
    assert writer.sync(child_id, conversation(), profile="explore", model_id="fast") == 4
    records = read_jsonl(writer.path(child_id))
    assert all(record["session_id"] == child_id for record in records)
    assert len(read_jsonl(writer.path("parent"))) == 1

    fresh = TranscriptWriter(tmp_path / "tr", workspace)
    assert fresh.sync(child_id, conversation(), profile="explore", model_id="fast") == 0
    assert fresh.sync(child_id, [*conversation(), HumanMessage("继续", id="h2")],
                      profile="explore", model_id="fast") == 1


def test_delete_parent_transcripts_removes_children_and_resets_seen(tmp_path, workspace):
    writer = TranscriptWriter(tmp_path / "tr", workspace)
    children = ("sub:parent:a1b2c3d4", "sub:parent:b1c2d3e4")
    other = "sub:parent-other:a1b2c3d4"
    for thread_id in ("parent", *children, "parent-other", other):
        writer.sync(thread_id, conversation(), profile="p", model_id="m")
    writer.delete("parent")
    assert not writer.path("parent").exists()
    assert not (writer.dir / "parent.subagents").exists()
    assert writer.path("parent-other").exists() and writer.path(other).exists()
    assert writer.sync(other, conversation(), profile="p", model_id="m") == 0
    writer.delete("parent")  # 删除已清理的会话仍可正常完成
    for thread_id in ("parent", *children):
        assert writer.sync(thread_id, conversation(), profile="p", model_id="m") == 4


def test_delete_child_transcript_preserves_parent_and_siblings(tmp_path, workspace):
    writer = TranscriptWriter(tmp_path / "tr", workspace)
    child_id, sibling_id = "sub:parent:a1b2c3d4", "sub:parent:b1c2d3e4"
    for thread_id in ("parent", child_id, sibling_id):
        writer.sync(thread_id, conversation(), profile="p", model_id="m")
    writer.delete(child_id)
    assert not writer.path(child_id).exists()
    assert writer.path("parent").exists() and writer.path(sibling_id).exists()
    assert writer.sync(child_id, conversation(), profile="p", model_id="m") == 4
