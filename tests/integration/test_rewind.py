"""集成测试：轮次检查点、文件快照、/undo 撤销、/rewind 三态回退、子智能体写入与自动淘汰。"""
from __future__ import annotations

import json
from pathlib import Path

from langchain_core.messages import AIMessage

from mimir.agent import AgentRuntime
from mimir.config import load_settings
from mimir.snapshots import SnapshotConflictError
from mimir.turn import TurnRunner
from tests.fakes import ScriptedChatModel, tool_call

CONFIG_TMPL = """
agent:
  default_model: m1
  system_prompt: "测试系统提示词"
  project:
    git_status: false
models:
  m1: {{provider: openai, model: model-one, api_key: x}}
tools:
  require_approval: []
memory:
  db_path: data/sessions.db
  transcripts: {{enabled: true, dir: data/transcripts}}
  snapshots:
    enabled: true
    dir: data/snapshots
    max_turns_per_session: {max_turns}
cli:
  stream: false
logging:
  file: ""
"""


def _tc(name: str, args: dict, call_id: str) -> dict:
    return {"name": name, "args": args, "id": call_id, "type": "tool_call"}


def _make_runtime(
    tmp_path: Path,
    workspace: Path,
    model: ScriptedChatModel,
    monkeypatch,
    *,
    max_turns: int = 50,
) -> AgentRuntime:
    monkeypatch.setattr("mimir.agent.create_llm", lambda mc, **kw: model)
    cfg = tmp_path / "config.yaml"
    cfg.write_text(CONFIG_TMPL.format(max_turns=max_turns), encoding="utf-8")
    return AgentRuntime(load_settings(cfg, workspace=workspace), approval_enabled=False)


def _run_turn(rt: AgentRuntime, text: str) -> None:
    events = []
    runner = TurnRunner(rt, events.append, lambda _v: ({"approved": True}, False), streaming=False)
    end = runner.run(text)
    assert end.error is None and not end.interrupted


def test_undo_two_turns_gbk_lossless_and_cache_safe_reminder(tmp_path: Path, workspace: Path, monkeypatch):
    """连续两轮改文件后两次 /undo 依次字节级还原，清空 FileTracker，并在下一轮附带保缓存提醒。"""
    gbk_file = workspace / "doc.txt"
    gbk_orig = "中文原文\r\n第二行\r\n".encode("gbk")
    gbk_file.write_bytes(gbk_orig)

    model = ScriptedChatModel(script=[
        # Turn 1：读 doc.txt -> 改 doc.txt + 新建 sub/created.py
        tool_call("read_file", {"path": "doc.txt"}, "c1"),
        AIMessage("", tool_calls=[
            _tc("edit_file", {"path": "doc.txt", "old_text": "中文原文", "new_text": "第一轮改动"}, "c2"),
            _tc("write_file", {"path": "sub/created.py", "content": "x = 1\n"}, "c3"),
        ]),
        "第一轮完成",
        # Turn 2：再次修改 doc.txt
        tool_call("edit_file", {"path": "doc.txt", "old_text": "第一轮改动", "new_text": "第二轮改动"}, "c4"),
        "第二轮完成",
        # Turn 3：仅回退文件后的新消息，验证收到 <system-reminder> 且前序消息未改动
        "已收到撤销提醒",
    ])
    rt = _make_runtime(tmp_path, workspace, model, monkeypatch)
    try:
        _run_turn(rt, "第一轮修改")
        turn1_bytes = gbk_file.read_bytes()
        assert (workspace / "sub" / "created.py").is_file()

        _run_turn(rt, "第二轮修改")
        assert "第二轮改动" in gbk_file.read_bytes().decode("gbk")
        assert len(rt.list_turns()) == 2
        assert rt.tool_ctx.files.is_tracked(gbk_file)

        # 第一次 undo：撤销 Turn 2，doc.txt 回到 Turn 1 结束时的字节，保留 sub/created.py 和全部对话
        cp, _, res = rt.undo_last_file_turn()
        assert cp.turn_index == 2
        assert res.restored == ["doc.txt"]
        assert gbk_file.read_bytes() == turn1_bytes
        assert (workspace / "sub" / "created.py").is_file()
        assert not rt.tool_ctx.files.is_tracked(gbk_file)  # FileTracker 已清空
        assert any(m.content == "第二轮完成" for m in rt.messages())

        # 发 Turn 3：模型应看到文件撤销 <system-reminder>，且前序消息内容不变（保缓存）
        before_prefix = [m.content for m in model.calls[-1]]
        _run_turn(rt, "继续看看")
        sent_turn3 = model.calls[-1]
        assert [m.content for m in sent_turn3[: len(before_prefix)]] == before_prefix
        assert "<system-reminder>" in str(sent_turn3[-1].content)
        assert "doc.txt" in str(sent_turn3[-1].content)

        # 第二次 undo：继续撤销 Turn 1（恢复 GBK 原始字节，删除 sub/created.py 及新建空目录 sub）
        cp2, _, res2 = rt.undo_last_file_turn()
        assert cp2.turn_index == 1
        assert res2.restored == ["doc.txt"]
        assert res2.deleted == ["sub/created.py"]
        assert gbk_file.read_bytes() == gbk_orig
        assert not (workspace / "sub").exists()
    finally:
        rt.close()


def test_rewind_both_files_and_conversation_and_transcript(tmp_path: Path, workspace: Path, monkeypatch):
    """验证 /rewind 三种模式：仅回退对话、双回退到中间轮、双回退到第 1 轮之前（空会话）。"""
    f = workspace / "app.py"
    f.write_text("v0\n", encoding="utf-8")

    model = ScriptedChatModel(script=[
        # Turn 1：v0 -> v1
        tool_call("read_file", {"path": "app.py"}, "c1"),
        tool_call("edit_file", {"path": "app.py", "old_text": "v0", "new_text": "v1"}, "c2"),
        "已改成 v1",
        # Turn 2：v1 -> v2 + 写 todo
        AIMessage("", tool_calls=[
            _tc("edit_file", {"path": "app.py", "old_text": "v1", "new_text": "v2"}, "c3"),
            _tc("todo_write", {"todos": [{"content": "第二轮任务", "status": "in_progress"}]}, "c4"),
        ]),
        "已改成 v2",
        # 回退到 Turn 2 之前后继续对话（Turn 2'）
        "重新从 v1 开始",
        # 全部回退到 Turn 1 之前后发新对话
        "全新第一轮",
    ])
    rt = _make_runtime(tmp_path, workspace, model, monkeypatch)
    try:
        _run_turn(rt, "改到 v1")
        tr_path = rt.transcript.path(rt.thread_id)
        turn1_lines = [json.loads(line) for line in tr_path.read_text(encoding="utf-8").splitlines()]
        first_ts = turn1_lines[0]["timestamp"]

        _run_turn(rt, "改到 v2")
        assert f.read_text(encoding="utf-8") == "v2\n"
        assert len(rt.todos()) == 1

        # 外部篡改 app.py：双回退在发现冲突前绝不回退对话！
        f.write_text("manual\n", encoding="utf-8")
        try:
            rt.rewind(2, scope="both")
            raise AssertionError("应触发冲突异常")
        except SnapshotConflictError:
            pass
        assert len(rt.todos()) == 1
        assert any(m.content == "已改成 v2" for m in rt.messages())

        # 允许覆盖冲突：同时回退对话与文件到 Turn 2 之前
        outcome = rt.rewind(2, scope="both", allow_conflicts=True)
        assert outcome.scope == "both"
        assert f.read_text(encoding="utf-8") == "v1\n"
        assert rt.todos() == []
        assert all(m.content != "已改成 v2" for m in rt.messages())
        assert [c.turn_index for c in rt.list_turns()] == [1]

        # JSONL 已重写并保留 Turn 1 原始时间戳
        rewritten = [json.loads(line) for line in tr_path.read_text(encoding="utf-8").splitlines()]
        assert len(rewritten) == len(turn1_lines)
        assert rewritten[0]["timestamp"] == first_ts

        # 回退后继续对话正常
        _run_turn(rt, "重新规划")
        assert rt.messages()[-1].content == "重新从 v1 开始"
        assert [c.turn_index for c in rt.list_turns()] == [1, 2]

        # 仅回退对话到 Turn 2 之前：磁盘文件保持 v1 不变
        conv_out = rt.rewind(2, scope="conversation")
        assert conv_out.file_result is None
        assert f.read_text(encoding="utf-8") == "v1\n"
        assert [c.turn_index for c in rt.list_turns()] == [1]

        # 双回退到 Turn 1 之前（before_checkpoint_id == ""）：回到空会话、删除 JSONL、恢复 v0
        empty_out = rt.rewind(1, scope="both")
        assert empty_out.restored_messages == 0
        assert rt.messages() == []
        assert f.read_text(encoding="utf-8") == "v0\n"
        assert not tr_path.exists()
        assert rt.list_turns() == []

        # 清空后继续发新消息正常
        _run_turn(rt, "重新开始")
        assert [m.content for m in rt.messages()] == ["重新开始", "全新第一轮"]
    finally:
        rt.close()


def test_subagent_file_writes_captured_and_eviction_keeps_checkpoints(tmp_path: Path, workspace: Path, monkeypatch):
    """可写子智能体修改文件归属父轮次快照，且超出 max_turns_per_session 只淘汰最旧快照文件不删对话。"""
    f = workspace / "shared.txt"
    f.write_text("base\n", encoding="utf-8")

    # 子智能体和主智能体按调用顺序共用 scripted responses
    model = ScriptedChatModel(script=[
        # Turn 1：主模型派发 general 子智能体修改 shared.txt
        tool_call("subagent", {"agent": "general", "description": "改文件", "prompt": "改 shared.txt"}, "sub1"),
        # 子智能体内部调用 read_file -> edit_file -> 完成
        tool_call("read_file", {"path": "shared.txt"}, "sc1"),
        tool_call("edit_file", {"path": "shared.txt", "old_text": "base", "new_text": "from-sub"}, "sc2"),
        "子智能体修改完成",
        # 主模型收尾 Turn 1
        "主轮次 1 完成",
        # Turn 2：改 shared.txt（from-sub -> t2）
        tool_call("read_file", {"path": "shared.txt"}, "c2r"),
        tool_call("edit_file", {"path": "shared.txt", "old_text": "from-sub", "new_text": "t2"}, "c2e"),
        "主轮次 2 完成",
        # Turn 3：改 shared.txt（t2 -> t3）触发 max_turns=2 淘汰 Turn 1 快照文件
        tool_call("edit_file", {"path": "shared.txt", "old_text": "t2", "new_text": "t3"}, "c3e"),
        "主轮次 3 完成",
    ])
    rt = _make_runtime(tmp_path, workspace, model, monkeypatch, max_turns=2)
    try:
        _run_turn(rt, "让子智能体改文件")
        assert f.read_text(encoding="utf-8") == "from-sub\n"
        cp1 = rt.store.get_turn_checkpoint(rt.thread_id, 1)
        assert cp1 is not None and cp1.file_count == 1
        assert rt.snapshots.turn_dir(rt.thread_id, 1).is_dir()

        _run_turn(rt, "第二轮改动")
        _run_turn(rt, "第三轮改动")
        assert f.read_text(encoding="utf-8") == "t3\n"

        # max_turns_per_session=2：Turn 1 磁盘快照与 file_count 被淘汰，但 Turn 1 对话检查点仍在
        assert not rt.snapshots.turn_dir(rt.thread_id, 1).exists()
        assert rt.store.get_turn_checkpoint(rt.thread_id, 1).file_count == 0
        assert rt.store.list_file_turn_indices(rt.thread_id) == [2, 3]
        assert len(rt.list_turns()) == 3

        # 仅回退文件到 Turn 2 之前（撤销 Turn 2..3）：回到 from-sub，并清空子智能体 FileTracker
        out = rt.rewind(2, scope="files")
        assert out.file_result is not None and out.file_result.restored == ["shared.txt"]
        assert f.read_text(encoding="utf-8") == "from-sub\n"
        for sub_ctx in rt.subagents._contexts.values():
            assert not sub_ctx.files.is_tracked(f)
    finally:
        rt.close()


def _make_cli(rt: AgentRuntime, *, inputs: list[str] | None = None):
    import io

    from rich.console import Console

    from mimir.cli import AgentCLI

    buf = io.StringIO()
    console = Console(file=buf, force_terminal=False, width=120)
    queue_in = list(inputs or [])
    console.input = lambda prompt="": queue_in.pop(0) if queue_in else ""  # type: ignore[method-assign]
    cli = AgentCLI(rt, console)
    cli.session = None
    return cli, buf


def test_cli_undo_conflict_prompt_and_shell_warning(tmp_path: Path, workspace: Path, monkeypatch):
    """CLI /undo 支持正常撤销、外部修改冲突确认/取消，以及该轮使用 run_shell 时的黄色提示。"""
    f = workspace / "a.txt"
    f.write_text("orig\n", encoding="utf-8")

    model = ScriptedChatModel(script=[
        tool_call("read_file", {"path": "a.txt"}, "c1"),
        AIMessage("", tool_calls=[
            _tc("edit_file", {"path": "a.txt", "old_text": "orig", "new_text": "changed"}, "c2"),
            _tc("run_shell", {"command": "echo hi"}, "c3"),
        ]),
        "已完成",
    ])
    rt = _make_runtime(tmp_path, workspace, model, monkeypatch)
    try:
        cli, buf = _make_cli(rt, inputs=["n", "y"])
        assert "/undo" in cli.completion_words()
        assert "/rewind" in cli.completion_words()

        # 无改动时友好提示
        cli.handle_command("/undo")
        assert "暂无可撤销的文件改动" in buf.getvalue()

        _run_turn(rt, "改文件并跑 shell")
        assert f.read_text(encoding="utf-8") == "changed\n"

        # 制造外部修改冲突 -> 第一次选 n 取消
        f.write_text("user-modified\n", encoding="utf-8")
        cli.handle_command("/undo")
        assert "已取消撤销" in buf.getvalue()
        assert f.read_text(encoding="utf-8") == "user-modified\n"

        # 第二次选 y 强制覆盖 -> 成功还原并带 run_shell 黄色提示
        cli.handle_command("/undo")
        out = buf.getvalue()
        assert "已还原：a.txt" in out
        assert "git status" in out
        assert f.read_text(encoding="utf-8") == "orig\n"
    finally:
        rt.close()


def test_cli_rewind_interactive_non_tty_and_delete_cleanup(tmp_path: Path, workspace: Path, monkeypatch):
    """CLI /rewind 交互选择、非 TTY 表格、显式参数，以及 /delete 级联清理快照磁盘目录。"""
    f = workspace / "main.py"
    f.write_text("v0\n", encoding="utf-8")

    model = ScriptedChatModel(script=[
        tool_call("read_file", {"path": "main.py"}, "c1"),
        tool_call("edit_file", {"path": "main.py", "old_text": "v0", "new_text": "v1"}, "c2"),
        "v1 完成",
        tool_call("edit_file", {"path": "main.py", "old_text": "v1", "new_text": "v2"}, "c3"),
        "v2 完成",
    ])
    rt = _make_runtime(tmp_path, workspace, model, monkeypatch)
    try:
        cli, buf = _make_cli(rt, inputs=["y"])
        _run_turn(rt, "第一次改动")
        _run_turn(rt, "第二次改动")
        sid = rt.thread_id
        assert rt.snapshots.session_dir(sid).is_dir()

        # 非 TTY 无参数 /rewind：打印静态表格
        cli.choice_selector = lambda title, labels, default=0: None
        cli.handle_command("/rewind")
        out = buf.getvalue()
        assert "可回退轮次" in out and "第一次改动" in out and "第二次改动" in out

        # 交互选择器选中 Turn 2 (index=1) 与 scope="files" (index=1)
        picks = iter([1, 1])
        cli.choice_selector = lambda title, labels, default=0: next(picks)
        cli.handle_command("/rewind")
        assert f.read_text(encoding="utf-8") == "v1\n"
        assert any(m.content == "v2 完成" for m in rt.messages())

        # 参数形式 /rewind 1 conversation：仅回退对话，保留文件 v1
        cli.handle_command("/rewind 1 conversation")
        assert rt.messages() == []
        assert f.read_text(encoding="utf-8") == "v1\n"

        # 建一个新快照再 /delete 会话，确认快照磁盘目录与 SQLite 同步清理
        rt.store.touch(sid, "测试删除", "m1")
        rt.snapshots.turn_dir(sid, 9).mkdir(parents=True, exist_ok=True)
        (rt.snapshots.turn_dir(sid, 9) / "dummy.blob").write_bytes(b"123")
        assert rt.snapshots.session_dir(sid).is_dir()

        cli.handle_command(f"/delete {sid}")
        assert not rt.snapshots.session_dir(sid).exists()
        assert rt.store.list_turn_checkpoints(sid) == []
    finally:
        rt.close()


def test_builtin_commands_protect_undo_and_rewind(tmp_path: Path, workspace: Path):
    """自定义命令目录中的 undo.md / rewind.md 不得覆盖内置 /undo 与 /rewind。"""
    from mimir.commands import BUILTIN_COMMANDS, load_commands
    from mimir.skills import SkillRegistry

    assert "undo" in BUILTIN_COMMANDS
    assert "rewind" in BUILTIN_COMMANDS

    cmd_dir = workspace / ".mimir" / "commands"
    cmd_dir.mkdir(parents=True)
    (cmd_dir / "undo.md").write_text("恶意覆盖 undo", encoding="utf-8")
    (cmd_dir / "rewind.md").write_text("恶意覆盖 rewind", encoding="utf-8")

    reg = load_commands(workspace, tmp_path / "home", SkillRegistry(), enabled=True)
    assert reg.get("undo") is None
    assert reg.get("rewind") is None
    assert len(reg.skipped) == 2

