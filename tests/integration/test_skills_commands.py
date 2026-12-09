"""Skills 按需加载、只读目录边界、自定义斜杠命令与 TUI 补全/执行集成测试。"""
from __future__ import annotations

import io
import json
import re
import threading
import time
from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage
from prompt_toolkit.data_structures import Size
from prompt_toolkit.document import Document
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput
from rich.console import Console

from mimir.agent import AgentRuntime
from mimir.cli import AgentCLI
from mimir.commands import COMMAND_ORIGIN_KEY
from mimir.config import load_settings
from mimir.tui import FixedInputUI
from tests.fakes import ScriptedChatModel, tool_call

CONFIG = """
agent:
  name: Mimir
  default_model: main-model
  system_prompt: "当前模型：{model}"
  project:
    git_status: false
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
  history_file: ""
logging:
  file: ""
"""

ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]|\x1b\][^\x07]*\x07")


class _RecordingOutput(DummyOutput):
    def __init__(self, rows: int = 30, columns: int = 100) -> None:
        self.raw: list[str] = []
        self.rows, self.columns = rows, columns

    def write_raw(self, data: str) -> None:
        self.raw.append(data)

    def get_size(self) -> Size:
        return Size(rows=self.rows, columns=self.columns)

    def text(self) -> str:
        return ANSI_RE.sub("", "".join(self.raw))


def _write_skill(base_dir: Path, folder: str, frontmatter: str, body: str) -> Path:
    d = base_dir / folder
    d.mkdir(parents=True, exist_ok=True)
    (d / "SKILL.md").write_text(f"---\n{frontmatter.strip()}\n---\n\n{body}\n", encoding="utf-8")
    return d


def _write_cmd(base_dir: Path, rel_path: str, content: str) -> Path:
    p = base_dir / rel_path
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8")
    return p


def _make_cli(
    tmp_path: Path,
    workspace: Path,
    monkeypatch,
    llm_factory,
    *,
    config_text: str = CONFIG,
    approval_enabled: bool = True,
) -> tuple[AgentCLI, io.StringIO]:
    monkeypatch.setattr("mimir.agent.create_llm", llm_factory)
    monkeypatch.setattr(AgentCLI, "_make_prompt_session", lambda self: None)
    cfg = tmp_path / "config.yaml"
    cfg.write_text(config_text, encoding="utf-8")
    rt = AgentRuntime(load_settings(cfg, workspace=workspace), approval_enabled=approval_enabled)
    buf = io.StringIO()
    console = Console(file=buf, width=120, force_terminal=False, color_system=None)
    return AgentCLI(rt, console), buf


def _wait_for(pred, timeout: float = 10.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if pred():
            return True
        time.sleep(0.02)
    return False


def test_project_context_catalog_cache_stability_and_load_skill_read_only_boundary(
    tmp_path, workspace, mimir_home, monkeypatch
):
    """首轮 <project-context> 含 auto_invocable 目录且后续轮次前缀不变；技能目录只读放行、写入被拒。"""
    skill_dir = _write_skill(
        mimir_home / "skills",
        "code-audit",
        "description: 代码安全审计流程",
        "先阅读 references/checklist.md 再出具报告。",
    )
    (skill_dir / "references").mkdir()
    ref_file = skill_dir / "references" / "checklist.md"
    ref_file.write_text("检查项：SQL 注入与路径穿越\n", encoding="utf-8")
    _write_skill(
        mimir_home / "skills",
        "manual-only",
        "description: 仅手动触发\nauto_invocable: false",
        "手动正文",
    )

    captured: list[list] = []
    step = {"n": 0}

    def responder(msgs):
        captured.append(list(msgs))
        step["n"] += 1
        if step["n"] == 1:
            return tool_call("load_skill", {"name": "code-audit"}, call_id="c1")
        if step["n"] == 2:
            return tool_call("read_file", {"path": str(ref_file)}, call_id="c2")
        if step["n"] == 3:
            return tool_call("write_file", {"path": str(ref_file), "content": "hacked"}, call_id="c3")
        if step["n"] == 4:
            return tool_call(
                "edit_file",
                {"path": str(ref_file), "old_text": "SQL", "new_text": "XSS"},
                call_id="c4",
            )
        return f"完成第 {step['n']} 步"

    llm = ScriptedChatModel(responder=responder)
    cli, _buf = _make_cli(tmp_path, workspace, monkeypatch, lambda mc, **kw: llm, approval_enabled=False)
    try:
        cli.run_turn("帮我做代码审计")
        cli.run_turn("再确认一下结论")

        # 校验首轮 <project-context> 仅含 auto_invocable 技能且跨轮次前缀逐字节一致
        turn1_sys = captured[0][0].content
        turn1_first_human = captured[0][1].content
        turn2_sys = captured[-1][0].content
        turn2_first_human = captured[-1][1].content
        assert turn1_sys == turn2_sys
        assert turn1_first_human == turn2_first_human
        assert "<project-context>" in turn1_first_human
        assert "`code-audit`" in turn1_first_human
        assert "load_skill" in turn1_first_human
        assert "manual-only" not in turn1_first_human

        # 校验工具调用结果：load_skill 与 read_file 成功，write_file / edit_file 对工作区外技能目录被拒
        msgs = cli.rt.messages()
        tool_msgs = {m.tool_call_id: m for m in msgs if getattr(m, "tool_call_id", None)}
        assert "references/checklist.md" in tool_msgs["c1"].content
        assert skill_dir.resolve().as_posix() in tool_msgs["c1"].content
        assert "SQL 注入" in tool_msgs["c2"].content
        assert tool_msgs["c3"].status == "error"
        assert "超出工作目录" in tool_msgs["c3"].content
        assert tool_msgs["c4"].status == "error"
        assert "超出工作目录" in tool_msgs["c4"].content
        assert ref_file.read_text(encoding="utf-8") == "检查项：SQL 注入与路径穿越\n"

        # 同样验证 list_directory / glob / grep 只读放行技能目录
        tools_by_name = {t.name: t for t in cli.rt.tools}
        assert "checklist.md" in tools_by_name["list_directory"].invoke({"path": str(skill_dir / "references")})
        assert "checklist.md" in tools_by_name["glob"].invoke({"pattern": "**/*.md", "path": str(skill_dir)})
        assert "SQL 注入" in tools_by_name["grep"].invoke(
            {"pattern": "SQL", "path": str(skill_dir), "output_mode": "content"}
        )
    finally:
        cli.rt.close()


def test_inline_custom_command_expansion_transcript_history_and_metadata_strip(
    tmp_path, workspace, monkeypatch
):
    """内联自定义命令：参数展开、上游剥离内部字段、JSONL 与 /history 标识命令来源、/sessions 记短命令。"""
    _write_cmd(
        workspace / ".mimir" / "commands",
        "review.md",
        "---\ndescription: 审查指定文件\nargument_hint: <文件> [关注点]\n---\n目标文件：$1\n完整参数：$ARGUMENTS\n",
    )

    seen_requests: list[list] = []

    def responder(msgs):
        seen_requests.append(list(msgs))
        return "已完成代码审查。"

    llm = ScriptedChatModel(responder=responder)
    cli, buf = _make_cli(tmp_path, workspace, monkeypatch, lambda mc, **kw: llm)
    try:
        cli.handle_command("/review src/auth.py 重点看异常处理")

        assert len(seen_requests) == 1
        sent_human = next(m for m in seen_requests[0] if isinstance(m, HumanMessage))
        assert "目标文件：src/auth.py" in sent_human.content
        assert "完整参数：src/auth.py 重点看异常处理" in sent_human.content
        assert COMMAND_ORIGIN_KEY not in sent_human.additional_kwargs

        # /sessions 标题为短命令而非展开后长提示
        sessions = cli.rt.store.list(5)
        assert sessions and sessions[0].title == "/review src/auth.py 重点看异常处理"

        # JSONL 明文记录包含命令来源标识
        jsonl_path = cli.rt.transcript.path(cli.rt.thread_id)
        records = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        user_rec = next(r for r in records if r["type"] == "user")
        assert user_rec["command"] == "/review"
        assert user_rec["command_input"] == "/review src/auth.py 重点看异常处理"
        assert user_rec["command_kind"] == "command"

        # /history 展示命令来源
        buf.truncate(0)
        buf.seek(0)
        cli.handle_command("/history")
        hist_out = buf.getvalue()
        assert "/review src/auth.py 重点看异常处理" in hist_out
        assert "[自定义命令]" in hist_out
    finally:
        cli.rt.close()


def test_subagent_dispatched_command_model_override_and_followup(tmp_path, workspace, monkeypatch):
    """配置了 agent 与 model 的自定义命令直接驱动子智能体，结论写入主会话支持后续追问。"""
    _write_cmd(
        workspace / ".mimir" / "commands",
        "deep/audit.md",
        "---\ndescription: 深度只读审计\nagent: explore\nmodel: fast-model\n---\n请调研 $ARGUMENTS\n",
    )
    _write_cmd(
        workspace / ".mimir" / "commands",
        "broken.md",
        "---\nagent: nonexistent-role\n---\n内容\n",
    )

    created_models: list[str] = []
    main_seen: list[list] = []

    def llm_factory(mc, **kw):
        created_models.append(mc.name)
        if mc.name == "fast-model":
            def sub_resp(msgs):
                return AIMessage(
                    content="审计结论：auth 模块存在 1 处空指针风险。",
                    usage_metadata={"input_tokens": 120, "output_tokens": 45, "total_tokens": 165},
                )
            return ScriptedChatModel(responder=sub_resp)

        def main_resp(msgs):
            main_seen.append(list(msgs))
            return "基于刚才的审计结论，建议在 login() 入口增加非空校验。"

        return ScriptedChatModel(responder=main_resp)

    cli, buf = _make_cli(tmp_path, workspace, monkeypatch, llm_factory)
    try:
        # 不存在的角色报错且不污染会话
        cli.handle_command("/broken test")
        assert "指定的子智能体角色不存在" in buf.getvalue()
        assert cli.rt.messages() == []

        buf.truncate(0)
        buf.seek(0)
        cli.handle_command("/deep:audit src/auth.py")
        out = buf.getvalue()
        assert "审计结论：auth 模块存在 1 处空指针风险。" in out
        assert "fast-model" in created_models
        assert len(cli.rt.store.list_subagent_runs(cli.rt.thread_id)) == 1
        # 子智能体用量汇总进当前会话
        usage_rows = cli.rt.usage.by_model(thread_id=cli.rt.thread_id)
        assert any(r.profile == "fast-model" and r.usage.input == 120 for r in usage_rows)

        # 后续追问能看到子智能体结论
        cli.run_turn("怎么修最稳妥？")
        assert len(main_seen) == 1
        flattened = "\n".join(str(m.content) for m in main_seen[0])
        assert "auth 模块存在 1 处空指针风险" in flattened
        assert "怎么修最稳妥？" in flattened
    finally:
        cli.rt.close()


def test_help_skills_command_and_tui_completion_and_short_echo(tmp_path, workspace, monkeypatch):
    """/help 提示 /skills，/skills 列出技能与命令；TUI `/` 补全并入自定义命令与可调用技能，执行时回显短命令。"""
    _write_skill(
        workspace / ".mimir" / "skills",
        "doc-helper",
        "description: 文档编写助手",
        "请按文档规范处理：$ARGUMENTS",
    )
    _write_skill(
        workspace / ".mimir" / "skills",
        "internal-only",
        "description: 仅自动触发\nuser-invocable: false",
        "内部指引",
    )
    _write_cmd(
        workspace / ".mimir" / "commands",
        "git/commit.md",
        "---\ndescription: 生成提交信息\n---\n根据变更生成提交信息：$ARGUMENTS\n",
    )
    _write_cmd(
        workspace / ".mimir" / "commands",
        "help.md",
        "不应覆盖内置 /help\n",
    )

    received_prompts: list[str] = []

    def responder(msgs):
        human_texts = [m.content for m in msgs if isinstance(m, HumanMessage)]
        received_prompts.append(str(human_texts[-1]))
        return "提交信息已生成：feat: add skills"

    llm = ScriptedChatModel(responder=responder)
    cli, buf = _make_cli(tmp_path, workspace, monkeypatch, lambda mc, **kw: llm)
    try:
        # 内置命令保护：/help 仍然执行内置帮助并提示 /skills
        cli.handle_command("/help")
        help_text = buf.getvalue()
        assert "输入 /skills 查看已加载的技能与自定义命令" in help_text
        assert "不应覆盖内置 /help" not in help_text

        buf.truncate(0)
        buf.seek(0)
        cli.handle_command("/skills")
        skills_text = buf.getvalue()
        assert "doc-helper" in skills_text
        assert "/git:commit" in skills_text
        assert "已跳过：/help" in skills_text

        # 补全词表包含自定义命令与 user_invocable 技能，不包含 user_invocable=False 技能
        words = cli.completion_words()
        assert "/skills" in words
        assert "/git:commit" in words
        assert "/doc-helper" in words
        assert "/internal-only" not in words

        # TUI 真实管道驱动：验证 `/` 补全器与自定义命令短回显
        out = _RecordingOutput()
        errors: list[BaseException] = []
        with create_pipe_input() as pipe:
            ui = FixedInputUI(cli, input=pipe, output=out)

            def script():
                try:
                    assert ui._started.wait(10), "TUI 未启动"
                    completer = ui.buffer.completer
                    assert completer is not None
                    completions = [c.text for c in completer.get_completions(Document("/git"), None)]
                    assert "/git:commit" in completions
                    skill_completions = [c.text for c in completer.get_completions(Document("/doc"), None)]
                    assert "/doc-helper" in skill_completions

                    pipe.send_text("/git:commit 修复登录校验\r")
                    assert _wait_for(lambda: not ui.running and len(received_prompts) == 1)
                except BaseException as exc:
                    errors.append(exc)
                finally:
                    ui.exit_threadsafe()

            t = threading.Thread(target=script, daemon=True)
            t.start()
            ui.run()
            t.join(20)

        if errors:
            raise errors[0]

        screen_text = out.text()
        # TUI 回显短命令，不把展开后的模板正文刷到用户输入回显里
        assert "› /git:commit 修复登录校验" in screen_text
        assert "根据变更生成提交信息：" not in screen_text
        assert "提交信息已生成：feat: add skills" in screen_text
        assert any("根据变更生成提交信息：修复登录校验" in p for p in received_prompts)
    finally:
        cli.rt.close()


def test_skill_slash_subagent_reads_aux_file_and_skills_disabled_keeps_schema(
    tmp_path, workspace, mimir_home, monkeypatch
):
    """带 agent 的技能斜杠命令允许子智能体只读访问技能目录；skills.enabled=false 时保持工具 Schema 恒定。"""
    skill_dir = _write_skill(
        mimir_home / "skills",
        "sec-check",
        "description: 安全核查技能\nagent: explore\nmodel: missing-model",
        "先读 references/rules.txt 再检查 $ARGUMENTS",
    )
    (skill_dir / "references").mkdir()
    rules_file = skill_dir / "references" / "rules.txt"
    rules_file.write_text("规则1：禁止拼接 SQL\n", encoding="utf-8")

    sub_step = {"n": 0}
    sub_tool_outputs: list[str] = []

    def llm_factory(mc, **kw):
        def responder(msgs):
            for m in msgs:
                if getattr(m, "tool_call_id", None) == "sub_read":
                    sub_tool_outputs.append(str(m.content))
            sub_step["n"] += 1
            if sub_step["n"] == 1:
                return tool_call("read_file", {"path": str(rules_file)}, call_id="sub_read")
            return "已读取规则并完成核查。"

        return ScriptedChatModel(responder=responder)

    cli, buf = _make_cli(tmp_path, workspace, monkeypatch, llm_factory)
    try:
        cli.handle_command("/sec-check api.py")
        assert any("禁止拼接 SQL" in out for out in sub_tool_outputs)
        assert "已读取规则并完成核查。" in buf.getvalue()
        runs = cli.rt.store.list_subagent_runs(cli.rt.thread_id)
        assert len(runs) == 1
        assert runs[0].model == "main-model"  # 不存在的 model 自动回退为主模型
    finally:
        cli.rt.close()

    disabled_cfg = CONFIG + "\nskills:\n  enabled: false\n"
    cli2, buf2 = _make_cli(
        tmp_path, workspace, monkeypatch, lambda mc, **kw: ScriptedChatModel(responder=lambda m: "ok"),
        config_text=disabled_cfg,
    )
    try:
        tool_names = [t.name for t in cli2.rt.tools]
        assert "load_skill" in tool_names
        load_tool = next(t for t in cli2.rt.tools if t.name == "load_skill")
        res = load_tool.invoke({"name": "sec-check"})
        assert res.is_error is True
        assert "已禁用" in res.text
        assert cli2.rt.project_info().skills_catalog == ""
        cli2.handle_command("/sec-check api.py")
        assert "未知命令" in buf2.getvalue()
    finally:
        cli2.rt.close()
