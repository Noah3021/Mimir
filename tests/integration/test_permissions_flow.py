"""端到端权限系统集成测试：/permissions、热重载、四态模式、审批框落盘与安全拦截。"""
from __future__ import annotations

import io

import yaml
from rich.console import Console

from mimir import agent, config
from mimir import cli as cli_mod
from mimir.commands import BUILTIN_COMMANDS
from mimir.permissions import local_settings_path, project_settings_path
from tests.fakes import ScriptedChatModel, tool_call
from tests.integration.test_tui import answer_approval, drive

BASE_CONFIG = """
agent:
  name: Mimir
  system_prompt: "测试 {tools}"
  default_model: m1
models:
  m1:
    model: fake
    api_key: k
tools:
  require_approval: [write_file, edit_file, multi_edit, run_shell]
  shell:
    blocked_patterns:
      - "rm -rf /"
memory:
  db_path: data/sessions.db
  transcripts:
    enabled: false
  snapshots:
    enabled: false
cli:
  stream: false
  show_usage: false
logging:
  file: null
"""


def _make_cli(tmp_path, workspace, monkeypatch, model):
    home = tmp_path / "mimir_home"
    home.mkdir(exist_ok=True)
    monkeypatch.setenv("MIMIR_HOME", str(home))
    cfg_path = home / "config.yaml"
    cfg_path.write_text(BASE_CONFIG, encoding="utf-8")
    settings = config.load_settings(cfg_path, workspace=workspace)
    monkeypatch.setattr(agent, "create_llm", lambda mc, **kw: model)
    rt = agent.AgentRuntime(settings)
    buf = io.StringIO()
    console = Console(file=buf, width=140, force_terminal=False, color_system=None)
    app = cli_mod.AgentCLI(rt, console=console)
    return app, buf


def test_permissions_command_display_reload_and_builtin_registration(tmp_path, workspace, monkeypatch):
    assert "permissions" in BUILTIN_COMMANDS

    proj = project_settings_path(workspace)
    proj.parent.mkdir(parents=True, exist_ok=True)
    proj.write_text(
        yaml.safe_dump({
            "permissions": {
                "allow": ["run_shell(pytest*)"],
                "ask": ["run_shell(git push*)"],
                "deny": ["read_file(.env*)"],
            }
        }),
        encoding="utf-8",
    )

    model = ScriptedChatModel(script=["ok"])
    app, buf = _make_cli(tmp_path, workspace, monkeypatch, model)
    try:
        assert "/permissions" in app.completion_words()

        app.handle_command("/permissions")
        out = buf.getvalue()
        assert "当前运行模式" in out
        assert "run_shell(pytest*)" in out
        assert "run_shell(git push*)" in out
        assert "read_file(.env*)" in out
        assert "project" in out

        # 修改项目 settings.yaml 后执行 /permissions reload 热加载
        buf.truncate(0)
        buf.seek(0)
        proj.write_text(
            yaml.safe_dump({
                "permissions": {
                    "allow": ["run_shell(pytest*)", "run_shell(ruff check*)"],
                    "deny": ["read_file(.env*)"],
                }
            }),
            encoding="utf-8",
        )
        app.handle_command("/permissions reload")
        assert "已重新加载权限规则" in buf.getvalue()
        assert app.rt.approval.evaluate("run_shell", {"command": "ruff check ."}).decision == "allow"

        # 回答期间禁止 reload
        buf.truncate(0)
        buf.seek(0)
        app._runner = object()
        try:
            app.handle_command("/permissions reload")
            assert "回答期间不能重新加载权限规则" in buf.getvalue()
        finally:
            app._runner = None

        # 未知子参数提示用法
        buf.truncate(0)
        buf.seek(0)
        app.handle_command("/permissions unknown")
        assert "用法" in buf.getvalue()
    finally:
        app.rt.close()


def test_line_cli_project_allow_option_persists_and_reloads(tmp_path, workspace, monkeypatch):
    model = ScriptedChatModel(script=[
        tool_call("write_file", {"path": "src/one.txt", "content": "1"}, "c1"),
        "写完第一份",
        tool_call("write_file", {"path": "src/two.txt", "content": "2"}, "c2"),
        "写完第二份",
    ])
    app, buf = _make_cli(tmp_path, workspace, monkeypatch, model)
    prompts: list[str] = []

    def fake_input(prompt=""):
        prompts.append(str(prompt))
        return "p"

    app.console.input = fake_input  # type: ignore[method-assign]
    try:
        app.run_turn("写 src/one.txt")
        assert len(prompts) == 1
        assert "write_file(src/**)" in prompts[0]
        assert (workspace / "src" / "one.txt").read_text(encoding="utf-8") == "1"

        local_file = local_settings_path(workspace)
        assert local_file.is_file()
        assert "write_file(src/**)" in yaml.safe_load(local_file.read_text(encoding="utf-8"))["permissions"]["allow"]

        # 下一轮写 src/two.txt 直接命中新规则，不再弹窗
        app.run_turn("写 src/two.txt")
        assert len(prompts) == 1
        assert (workspace / "src" / "two.txt").read_text(encoding="utf-8") == "2"
    finally:
        app.rt.close()


def test_tui_approval_modal_project_always_allow_writes_local_settings(tmp_path, workspace, monkeypatch):
    model = ScriptedChatModel(script=[
        tool_call("write_file", {"path": "src/first.txt", "content": "hello"}, "c1"),
        "第一轮结束",
        tool_call("write_file", {"path": "src/second.txt", "content": "world"}, "c2"),
        "第二轮结束",
    ])
    app, _ = _make_cli(tmp_path, workspace, monkeypatch, model)
    try:
        # 选项 3 = 本项目始终允许 write_file(src/**)
        def second_turn(ui, pipe):
            pipe.send_text("再写第二个文件\r")
            assert ui.wait_idle(2)

        text = drive(app, answer_approval("3"), second_turn)
        assert "已将 write_file(src/**) 写入 .mimir/settings.local.yaml" in text
        assert (workspace / "src" / "first.txt").read_text(encoding="utf-8") == "hello"
        assert (workspace / "src" / "second.txt").read_text(encoding="utf-8") == "world"
        assert "第二轮结束" in text
        local_file = local_settings_path(workspace)
        assert "write_file(src/**)" in yaml.safe_load(local_file.read_text(encoding="utf-8"))["permissions"]["allow"]
    finally:
        app.rt.close()


def test_four_state_modes_and_deny_enforcement_end_to_end(tmp_path, workspace, monkeypatch):
    """验证 accept-edits 自动编辑、ask 覆盖 accept-edits、auto 跳过 ask 但 deny 依然强拦截。"""
    proj = project_settings_path(workspace)
    proj.parent.mkdir(parents=True, exist_ok=True)
    proj.write_text(
        yaml.safe_dump({
            "permissions": {
                "ask": ["write_file(pyproject.toml)"],
                "deny": ["write_file(.env*)", "read_file(.env*)"],
            }
        }),
        encoding="utf-8",
    )
    (workspace / ".env").write_text("API_KEY=secret\n", encoding="utf-8")

    model = ScriptedChatModel(script=[
        # 轮 1（accept-edits）：src/ok.py 自动放行，.env 被 deny 拦截，pyproject.toml 命中 ask 弹窗
        tool_call("write_file", {"path": "src/ok.py", "content": "x = 1\n"}, "w_ok"),
        tool_call("write_file", {"path": ".env", "content": "hacked"}, "w_env"),
        tool_call("write_file", {"path": "pyproject.toml", "content": "[project]\n"}, "w_pyp"),
        "accept-edits 完成",
        # 轮 2（auto）：pyproject.toml 自动放行，但 read_file(.env) 与 rm -rf / 依然被 deny 拦截
        tool_call("write_file", {"path": "pyproject.toml", "content": "[project]\nname='x'\n"}, "w_pyp2"),
        tool_call("read_file", {"path": "./src/../.env"}, "r_env"),
        tool_call("run_shell", {"command": "rm -rf /"}, "sh_rm"),
        "auto 完成",
    ])
    app, _ = _make_cli(tmp_path, workspace, monkeypatch, model)
    asked_tools: list[str] = []

    def fake_ask(value: dict):
        asked_tools.append(f"{value['tool']}:{value['args'].get('path', '')}")
        return {"approved": True}, False

    app.approver = fake_ask
    try:
        app.set_mode("accept-edits")
        assert "模式：自动编辑" in app.status_line()
        app.run_turn("在 accept-edits 模式下测试")
        assert (workspace / "src" / "ok.py").read_text(encoding="utf-8") == "x = 1\n"
        assert (workspace / ".env").read_text(encoding="utf-8") == "API_KEY=secret\n"
        assert (workspace / "pyproject.toml").is_file()
        # 只有 pyproject.toml 弹窗，src/ok.py 自动放行，.env 直接 deny
        assert asked_tools == ["write_file:pyproject.toml"]

        app.set_mode("auto")
        app.run_turn("在 auto 模式下测试")
        # auto 模式不再弹窗，但 .env 不可读、rm -rf / 不可执行
        assert asked_tools == ["write_file:pyproject.toml"]
        msgs = [m for m in app.rt.messages() if getattr(m, "tool_call_id", "") in ("r_env", "sh_rm")]
        assert len(msgs) == 2
        assert all(m.status == "error" and "已拒绝" in str(m.content) for m in msgs)
        assert all("API_KEY=secret" not in str(m.content) for m in msgs)
    finally:
        app.rt.close()


def test_config_command_displays_permissions_summary(tmp_path, workspace, monkeypatch):
    model = ScriptedChatModel(script=["ok"])
    app, buf = _make_cli(tmp_path, workspace, monkeypatch, model)
    try:
        app.handle_command("/config")
        out = buf.getvalue()
        assert "权限规则" in out
        assert "deny" in out
        assert "settings.yaml" in out
    finally:
        app.rt.close()
