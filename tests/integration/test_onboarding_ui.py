"""用真实按键驱动配置界面，网络请求使用可控的本地替身。"""
from __future__ import annotations

import io
import sys
import threading
import time
from types import SimpleNamespace

import pytest
import yaml
from prompt_toolkit.data_structures import Size
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.history import InMemoryHistory
from prompt_toolkit.output import DummyOutput
from rich.console import Console

from mimir import onboarding_ui
from mimir import cli as cli_module
from mimir.branding import short_path
from mimir.config import load_settings
from mimir.onboarding_ui import OnboardingUI
from mimir.tui import FixedInputUI
from tests.fakes import ScriptedChatModel

UP, DOWN, RIGHT, ESC = "\x1b[A", "\x1b[B", "\x1b[C", "\x1b"
KEY = "sk-onboarding-test"
URL = "https://relay.example.com/v1"


class RecordingOutput(DummyOutput):
    def __init__(self, rows=30, columns=100):
        self.rows, self.columns = rows, columns
        self.raw: list[str] = []

    def write(self, data):
        self.raw.append(data)

    def write_raw(self, data):
        self.raw.append(data)

    def get_size(self):
        return Size(rows=self.rows, columns=self.columns)


def wait_for(condition):
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        if condition():
            return
        time.sleep(0.01)
    assert condition(), "界面未进入预期状态"


def screen_text(ui):
    screen = ui.app.renderer.last_rendered_screen
    if screen is None:
        return ""
    return "\n".join("".join(screen.data_buffer[y][x].char for x in range(ui.app.output.get_size().columns))
                     for y in range(screen.height))


def send(ui, pipe, keys, step):
    pipe.send_text(keys)
    wait_for(lambda: ui.step == step)


PROVIDER = "阿里云百炼"


def connect(ui, pipe, protocol=0, name=PROVIDER):
    send(ui, pipe, name + "\r", "url")
    send(ui, pipe, URL + "\r", "key")
    send(ui, pipe, KEY + "\r", "protocol")
    pipe.send_text(DOWN * protocol + "\r")
    wait_for(lambda: ui.step in {"models", "fetch_error"})


def drive(script, *, output=None, **kwargs):
    out = output or RecordingOutput()
    console = Console(file=io.StringIO(), width=out.columns, color_system=None)
    errors = []
    with create_pipe_input() as pipe:
        ui = OnboardingUI(console, input=pipe, output=out, **kwargs)

        def run_script():
            try:
                assert ui._started.wait(5)
                script(ui, pipe)
            except BaseException as exc:
                errors.append(exc)
            finally:
                if not ui.exiting:
                    ui._loop.call_soon_threadsafe(ui._cancel)

        worker = threading.Thread(target=run_script, daemon=True)
        worker.start()
        result = ui.run()
        worker.join(6)
    if errors:
        raise errors[0]
    assert not worker.is_alive()
    return ui, result, "".join(out.raw) + console.file.getvalue()


@pytest.fixture(autouse=True)
def fake_service(monkeypatch):
    from mimir.providers import provider_env_key

    monkeypatch.setattr(onboarding_ui, "list_models", lambda *a, **kw: ["deepseek-chat", "gpt-5"])
    for name in (
        "MIMIR_DEEPSEEK_CHAT_API_KEY",
        "MIMIR_GPT_5_API_KEY",
        "MIMIR_DEEPSEEK_CHAT_2_API_KEY",
        provider_env_key(PROVIDER),
        provider_env_key("中转站B"),
        provider_env_key("OpenAI官方"),
    ):
        monkeypatch.delenv(name, raising=False)


@pytest.mark.parametrize("rows,columns", [(24, 80), (30, 120)])
def test_first_frame_has_brand_workspace_and_input(mimir_home, workspace, rows, columns):
    def script(ui, pipe):
        wait_for(lambda: ui.app.renderer.last_rendered_screen is not None)
        frame = screen_text(ui)
        assert "输入提供商名称" in frame, frame
        assert "Mimir" in frame
        assert short_path(workspace) in "".join(line.strip() for line in frame.splitlines()), frame
        assert "欢迎使用 Mimir" in frame and "请输入提供商名称" in frame
        assert "› " in frame and "连接服务 1/3" in frame
        assert "Ctrl+C 取消" in frame
        assert ui.app.renderer.last_rendered_screen.height <= rows
        pipe.send_text(ESC)
        wait_for(lambda: ui.exiting)

    _ui, result, _text = drive(script, workspace=workspace, output=RecordingOutput(rows, columns))
    assert result == 1 and not mimir_home.exists()


@pytest.mark.parametrize("protocol", [0, 1, 2])
def test_multi_model_configuration_and_default(mimir_home, workspace, protocol):
    def script(ui, pipe):
        connect(ui, pipe, protocol)
        # 勾选第一个模型并调整推理，OpenAI 兼容时同时打开思考内容。
        keys = " " + DOWN + RIGHT
        keys += DOWN + RIGHT + DOWN * 2 if protocol == 0 else DOWN * 2
        keys += " \t"
        send(ui, pipe, keys, "default")
        assert len(ui.specs) == 2
        assert ui.specs[0].entry.get("reasoning_content", False) == (protocol == 0)
        send(ui, pipe, DOWN + "\r", "confirm")
        wait_for(lambda: "保存并开始对话" in screen_text(ui))
        assert not mimir_home.exists()
        pipe.send_text("\r")
        wait_for(lambda: ui.saved)

    _ui, result, text = drive(script, workspace=workspace, start_chat=True)
    assert result == 0 and KEY not in text
    raw = yaml.safe_load((mimir_home / "config.yaml").read_text(encoding="utf-8"))
    assert PROVIDER in raw["providers"]
    assert raw["agent"]["default_model"] == "gpt-5"
    assert raw["models"]["deepseek-chat"]["provider_name"] == PROVIDER
    assert raw["models"]["deepseek-chat"]["reasoning"] == "low"
    assert KEY not in (mimir_home / "config.yaml").read_text(encoding="utf-8")
    settings = load_settings(workspace=workspace)
    assert settings.models["gpt-5"].api_key == KEY
    assert settings.models["gpt-5"].provider_name == PROVIDER
    if protocol == 1:
        assert settings.models["gpt-5"].extra["use_responses_api"] is True
    if protocol == 2:
        assert settings.models["gpt-5"].provider == "anthropic"
        assert settings.models["gpt-5"].max_tokens == 8192
    assert "保存并开始对话" in text


def test_init_keeps_existing_configuration(mimir_home):
    mimir_home.mkdir()
    original = {"models": {"deepseek-chat": {"provider": "openai", "model": "old", "api_key": "old-key"}},
                "agent": {"default_model": "deepseek-chat", "recursion_limit": 71},
                "tools": {"disabled": ["run_shell"]}}
    (mimir_home / "config.yaml").write_text(yaml.safe_dump(original), encoding="utf-8")
    (mimir_home / ".env").write_text("# existing\nOTHER=preserve\n", encoding="utf-8")

    def script(ui, pipe):
        connect(ui, pipe)
        send(ui, pipe, " \t", "default")
        assert ui.specs[0].name == "deepseek-chat-2"
        send(ui, pipe, "\r", "confirm")
        wait_for(lambda: "保存配置" in screen_text(ui))
        assert "保存并开始对话" not in screen_text(ui)
        pipe.send_text("\r")
        wait_for(lambda: ui.saved)

    _ui, result, _text = drive(script)
    assert result == 0
    raw = yaml.safe_load((mimir_home / "config.yaml").read_text(encoding="utf-8"))
    assert raw["models"]["deepseek-chat"] == original["models"]["deepseek-chat"]
    assert raw["agent"] == {"default_model": "deepseek-chat-2", "recursion_limit": 71}
    assert raw["tools"] == original["tools"]
    assert (mimir_home / ".env").read_text(encoding="utf-8").startswith("# existing\nOTHER=preserve\n")


@pytest.mark.parametrize("cancel_step", ["name", "url", "key", "protocol", "models", "default", "confirm"])
def test_cancel_leaves_existing_files_untouched(mimir_home, cancel_step):
    mimir_home.mkdir()
    cfg, env = mimir_home / "config.yaml", mimir_home / ".env"
    cfg.write_text("models: {}\n# unchanged\n", encoding="utf-8")
    env.write_text("KEEP=original\n", encoding="utf-8")

    def script(ui, pipe):
        if cancel_step != "name":
            send(ui, pipe, PROVIDER + "\r", "url")
        if cancel_step not in {"name", "url"}:
            send(ui, pipe, URL + "\r", "key")
        if cancel_step not in {"name", "url", "key"}:
            send(ui, pipe, KEY + "\r", "protocol")
        if cancel_step in {"models", "default", "confirm"}:
            send(ui, pipe, "\r", "models")
        if cancel_step in {"default", "confirm"}:
            send(ui, pipe, " \t", "default")
        if cancel_step == "confirm":
            send(ui, pipe, "\r", "confirm")
        pipe.send_text("\x03")
        wait_for(lambda: ui.exiting)

    _ui, result, text = drive(script)
    assert result == 1 and KEY not in text
    assert cfg.read_text(encoding="utf-8") == "models: {}\n# unchanged\n"
    assert env.read_text(encoding="utf-8") == "KEEP=original\n"


def test_back_preserves_inputs_and_selection_without_key_history(mimir_home):
    def script(ui, pipe):
        send(ui, pipe, PROVIDER + "\r", "url")
        send(ui, pipe, URL + "\r", "key")
        pipe.send_text(KEY)
        wait_for(lambda: ui.buffer.text == KEY)
        wait_for(lambda: "*" * len(KEY) in screen_text(ui))
        assert KEY not in screen_text(ui)
        send(ui, pipe, ESC, "url")
        assert ui.buffer.text == URL
        assert not ui.buffer._undo_stack
        send(ui, pipe, ESC, "name")
        assert ui.buffer.text == PROVIDER
        send(ui, pipe, "\r", "url")
        send(ui, pipe, "\r", "key")
        assert ui.buffer.text == KEY
        assert not ui.buffer.history.get_strings()
        send(ui, pipe, "\r", "protocol")
        send(ui, pipe, "\r", "models")
        send(ui, pipe, " \t", "default")
        send(ui, pipe, "\r", "confirm")
        send(ui, pipe, ESC, "default")
        send(ui, pipe, ESC, "models")
        assert ui.rows[0].checked
        send(ui, pipe, ESC, "protocol")
        send(ui, pipe, "\r", "models")
        assert ui.rows[0].checked

    _ui, result, text = drive(script)
    assert result == 1 and KEY not in text and not mimir_home.exists()


def test_fetch_failure_retry_and_manual_models(mimir_home, monkeypatch):
    calls = []

    def unavailable(*args, **kwargs):
        calls.append(args)
        raise RuntimeError("service rejected " + KEY)

    monkeypatch.setattr(onboarding_ui, "list_models", unavailable)

    def script(ui, pipe):
        connect(ui, pipe)
        assert ui.step == "fetch_error"
        assert KEY not in ui.fetch_error
        send(ui, pipe, "\r", "fetch_error")
        wait_for(lambda: len(calls) == 2 and not ui.busy)
        send(ui, pipe, DOWN * 2 + "\r", "manual")
        pipe.send_text(",，\r")
        wait_for(lambda: bool(ui.error))
        send(ui, pipe, "\x15custom/one，custom-two, custom/one\r", "models")
        assert [r.model_id for r in ui.rows] == ["custom/one", "custom-two"]
        send(ui, pipe, ESC, "manual")
        assert "custom/one" in ui.buffer.text
        send(ui, pipe, "\r", "models")
        send(ui, pipe, " \t", "default")
        send(ui, pipe, "\r", "confirm")
        pipe.send_text("\r")
        wait_for(lambda: ui.saved)

    _ui, result, text = drive(script)
    assert result == 0 and KEY not in text
    raw = yaml.safe_load((mimir_home / "config.yaml").read_text(encoding="utf-8"))
    assert raw["agent"]["default_model"] == "custom-one"


def test_fetch_failure_can_edit_connection(monkeypatch):
    monkeypatch.setattr(onboarding_ui, "list_models", lambda *a, **kw: [])

    def script(ui, pipe):
        connect(ui, pipe)
        send(ui, pipe, DOWN + "\r", "url")
        assert ui.buffer.text == URL
        send(ui, pipe, "\x15https://other.example.com/v1\r", "key")
        assert ui.buffer.text == KEY
        send(ui, pipe, "\r", "protocol")
        assert ui.base_url == "https://other.example.com/v1"

    drive(script)


@pytest.mark.parametrize("action", [ESC, "\x03"])
def test_fetch_wait_is_responsive_and_late_result_is_ignored(monkeypatch, action):
    started, release, returned = threading.Event(), threading.Event(), threading.Event()

    def slow(*args, **kwargs):
        started.set()
        assert release.wait(5)
        returned.set()
        return ["late-model"]

    monkeypatch.setattr(onboarding_ui, "list_models", slow)

    def script(ui, pipe):
        send(ui, pipe, PROVIDER + "\r", "url")
        send(ui, pipe, URL + "\r", "key")
        send(ui, pipe, KEY + "\r", "protocol")
        send(ui, pipe, "\r", "fetch")
        assert started.wait(3)
        try:
            pipe.send_text(action)
            wait_for(lambda: ui.step == "protocol" if action == ESC else ui.exiting)
            request_id = ui._request_id
            release.set()
            assert returned.wait(3)
            if action == ESC:
                # 用下一次界面输入确认旧请求完成后仍能操作，且没有前进到模型列表。
                send(ui, pipe, ESC, "key")
                assert ui._request_id > request_id and not ui.rows
        finally:
            release.set()

    _ui, result, _text = drive(script)
    assert result == 1


def test_model_connection_test_failure_retest_and_setting_invalidation():
    calls = []

    def tester(mc):
        calls.append(mc)
        if len(calls) == 1:
            raise RuntimeError("unauthorized: " + KEY)

    def script(ui, pipe):
        connect(ui, pipe)
        pipe.send_text(" " + DOWN * 3 + "\r")
        wait_for(lambda: ui.rows[0].tested is not None)
        assert ui.rows[0].tested.startswith("error:") and KEY not in ui.rows[0].tested
        pipe.send_text("\r")
        wait_for(lambda: ui.rows[0].tested.startswith("ok:"))
        assert ui.cursor == 3
        pipe.send_text(UP * 2 + RIGHT)
        wait_for(lambda: ui.rows[0].reasoning == "low")
        assert ui.rows[0].tested is None

    _ui, _result, text = drive(script, tester=tester)
    assert len(calls) == 2 and calls[0].api_key == KEY and calls[0].base_url == URL
    assert KEY not in text


def test_connection_test_can_be_cancelled_without_waiting():
    started, release = threading.Event(), threading.Event()

    def tester(mc):
        started.set()
        assert release.wait(5)

    def script(ui, pipe):
        connect(ui, pipe)
        pipe.send_text(" " + DOWN * 3 + "\r")
        assert started.wait(3)
        try:
            send(ui, pipe, ESC, "protocol")
            release.set()
            send(ui, pipe, ESC, "key")
            assert ui.rows[0].tested is None
        finally:
            release.set()

    _ui, result, _text = drive(script, tester=tester)
    assert result == 1


def test_model_selection_can_continue_after_pending_test_finishes():
    started, release = threading.Event(), threading.Event()

    def tester(mc):
        started.set()
        assert release.wait(5)

    def script(ui, pipe):
        connect(ui, pipe)
        pipe.send_text(" " + DOWN * 3 + "\r")
        assert started.wait(3)
        try:
            pipe.send_text("\t")
            wait_for(lambda: bool(ui.error))
            assert ui.step == "models"
            release.set()
            wait_for(lambda: ui.rows[0].tested is not None)
            assert not ui.error
            send(ui, pipe, "\t", "default")
        finally:
            release.set()

    drive(script, tester=tester)


def test_long_model_list_scrolls_at_80_by_24(monkeypatch):
    ids = [f"模型-{i}-" + "long-model-name-" * 4 for i in range(50)]
    monkeypatch.setattr(onboarding_ui, "list_models", lambda *a, **kw: ids)

    def script(ui, pipe):
        connect(ui, pipe)
        pipe.send_text(DOWN * 49)
        wait_for(lambda: ui.cursor == 49)
        wait_for(lambda: "模型-49" in screen_text(ui))
        frame = screen_text(ui)
        assert "请选择要添加的模型" in frame
        assert "Tab 继续" in frame and "Ctrl+C 取消" in frame and "› " in frame
        assert ui.app.renderer.last_rendered_screen.height <= 24
        assert ui.list_window.vertical_scroll > 0
        pipe.send_text(" \t")
        wait_for(lambda: ui.step == "default")
        assert ui.specs[0].entry["model"] == ids[49]

    drive(script, output=RecordingOutput(24, 80))


def test_empty_selection_stays_in_list():
    def script(ui, pipe):
        connect(ui, pipe)
        pipe.send_text("\t")
        wait_for(lambda: bool(ui.error))
        assert ui.step == "models" and "至少选择一个" in ui.error

    drive(script)


def test_first_run_enters_chat_with_one_runtime_and_one_banner(monkeypatch, workspace, mimir_home):
    output = RecordingOutput()
    console = Console(file=io.StringIO(), width=100, color_system=None)
    history = InMemoryHistory()
    monkeypatch.setattr(cli_module, "Console", lambda: console)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
    monkeypatch.setattr(cli_module.AgentCLI, "_make_prompt_session", lambda self: SimpleNamespace(history=history))
    model = ScriptedChatModel(responder=lambda messages: "首条回复")
    monkeypatch.setattr("mimir.agent.create_llm", lambda *args, **kwargs: model)
    runtimes, onboarding, chats, errors = [], [], [], []
    create_runtime = cli_module._create_runtime

    def runtime_factory(*args):
        runtime = create_runtime(*args)
        runtimes.append(runtime)
        return runtime

    monkeypatch.setattr(cli_module, "_create_runtime", runtime_factory)
    with create_pipe_input() as pipe:
        def onboarding_factory(*args, **kwargs):
            ui = OnboardingUI(*args, input=pipe, output=output, **kwargs)
            onboarding.append(ui)
            return ui

        def chat_factory(cli):
            ui = FixedInputUI(cli, input=pipe, output=output)
            chats.append(ui)
            return ui

        monkeypatch.setattr(onboarding_ui, "OnboardingUI", onboarding_factory)
        monkeypatch.setattr("mimir.tui.FixedInputUI", chat_factory)

        def script():
            try:
                wait_for(lambda: bool(onboarding) and onboarding[0]._started.is_set())
                ui = onboarding[0]
                connect(ui, pipe)
                send(ui, pipe, " \t", "default")
                send(ui, pipe, "\r", "confirm")
                pipe.send_text("\r")
                wait_for(lambda: bool(chats) and chats[0]._started.is_set())
                pipe.send_text("第一条消息\r")
                assert chats[0].wait_idle(1)
                pipe.send_text("/exit\r")
                wait_for(lambda: chats[0].exiting)
            except BaseException as exc:
                errors.append(exc)
                if chats:
                    chats[0].exit_threadsafe()
                elif onboarding and not onboarding[0].exiting:
                    onboarding[0]._loop.call_soon_threadsafe(onboarding[0]._cancel)

        worker = threading.Thread(target=script, daemon=True)
        worker.start()
        result = cli_module.main(["-w", str(workspace)])
        worker.join(6)
    if errors:
        raise errors[0]
    assert result == 0 and len(runtimes) == 1
    assert console.file.getvalue().count("Mimir v") == 1
    assert "已保存" in console.file.getvalue()
    assert "首条回复" in "".join(output.raw)
    assert history.get_strings() == ["第一条消息", "/exit"]
    for path in (mimir_home / "data").rglob("*.jsonl"):
        assert KEY not in path.read_text(encoding="utf-8")


@pytest.mark.parametrize("argv,stdin_tty,stdout_tty", [
    (["-p", "你好"], True, True), (["-p", ""], True, True),
    ([], False, True), ([], True, False), (["init"], False, True),
])
def test_noninteractive_without_configuration_never_starts_ui(
    monkeypatch, capsys, argv, stdin_tty, stdout_tty,
):
    monkeypatch.setattr(sys.stdin, "isatty", lambda: stdin_tty)
    monkeypatch.setattr(sys.stdout, "isatty", lambda: stdout_tty)

    def unexpected_ui(*args, **kwargs):
        pytest.fail("非交互调用不应启动配置界面")

    monkeypatch.setattr(onboarding_ui, "OnboardingUI", unexpected_ui)
    assert cli_module.main(argv) == 1
    assert "mimir init" in capsys.readouterr().out


def test_version_doctor_and_import_bypass_ui(monkeypatch, tmp_path):
    def unexpected_ui(*args, **kwargs):
        pytest.fail("该命令不应启动交互界面")

    monkeypatch.setattr(onboarding_ui, "OnboardingUI", unexpected_ui)
    with pytest.raises(SystemExit) as exc:
        cli_module.main(["--version"])
    assert exc.value.code == 0
    assert cli_module.main(["doctor", "--offline"]) == 1
    src = tmp_path / "legacy"
    src.mkdir()
    (src / "config.yaml").write_text("models:\n  old: {provider: openai, model: old, api_key: old-key}\n",
                                     encoding="utf-8")
    monkeypatch.delenv("MIMIR_OLD_API_KEY", raising=False)
    assert cli_module.main(["init", "--import", str(src)]) == 0


@pytest.mark.parametrize("pick_new", [False, True])
def test_in_chat_mode_keeps_default_and_supports_switch_choice(mimir_home, pick_new):
    mimir_home.mkdir()
    original = {
        "providers": {
            "已有服务": {
                "protocol": "openai_compat",
                "base_url": "https://old.example.com/v1",
                "api_key": "sk-old",
            },
        },
        "agent": {"default_model": "old-model"},
        "models": {"old-model": {"provider_name": "已有服务", "model": "old-model"}},
    }
    (mimir_home / "config.yaml").write_text(yaml.safe_dump(original, allow_unicode=True), encoding="utf-8")

    def script(ui, pipe):
        wait_for(lambda: ui.app.renderer.last_rendered_screen is not None)
        frame = screen_text(ui)
        assert "添加模型提供商" in frame
        assert "███╗" not in frame  # 对话内模式隐藏重复的大号 Banner
        # 重复提供商名称被原地拦截
        pipe.send_text("已有服务\r")
        wait_for(lambda: "已存在" in ui.error)
        assert ui.step == "name"
        # 改填新名称继续
        pipe.send_text("\x15中转站B\r")
        wait_for(lambda: ui.step == "url")
        send(ui, pipe, URL + "\r", "key")
        send(ui, pipe, KEY + "\r", "protocol")
        pipe.send_text("\r")
        wait_for(lambda: ui.step == "models")
        send(ui, pipe, " \t", "switch")
        wait_for(lambda: "保持当前模型（old-model）" in screen_text(ui))
        if pick_new:
            send(ui, pipe, DOWN + "\r", "confirm")
        else:
            send(ui, pipe, "\r", "confirm")
        wait_for(lambda: "保存提供商" in screen_text(ui))
        pipe.send_text("\r")
        wait_for(lambda: ui.saved)

    out = RecordingOutput()
    console = Console(file=io.StringIO(), width=out.columns, color_system=None)
    errors = []
    with create_pipe_input() as pipe:
        ui = OnboardingUI(console, mode="in_chat", current_model="old-model", input=pipe, output=out)

        def run_script():
            try:
                assert ui._started.wait(5)
                script(ui, pipe)
            except BaseException as exc:
                errors.append(exc)
            finally:
                if not ui.exiting:
                    ui._loop.call_soon_threadsafe(ui._cancel)

        worker = threading.Thread(target=run_script, daemon=True)
        worker.start()
        res = ui.run_result()
        worker.join(6)
    if errors:
        raise errors[0]
    assert res.saved is True
    assert res.provider_name == "中转站B"
    assert res.model_names == ["deepseek-chat"]
    assert res.selected_model == ("deepseek-chat" if pick_new else None)
    raw = yaml.safe_load((mimir_home / "config.yaml").read_text(encoding="utf-8"))
    assert raw["agent"]["default_model"] == "old-model"  # 对话内添加不改启动默认模型
    assert set(raw["providers"]) == {"已有服务", "中转站B"}
    assert "deepseek-chat" in raw["models"]
