"""首次配置：默认配置 + 用户配置合并、mimir init 向导（新版：勾选式多模型配置）、--import 导入旧目录、mimir doctor。

conftest 已把 MIMIR_HOME 指向临时目录（fixture: mimir_home），不会碰到本机的 ~/.mimir。
"""
from __future__ import annotations

import io

import pytest
import yaml
from rich.console import Console

from mimir.cli import main
from mimir.config import SetupRequired, deep_merge, load_settings
from mimir.onboarding import Prompter, _sanitize_name, deep_diff, import_legacy, run_doctor, run_init, write_env
from mimir.providers import env_key
from mimir.select import ModelRow


def make_console() -> Console:
    return Console(file=io.StringIO(), width=200, color_system=None)


def scripted(console: Console, *answers: str, fake_api_key: str = "sk-test",
             choices: tuple[int, ...] = (), picks: list[ModelRow] | None = None) -> Prompter:
    """按顺序回答 ask；fake_api_key 固定返回同一个 Key；choices 按顺序回答方向键单选（协议、默认模型）；
    picks 直接作为 model_picker 一体化界面的最终结果（跳过真实界面）。答案用完时报错，便于发现多问了问题。
    """
    it = iter(answers)
    cit = iter(choices)

    def ask(prompt: str) -> str:
        try:
            return next(it)
        except StopIteration:
            raise AssertionError(f"没有准备答案的提问：{prompt}") from None

    def choice_fn(title: str, labels: list[str]) -> int:
        try:
            return next(cit)
        except StopIteration:
            raise AssertionError(f"没有准备答案的选择：{title}（选项：{labels}）") from None

    picker_fn = (lambda title, ids: picks) if picks is not None else None
    return Prompter(console, ask_fn=ask, secret_fn=lambda prompt: fake_api_key,
                     choice_fn=choice_fn, picker_fn=picker_fn)


def ok_tester(mc) -> None:
    return None


def write_user_config(home, data: dict) -> None:
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.yaml").write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")


@pytest.fixture
def restore_env(monkeypatch):
    """write_env 会直接写 os.environ；先用 monkeypatch 占位，测试结束后自动还原。"""

    def _register(*names: str) -> None:
        for n in names:
            monkeypatch.setenv(n, "placeholder")
            monkeypatch.delenv(n)

    return _register


@pytest.fixture
def fake_models(monkeypatch):
    """mock providers.list_models：默认返回固定列表，避免测试发真实网络请求；可在测试内重新设置。"""
    calls = []

    def fake(base_url, api_key, *, protocol="openai_compat", timeout=15.0):
        calls.append((base_url, api_key, protocol))
        return ["gpt-5", "claude-sonnet-5-5"]

    monkeypatch.setattr("mimir.onboarding.list_models", fake)
    fake.calls = calls
    return fake


# ---------------- 配置合并 ----------------
def test_deep_merge_overrides_nested_and_replaces_lists():
    base = {"a": {"x": 1, "y": 2}, "l": [1, 2], "s": "base"}
    merged = deep_merge(base, {"a": {"y": 3, "z": 4}, "l": [9]})
    assert merged == {"a": {"x": 1, "y": 3, "z": 4}, "l": [9], "s": "base"}
    assert base == {"a": {"x": 1, "y": 2}, "l": [1, 2], "s": "base"}  # 不修改原对象


def test_deep_diff_keeps_only_changes():
    assert deep_diff({"a": {"x": 1, "y": 5}, "b": 2}, {"a": {"x": 1, "y": 2}, "b": 2}) == {"a": {"y": 5}}
    assert deep_diff({"a": 1}, {"a": 1}) is None


def test_missing_user_config_requires_setup(mimir_home):
    with pytest.raises(SetupRequired, match="mimir init"):
        load_settings()


def test_user_config_only_overrides_what_it_sets(mimir_home, workspace):
    write_user_config(mimir_home, {
        "agent": {"default_model": "m1", "context": {"window": 64000}},
        "models": {"m1": {"provider": "openai", "model": "x", "api_key": "k"}},
    })
    s = load_settings(workspace=workspace)
    assert s.agent.context.window == 64000
    assert s.agent.context.high == 0.8                      # 未覆盖的项来自默认配置
    assert "{agent_name}" in s.agent.system_prompt
    assert "run_shell" in s.tools.require_approval
    assert s.memory.db_path == (mimir_home / "data" / "sessions.db").resolve()  # 相对用户配置目录


def test_env_key():
    assert env_key("claude") == "MIMIR_CLAUDE_API_KEY"
    assert env_key("qwen-max.2") == "MIMIR_QWEN_MAX_2_API_KEY"


def test_write_env_updates_in_place_and_keeps_other_lines(tmp_path, restore_env):
    restore_env("A", "B")
    p = tmp_path / ".env"
    p.write_text("# 注释\nA=old\nOTHER=1\n", encoding="utf-8")
    write_env(p, {"A": "new", "B": 'has "quote"'})
    lines = p.read_text(encoding="utf-8").splitlines()
    assert lines == ["# 注释", 'A="new"', "OTHER=1", 'B="has \\"quote\\""']


# ---------------- _sanitize_name ----------------
def test_sanitize_name_keeps_legal_model_id():
    assert _sanitize_name("gpt-4o-mini", {}) == "gpt-4o-mini"


def test_sanitize_name_replaces_illegal_chars():
    assert _sanitize_name("claude/sonnet.5", {}) == "claude-sonnet-5"


def test_sanitize_name_dedupes_on_conflict():
    assert _sanitize_name("gpt-5", {"gpt-5": {}}) == "gpt-5-2"
    assert _sanitize_name("gpt-5", {"gpt-5": {}, "gpt-5-2": {}}) == "gpt-5-3"


# ---------------- mimir init：Step 1-3 获取模型列表 ----------------
def test_fetch_model_ids_falls_back_to_manual_input_on_failure(mimir_home, restore_env):
    import mimir.onboarding as onboarding_module

    def failing_list_models(base_url, api_key, *, protocol="openai_compat", timeout=15.0):
        raise RuntimeError("404 Not Found")

    old = onboarding_module.list_models
    onboarding_module.list_models = failing_list_models
    try:
        console = make_console()
        p = scripted(console, "gpt-5, claude-sonnet-5-5")  # _fetch_model_ids 只会问一次手动输入
        model_ids = onboarding_module._fetch_model_ids(p, "https://api.relay.com/v1", "sk-test",
                                                        onboarding_module.PROTOCOLS[0])
        assert model_ids == ["gpt-5", "claude-sonnet-5-5"]
        assert "获取模型列表失败" in console.file.getvalue()
    finally:
        onboarding_module.list_models = old


# ---------------- mimir init：完整流程 ----------------
def test_init_first_model(mimir_home, workspace, restore_env, fake_models):
    restore_env("MIMIR_GPT_5_API_KEY")
    console = make_console()
    picks = [ModelRow(model_id="gpt-5", checked=True, reasoning="off")]
    # choices: [0]=协议选 OpenAI 兼容，[0]=默认模型选第 1 个（也是唯一一个）
    p = scripted(console, "https://api.relay.com/v1", choices=(0, 0), picks=picks)
    assert run_init(console, prompter=p, tester=ok_tester) == 0

    raw = yaml.safe_load((mimir_home / "config.yaml").read_text(encoding="utf-8"))
    assert raw["agent"] == {"default_model": "gpt-5"}
    m = raw["models"]["gpt-5"]
    assert m["api_key"] == "${MIMIR_GPT_5_API_KEY}"          # 配置里只有引用，没有真实的 Key
    assert m["model"] == "gpt-5" and m["provider"] == "openai"
    assert m["base_url"] == "https://api.relay.com/v1"
    assert "sk-test" not in (mimir_home / "config.yaml").read_text(encoding="utf-8")
    assert 'MIMIR_GPT_5_API_KEY="sk-test"' in (mimir_home / ".env").read_text(encoding="utf-8")

    s = load_settings(workspace=workspace)                   # 生成的配置能直接加载
    assert s.agent.default_model == "gpt-5"
    assert s.models["gpt-5"].api_key == "sk-test"


def test_init_picks_multiple_models_at_once(mimir_home, restore_env, fake_models):
    restore_env("MIMIR_GPT_5_API_KEY", "MIMIR_CLAUDE_SONNET_5_5_API_KEY")
    console = make_console()
    picks = [
        ModelRow(model_id="gpt-5", checked=True, reasoning="off"),
        ModelRow(model_id="claude-sonnet-5-5", checked=True, reasoning="high", reasoning_content=False),
    ]
    # choices: [0]=协议，[1]=默认模型选第 2 个（claude-sonnet-5-5）
    p = scripted(console, "https://api.relay.com/v1", choices=(0, 1), picks=picks)
    assert run_init(console, prompter=p, tester=ok_tester) == 0

    raw = yaml.safe_load((mimir_home / "config.yaml").read_text(encoding="utf-8"))
    assert set(raw["models"]) == {"gpt-5", "claude-sonnet-5-5"}
    assert raw["agent"]["default_model"] == "claude-sonnet-5-5"
    assert raw["models"]["claude-sonnet-5-5"]["reasoning"] == "high"
    assert "reasoning_content" not in raw["models"]["gpt-5"]  # 默认关闭时不写入这个字段


def test_init_second_run_default_always_comes_from_this_runs_picks(mimir_home, restore_env, fake_models):
    """不管是不是第一次配置，设默认模型始终从本次勾选的模型中选，不会沿用之前的默认模型。"""
    restore_env("MIMIR_DEEPSEEK_CHAT_API_KEY", "MIMIR_GPT_5_API_KEY")
    console = make_console()
    first_picks = [ModelRow(model_id="deepseek-chat", checked=True)]
    run_init(console, prompter=scripted(console, "https://api.relay.com/v1", choices=(0, 0), picks=first_picks),
              tester=ok_tester)

    second_picks = [ModelRow(model_id="gpt-5", checked=True)]
    p2 = scripted(console, "https://api2.relay.com/v1", choices=(0, 0), picks=second_picks)
    assert run_init(console, prompter=p2, tester=ok_tester) == 0

    raw = yaml.safe_load((mimir_home / "config.yaml").read_text(encoding="utf-8"))
    assert set(raw["models"]) == {"deepseek-chat", "gpt-5"}   # 原有模型不受影响
    assert raw["agent"]["default_model"] == "gpt-5"           # 默认模型改成了这次勾选的


def test_init_protocol_responses_adds_use_responses_api(mimir_home, restore_env, fake_models):
    restore_env("MIMIR_GPT_5_API_KEY")
    console = make_console()
    picks = [ModelRow(model_id="gpt-5", checked=True)]
    p = scripted(console, "https://api.relay.com/v1", choices=(1, 0), picks=picks)  # 协议选 1=OpenAI Responses
    run_init(console, prompter=p, tester=ok_tester)
    m = yaml.safe_load((mimir_home / "config.yaml").read_text(encoding="utf-8"))["models"]["gpt-5"]
    assert m["use_responses_api"] is True


def test_init_protocol_anthropic_sets_provider_and_max_tokens(mimir_home, restore_env, fake_models):
    restore_env("MIMIR_CLAUDE_API_KEY")
    console = make_console()
    picks = [ModelRow(model_id="claude", checked=True)]
    p = scripted(console, "https://api.relay.com/v1", choices=(2, 0), picks=picks)  # 协议选 2=Anthropic 兼容
    run_init(console, prompter=p, tester=ok_tester)
    m = yaml.safe_load((mimir_home / "config.yaml").read_text(encoding="utf-8"))["models"]["claude"]
    assert m["provider"] == "anthropic" and m["max_tokens"] == 8192


def test_init_retries_when_nothing_checked(mimir_home, restore_env, fake_models):
    """空格一个都没勾就按 Tab 结束时，model_picker 返回空列表，_configure_models 要求重新选择。"""
    attempts = {"n": 0}
    picks_second = [ModelRow(model_id="gpt-5", checked=True)]

    def picker_fn(title, ids):
        attempts["n"] += 1
        return [] if attempts["n"] == 1 else picks_second

    restore_env("MIMIR_GPT_5_API_KEY")
    console = make_console()
    p = scripted(console, "https://api.relay.com/v1", choices=(0, 0))
    p.picker_fn = picker_fn
    assert run_init(console, prompter=p, tester=ok_tester) == 0
    assert attempts["n"] == 2
    assert "没有勾选任何模型" in console.file.getvalue()


def test_init_cancel_with_ctrl_c(mimir_home):
    console = make_console()

    def interrupt(prompt):
        raise KeyboardInterrupt

    assert run_init(console, prompter=Prompter(console, ask_fn=interrupt), tester=ok_tester) == 1
    assert not (mimir_home / "config.yaml").exists()


def test_configure_models_test_fn_invokes_tester_with_correct_config(mimir_home, restore_env, fake_models,
                                                                      monkeypatch):
    """picker_fn 注入会整段跳过真实的 model_picker，test_fn 这个闭包从没被调用过；
    这里直接拦截 onboarding.model_picker，拿到真实的 test_fn 后手动调用，验证它确实
    用真实 api_key（不是 ${...} 引用）、正确的 base_url/reasoning/reasoning_content 调了 tester。
    """
    import mimir.onboarding as onboarding_module

    restore_env("MIMIR_DEEPSEEK_CHAT_API_KEY")
    console = make_console()
    captured = {}

    def fake_model_picker(title, model_ids, *, test_fn, reasoning_content_keywords=(), picker_fn=None, **kwargs):
        captured["test_fn"] = test_fn
        return [ModelRow(model_id="deepseek-chat", checked=True)]

    monkeypatch.setattr(onboarding_module, "model_picker", fake_model_picker)

    spy_calls = []
    p = scripted(console, "https://api.relay.com/v1", choices=(0, 0))
    assert run_init(console, prompter=p, tester=spy_calls.append) == 0
    assert spy_calls == []  # fake_model_picker 没调用 test_fn，run_init 本身不会测试连接

    test_fn = captured["test_fn"]
    test_fn("deepseek-chat", "high", True)
    assert len(spy_calls) == 1
    mc = spy_calls[0]
    assert mc.model == "deepseek-chat"
    assert mc.base_url == "https://api.relay.com/v1"
    assert mc.api_key == "sk-test"     # 真实 Key，不是 ${MIMIR_..._API_KEY} 引用
    assert mc.reasoning == "high"
    assert mc.reasoning_content is True

    test_fn("deepseek-chat", "off", False)
    assert spy_calls[1].reasoning_content is False


def test_configure_models_test_fn_propagates_failure(mimir_home, restore_env, fake_models, monkeypatch):
    """test_fn 对测试失败不做任何吞掉处理——异常原样抛出，交给 model_picker 的 Enter 处理器捕获显示。"""
    import mimir.onboarding as onboarding_module

    restore_env("MIMIR_GPT_5_API_KEY")
    console = make_console()
    captured = {}

    def fake_model_picker(title, model_ids, *, test_fn, reasoning_content_keywords=(), picker_fn=None, **kwargs):
        captured["test_fn"] = test_fn
        return [ModelRow(model_id="gpt-5", checked=True)]

    monkeypatch.setattr(onboarding_module, "model_picker", fake_model_picker)

    def failing_tester(mc):
        raise RuntimeError("401 Unauthorized")

    p = scripted(console, "https://api.relay.com/v1", choices=(0, 0))
    assert run_init(console, prompter=p, tester=failing_tester) == 0

    with pytest.raises(RuntimeError, match="401 Unauthorized"):
        captured["test_fn"]("gpt-5", "off", False)


# ---------------- mimir init --import ----------------
def test_import_legacy_directory(tmp_path, mimir_home, restore_env):
    restore_env("MIMIR_DS_API_KEY")
    src = tmp_path / "old_mimir"
    (src / "data").mkdir(parents=True)
    (src / "data" / "sessions.db").write_bytes(b"db")
    (src / ".env").write_text('API_KEY="sk-old"\nMODEL_ID="ds-model"\n', encoding="utf-8")
    old_config = (
        "agent:\n  default_model: ds\n  recursion_limit: 80\n"
        "models:\n"
        "  ds: {provider: deepseek, model: '${MODEL_ID}', api_key: '${API_KEY}', base_url: '${BASE_URL}'}\n"
        "  nokey: {provider: openai, model: x, api_key: '${MISSING_KEY_FOR_TEST}'}\n"
    )
    (src / "config.yaml").write_text(old_config, encoding="utf-8")

    r = import_legacy(src)
    assert r.models == ["ds", "nokey"] and r.no_key == ["nokey"]
    assert r.overrides == ["agent.default_model", "agent.recursion_limit"]
    assert r.data == "copied"

    raw = yaml.safe_load((mimir_home / "config.yaml").read_text(encoding="utf-8"))
    ds = raw["models"]["ds"]
    assert ds == {"provider": "deepseek", "model": "ds-model", "api_key": "${MIMIR_DS_API_KEY}"}  # 空的 base_url 去掉
    assert raw["agent"] == {"default_model": "ds", "recursion_limit": 80}
    assert 'MIMIR_DS_API_KEY="sk-old"' in (mimir_home / ".env").read_text(encoding="utf-8")
    assert (mimir_home / "data" / "sessions.db").read_bytes() == b"db"
    assert (src / "config.yaml").read_text(encoding="utf-8") == old_config  # 原目录不改动

    again = import_legacy(src)                               # 再导入一次：同名模型跳过，数据不覆盖
    assert again.skipped == ["ds", "nokey"] and again.data == "exists"


# ---------------- mimir doctor / 入口 ----------------
def test_doctor_without_config_reports_problem(mimir_home):
    console = make_console()
    assert run_doctor(console, offline=True) == 1
    assert "mimir init" in console.file.getvalue()


def test_doctor_tests_each_model(mimir_home, restore_env):
    write_user_config(mimir_home, {
        "agent": {"default_model": "good"},
        "models": {"good": {"provider": "openai", "model": "a", "api_key": "k"},
                   "bad": {"provider": "openai", "model": "b", "api_key": "k"}},
    })

    def tester(mc):
        if mc.name == "bad":
            raise RuntimeError("连接被拒绝")

    console = make_console()
    assert run_doctor(console, tester=tester) == 0          # 至少有一个模型可用
    text = console.file.getvalue()
    assert "模型 good（默认）" in text and "连接被拒绝" in text


def test_main_without_config_non_interactive(mimir_home, capsys):
    assert main(["-p", "你好"]) == 1
    assert "mimir init" in capsys.readouterr().out


def test_main_dispatches_doctor_subcommand(mimir_home, capsys):
    assert main(["doctor", "--offline"]) == 1
    assert "环境检查" in capsys.readouterr().out
