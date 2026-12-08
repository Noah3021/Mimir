"""首次配置：默认配置 + 用户配置合并、mimir init 向导（新版：勾选式多模型配置）、--import 导入旧目录、mimir doctor。

conftest 已把 MIMIR_HOME 指向临时目录（fixture: mimir_home），不会碰到本机的 ~/.mimir。
"""
from __future__ import annotations

import io
import logging
import shutil
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import httpx
import pytest
import yaml
from rich.console import Console

from mimir import onboarding
from mimir.cli import bundled_ripgrep_version, main, version_text
from mimir.config import SetupRequired, deep_merge, load_settings
from mimir.onboarding import (
    Prompter,
    _sanitize_name,
    check_ripgrep,
    check_search,
    check_web,
    deep_diff,
    import_legacy,
    run_doctor,
    run_init,
    write_env,
)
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
    restore_env("MIMIR_PROVIDER_RELAY_API_KEY")
    console = make_console()
    picks = [ModelRow(model_id="gpt-5", checked=True, reasoning="off")]
    # choices: [0]=协议选 OpenAI 兼容，[0]=默认模型选第 1 个（也是唯一一个）
    p = scripted(console, "Relay", "https://api.relay.com/v1", choices=(0, 0), picks=picks)
    assert run_init(console, prompter=p, tester=ok_tester) == 0

    raw = yaml.safe_load((mimir_home / "config.yaml").read_text(encoding="utf-8"))
    assert raw["agent"] == {"default_model": "gpt-5"}
    prov = raw["providers"]["Relay"]
    assert prov["protocol"] == "openai_compat"
    assert prov["base_url"] == "https://api.relay.com/v1"
    assert prov["api_key"] == "${MIMIR_PROVIDER_RELAY_API_KEY}"  # 配置里只有引用，没有真实的 Key
    m = raw["models"]["gpt-5"]
    assert m["provider_name"] == "Relay" and m["model"] == "gpt-5"
    assert "sk-test" not in (mimir_home / "config.yaml").read_text(encoding="utf-8")
    assert 'MIMIR_PROVIDER_RELAY_API_KEY="sk-test"' in (mimir_home / ".env").read_text(encoding="utf-8")

    s = load_settings(workspace=workspace)                   # 生成的配置能直接加载
    assert s.agent.default_model == "gpt-5"
    assert s.providers["Relay"].api_key == "sk-test"
    assert s.models["gpt-5"].provider_name == "Relay"
    assert s.models["gpt-5"].api_key == "sk-test"


def test_init_chinese_provider_name_loads_cleanly(mimir_home, workspace, restore_env, fake_models):
    from mimir.providers import provider_env_key

    env_var = provider_env_key("阿里云百炼")
    restore_env(env_var)
    console = make_console()
    picks = [ModelRow(model_id="deepseek-chat", checked=True, reasoning="high", reasoning_content=True)]
    p = scripted(console, "阿里云百炼", "https://dashscope.example.com/v1", choices=(0, 0), picks=picks)
    assert run_init(console, prompter=p, tester=ok_tester) == 0

    s = load_settings(workspace=workspace)
    assert "阿里云百炼" in s.providers
    assert s.models["deepseek-chat"].provider_name == "阿里云百炼"
    assert s.models["deepseek-chat"].api_key == "sk-test"
    assert s.models["deepseek-chat"].reasoning_content is True


def test_init_picks_multiple_models_at_once(mimir_home, restore_env, fake_models):
    restore_env("MIMIR_PROVIDER_RELAY_API_KEY")
    console = make_console()
    picks = [
        ModelRow(model_id="gpt-5", checked=True, reasoning="off"),
        ModelRow(model_id="claude-sonnet-5-5", checked=True, reasoning="high", reasoning_content=False),
    ]
    # choices: [0]=协议，[1]=默认模型选第 2 个（claude-sonnet-5-5）
    p = scripted(console, "Relay", "https://api.relay.com/v1", choices=(0, 1), picks=picks)
    assert run_init(console, prompter=p, tester=ok_tester) == 0

    raw = yaml.safe_load((mimir_home / "config.yaml").read_text(encoding="utf-8"))
    assert set(raw["models"]) == {"gpt-5", "claude-sonnet-5-5"}
    assert raw["agent"]["default_model"] == "claude-sonnet-5-5"
    assert raw["models"]["claude-sonnet-5-5"]["reasoning"] == "high"
    assert raw["models"]["claude-sonnet-5-5"]["provider_name"] == "Relay"
    assert "reasoning_content" not in raw["models"]["gpt-5"]  # 默认关闭时不写入这个字段


def test_init_second_run_default_always_comes_from_this_runs_picks(mimir_home, restore_env, fake_models):
    """不管是不是第一次配置，设默认模型始终从本次勾选的模型中选，不会沿用之前的默认模型。"""
    restore_env("MIMIR_PROVIDER_RELAY1_API_KEY", "MIMIR_PROVIDER_RELAY2_API_KEY")
    console = make_console()
    first_picks = [ModelRow(model_id="deepseek-chat", checked=True)]
    run_init(
        console,
        prompter=scripted(console, "Relay1", "https://api.relay.com/v1", choices=(0, 0), picks=first_picks),
        tester=ok_tester,
    )

    second_picks = [ModelRow(model_id="gpt-5", checked=True)]
    p2 = scripted(console, "Relay2", "https://api2.relay.com/v1", choices=(0, 0), picks=second_picks)
    assert run_init(console, prompter=p2, tester=ok_tester) == 0

    raw = yaml.safe_load((mimir_home / "config.yaml").read_text(encoding="utf-8"))
    assert set(raw["providers"]) == {"Relay1", "Relay2"}
    assert set(raw["models"]) == {"deepseek-chat", "gpt-5"}   # 原有模型不受影响
    assert raw["agent"]["default_model"] == "gpt-5"           # 默认模型改成了这次勾选的


def test_init_rejects_duplicate_provider_name(mimir_home, restore_env, fake_models):
    restore_env("MIMIR_PROVIDER_RELAY1_API_KEY", "MIMIR_PROVIDER_RELAY2_API_KEY")
    console = make_console()
    run_init(
        console,
        prompter=scripted(console, "Relay1", "https://api.relay.com/v1", choices=(0, 0),
                          picks=[ModelRow(model_id="deepseek-chat", checked=True)]),
        tester=ok_tester,
    )
    # 第二次先填重名 Relay1（被拒），再改填 Relay2
    p2 = scripted(console, "Relay1", "Relay2", "https://api2.relay.com/v1", choices=(0, 0),
                  picks=[ModelRow(model_id="gpt-5", checked=True)])
    assert run_init(console, prompter=p2, tester=ok_tester) == 0
    assert "已存在" in console.file.getvalue()


def test_init_protocol_responses_adds_use_responses_api(mimir_home, workspace, restore_env, fake_models):
    restore_env("MIMIR_PROVIDER_OPENAI_API_KEY")
    console = make_console()
    picks = [ModelRow(model_id="gpt-5", checked=True)]
    # 协议选 1=OpenAI Responses
    p = scripted(console, "OpenAI", "https://api.relay.com/v1", choices=(1, 0), picks=picks)
    run_init(console, prompter=p, tester=ok_tester)
    raw = yaml.safe_load((mimir_home / "config.yaml").read_text(encoding="utf-8"))
    assert raw["providers"]["OpenAI"]["protocol"] == "responses"
    s = load_settings(workspace=workspace)
    assert s.models["gpt-5"].extra["use_responses_api"] is True


def test_init_protocol_anthropic_sets_provider_and_max_tokens(mimir_home, workspace, restore_env, fake_models):
    restore_env("MIMIR_PROVIDER_ANTHROPIC_API_KEY")
    console = make_console()
    picks = [ModelRow(model_id="claude", checked=True)]
    # 协议选 2=Anthropic 兼容
    p = scripted(console, "Anthropic", "https://api.relay.com/v1", choices=(2, 0), picks=picks)
    run_init(console, prompter=p, tester=ok_tester)
    raw = yaml.safe_load((mimir_home / "config.yaml").read_text(encoding="utf-8"))
    assert raw["providers"]["Anthropic"]["protocol"] == "anthropic"
    s = load_settings(workspace=workspace)
    m = s.models["claude"]
    assert m.provider == "anthropic" and m.max_tokens == 8192


def test_init_retries_when_nothing_checked(mimir_home, restore_env, fake_models):
    """空格一个都没勾就按 Tab 结束时，model_picker 返回空列表，_configure_models 要求重新选择。"""
    attempts = {"n": 0}
    picks_second = [ModelRow(model_id="gpt-5", checked=True)]

    def picker_fn(title, ids):
        attempts["n"] += 1
        return [] if attempts["n"] == 1 else picks_second

    restore_env("MIMIR_PROVIDER_RELAY_API_KEY")
    console = make_console()
    p = scripted(console, "Relay", "https://api.relay.com/v1", choices=(0, 0))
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

    restore_env("MIMIR_PROVIDER_RELAY_API_KEY")
    console = make_console()
    captured = {}

    def fake_model_picker(title, model_ids, *, test_fn, reasoning_content_keywords=(), picker_fn=None, **kwargs):
        captured["test_fn"] = test_fn
        return [ModelRow(model_id="deepseek-chat", checked=True)]

    monkeypatch.setattr(onboarding_module, "model_picker", fake_model_picker)

    spy_calls = []
    p = scripted(console, "Relay", "https://api.relay.com/v1", choices=(0, 0))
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

    restore_env("MIMIR_PROVIDER_RELAY_API_KEY")
    console = make_console()
    captured = {}

    def fake_model_picker(title, model_ids, *, test_fn, reasoning_content_keywords=(), picker_fn=None, **kwargs):
        captured["test_fn"] = test_fn
        return [ModelRow(model_id="gpt-5", checked=True)]

    monkeypatch.setattr(onboarding_module, "model_picker", fake_model_picker)

    def failing_tester(mc):
        raise RuntimeError("401 Unauthorized")

    p = scripted(console, "Relay", "https://api.relay.com/v1", choices=(0, 0))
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
    text = console.file.getvalue()
    assert "mimir init" in text
    assert "联网" in text and "HTTPS 证书检查通过" in text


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


@pytest.mark.parametrize("api_key,expected", [("${MIMIR_SEARCH_API_KEY:}", 0), ({"key": "sk-search-doctor-test"}, 1)])
def test_doctor_does_not_expose_search_api_key(mimir_home, monkeypatch, caplog, api_key, expected):
    secret = "sk-search-doctor-test"
    monkeypatch.setenv("MIMIR_SEARCH_API_KEY", secret)
    write_user_config(mimir_home, {
        "models": {"m": {"provider": "openai", "model": "a", "api_key": "k"}},
        "tools": {"web": {"search": {"provider": "tavily", "api_key": api_key}}},
    })
    monkeypatch.setattr(onboarding, "check_ripgrep", lambda setting: ("✓", "测试通过", 0))
    monkeypatch.setattr(onboarding, "check_shell", lambda *a, **kw: ("✓", "测试通过", 0))
    console = make_console()
    with caplog.at_level("INFO", logger="mimir"):
        assert run_doctor(console, offline=True) == expected
    text = console.file.getvalue()
    assert "环境检查" in text
    if expected:
        assert "tools.web.search.api_key" in text
    assert secret not in text
    assert secret not in caplog.text


def test_main_without_config_non_interactive(mimir_home, capsys):
    assert main(["-p", "你好"]) == 1
    assert "mimir init" in capsys.readouterr().out


def test_main_dispatches_doctor_subcommand(mimir_home, capsys):
    assert main(["doctor", "--offline"]) == 1
    assert "环境检查" in capsys.readouterr().out


# ---------------- doctor：联网与搜索检查项 ----------------
def test_check_web_disabled_does_not_check_certificates(monkeypatch):
    def unexpected_certificate_check():
        pytest.fail("关闭联网时不应检查证书")

    monkeypatch.setattr(onboarding.certifi, "where", unexpected_certificate_check)
    assert check_web(enabled=False) == ("·", "已关闭（tools.web.enabled: false）", 0)


@pytest.mark.parametrize("exists", [True, False])
def test_check_web_certificate_bundle(tmp_path, monkeypatch, exists):
    bundle = tmp_path / "cacert.pem"
    if exists:
        bundle.write_text("test certificate bundle", encoding="utf-8")
    monkeypatch.setattr(onboarding.certifi, "where", lambda: str(bundle))
    status, detail, problems = check_web()
    assert status == ("✓" if exists else "✗")
    assert problems == (0 if exists else 1)
    assert str(bundle) in detail
    assert ("证书检查通过" if exists else "证书文件不存在") in detail


@pytest.mark.parametrize("overrides,offline,status,expected", [
    ({"web_enabled": False}, False, "·", "tools.web.enabled: false"),
    ({"disabled": ["web_search"]}, False, "·", "tools.disabled"),
    ({"web_search_provider": "none"}, False, "·", "未开启"),
    ({"web_search_api_key": ""}, False, "!", "未配置 API Key"),
    ({}, True, "✓", "已配置（未测试连接）"),
])
def test_check_search_without_request(tools_config, overrides, offline, status, expected):
    cfg = replace(tools_config, **({"web_search_provider": "tavily", "web_search_api_key": "test-key"} | overrides))

    def unexpected_search(*args, **kwargs):
        pytest.fail("搜索已关闭、未配置或离线时不应访问网络")

    actual, detail, problems = check_search(cfg, offline=offline, searcher=unexpected_search)
    assert actual == status and problems == 0 and expected in detail
    if "web_search_provider" in overrides or "web_search_api_key" in overrides:
        assert "tools.web.search.provider" in detail and "tools.web.search.api_key" in detail
        assert "TAVILY_API_KEY" in detail


@pytest.mark.parametrize("count", [0, 2])
def test_check_search_uses_fixed_query_and_reports_result_count(tools_config, count):
    cfg = replace(tools_config, web_search_provider="tavily", web_search_api_key="test-key")
    calls = []

    def searcher(query, **kwargs):
        calls.append((query, kwargs["cfg"]))
        return [{"title": "Mimir", "url": "https://example.com/", "snippet": "test"}] * count

    status, detail, problems = check_search(cfg, searcher=searcher)
    assert calls == [("Mimir", cfg)]
    assert status == "✓" and problems == 0
    assert f"返回 {count} 条结果" in detail


@pytest.mark.parametrize("error,expected", [
    (401, "鉴权失败"), (403, "鉴权失败"), (429, "过于频繁"),
    (432, "额度已达上限"), (433, "额度已达上限"), (500, "HTTP 500"),
    (httpx.ReadTimeout, "请求超时"), (httpx.ConnectError, "无法连接"),
    (httpx.ProxyError, "网络请求失败"), (ValueError, "响应格式无效"),
    (KeyError, "响应格式无效"), (TypeError, "响应格式无效"),
])
def test_check_search_failures_are_problems_without_exposing_key(tools_config, error, expected, caplog):
    key = "tvly-doctor-test-secret"
    cfg = replace(tools_config, web_search_provider="tavily", web_search_api_key=key)

    def searcher(query, **kwargs):
        if isinstance(error, int):
            response = httpx.Response(error, request=httpx.Request("POST", "https://api.tavily.com/search"),
                                      json={"error": key})
            raise httpx.HTTPStatusError(key, request=response.request, response=response)
        raise error(key)

    status, detail, problems = check_search(cfg, searcher=searcher)
    assert status == "✗" and problems == 1 and expected in detail
    assert key not in detail and key not in caplog.text


@pytest.mark.parametrize("offline", [True, False])
def test_doctor_search_respects_offline_and_uses_loaded_configuration(mimir_home, monkeypatch, offline):
    write_user_config(mimir_home, {
        "models": {"m": {"provider": "openai", "model": "test", "api_key": "model-key"}},
        "tools": {"web": {"search": {"provider": "tavily", "api_key": "search-key"}}},
    })
    monkeypatch.setattr(onboarding, "check_ripgrep", lambda setting: ("✓", "测试通过", 0))
    monkeypatch.setattr(onboarding, "check_shell", lambda *a, **kw: ("✓", "测试通过", 0))
    calls = []

    def searcher(query, *, cfg):
        calls.append(query)
        assert cfg.web_search_api_key == "search-key"
        return [{"title": "Mimir", "url": "https://example.com/", "snippet": "test"}]

    console = make_console()
    assert run_doctor(console, offline=offline, tester=ok_tester, searcher=searcher) == 0
    text = console.file.getvalue()
    assert "联网" in text and "HTTPS 证书检查通过" in text and "搜索" in text
    assert ("已配置（未测试连接）" if offline else "返回 1 条结果") in text
    assert calls == ([] if offline else ["Mimir"])
    assert "search-key" not in text


@pytest.mark.parametrize("missing_certificate", [True, False])
def test_doctor_counts_web_and_search_failures(mimir_home, monkeypatch, missing_certificate):
    write_user_config(mimir_home, {
        "models": {"m": {"provider": "openai", "model": "test", "api_key": "model-key"}},
        "tools": {"web": {"search": {"provider": "tavily", "api_key": "search-key"}}},
    })
    monkeypatch.setattr(onboarding, "check_ripgrep", lambda setting: ("✓", "测试通过", 0))
    monkeypatch.setattr(onboarding, "check_shell", lambda *a, **kw: ("✓", "测试通过", 0))
    if missing_certificate:
        monkeypatch.setattr(onboarding.certifi, "where", lambda: str(mimir_home / "missing.pem"))
    calls = []

    def searcher(query, *, cfg):
        calls.append(query)
        raise httpx.ReadTimeout("search-key")

    console = make_console()
    assert run_doctor(console, tester=ok_tester, searcher=searcher) == 1
    text = console.file.getvalue()
    assert "发现 1 个问题" in text
    assert ("证书文件不存在" if missing_certificate else "请求超时") in text
    assert calls == ([] if missing_certificate else ["Mimir"])
    assert "search-key" not in text


# ---------------- mimir doctor：ripgrep 检查项（需求文档第 4.6、4.9 节） ----------------
def _fake_locate(monkeypatch, result):
    calls = []

    def locate(setting):
        calls.append(setting)
        return result

    monkeypatch.setattr("mimir.tools.search.locate_ripgrep", locate)
    return calls


def _fake_rg_run(monkeypatch, *, version_rc=0, search_rc=0, search_hit=True, raise_exc=None):
    """模拟 rg 子进程：第一次是 --version，第二次是实际搜索。离线、不依赖本机有没有 rg。"""
    calls = []

    def run(argv, **kw):
        calls.append(argv)
        if raise_exc is not None:
            raise raise_exc
        if "--version" in argv:
            return subprocess.CompletedProcess(argv, version_rc, b"ripgrep 15.2.0 (rev e89fff89ac)\n+PCRE2\n", b"")
        out = f"{argv[-1]}/{onboarding._RG_PROBE_NAME}\n".encode() if search_hit else b""
        return subprocess.CompletedProcess(argv, search_rc, out, b"")

    monkeypatch.setattr(onboarding.subprocess, "run", run)
    return calls


@pytest.mark.parametrize("source, label", [("bundled", "自带"), ("path", "PATH"), ("custom", "指定路径")])
def test_check_ripgrep_found(monkeypatch, source, label):
    _fake_locate(monkeypatch, (Path("/x/rg.exe"), source))
    calls = _fake_rg_run(monkeypatch)
    status, detail, problems = check_ripgrep("auto")
    assert status == "✓" and problems == 0
    assert detail.startswith(f"{label} · ripgrep 15.2.0") and "搜索测试通过" in detail
    search = calls[1]
    # 必须显式给出搜索路径（否则 rg 会去搜 stdin），并且不受用户的 rg 配置和 ignore 文件影响
    assert "--no-config" in search and "--no-ignore" in search
    assert Path(search[-1]).name.startswith("mimir-doctor-")


@pytest.mark.parametrize("kw", [
    {"version_rc": 2},
    {"search_rc": 1, "search_hit": False},
    {"search_hit": False},
    {"raise_exc": OSError("拒绝访问")},
    {"raise_exc": subprocess.TimeoutExpired("rg", 10)},
])
def test_check_ripgrep_found_but_broken_is_problem(monkeypatch, kw):
    _fake_locate(monkeypatch, (Path("/x/rg.exe"), "path"))
    _fake_rg_run(monkeypatch, **kw)
    status, detail, problems = check_ripgrep("auto")
    assert status == "✗" and problems == 1 and "rg.exe" in detail


def test_check_ripgrep_missing_not_exe_suggests_install(monkeypatch):
    """不是 exe 安装、又找不到 rg：只是提示，不算问题。"""
    monkeypatch.delattr(sys, "frozen", raising=False)
    _fake_locate(monkeypatch, (None, None))
    status, detail, problems = check_ripgrep("auto")
    assert status == "!" and problems == 0
    assert "较慢的内置实现" in detail and "建议安装 ripgrep" in detail


def test_check_ripgrep_missing_in_exe(monkeypatch):
    """exe 里自带的 rg 不可用（打包漏了）：提示不一样，也不算问题，不建议用户自己装。"""
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    _fake_locate(monkeypatch, (None, None))
    status, detail, problems = check_ripgrep("auto")
    assert status == "!" and problems == 0
    assert "自带" in detail and "建议安装" not in detail


def test_check_ripgrep_off(monkeypatch):
    _fake_locate(monkeypatch, (None, None))
    status, detail, problems = check_ripgrep("off")
    assert status == "·" and problems == 0 and "off" in detail


def test_check_ripgrep_custom_missing_is_problem(tmp_path, caplog):
    """配置里写的路径不存在算问题；locate_ripgrep 的警告日志不会和检查结果重复输出。"""
    missing = tmp_path / "nope.exe"
    with caplog.at_level("WARNING", logger="mimir.tools.search"):
        status, detail, problems = check_ripgrep(str(missing))
    assert status == "✗" and problems == 1 and "nope.exe" in detail
    assert "nope.exe" not in caplog.text
    assert not logging.getLogger("mimir.tools.search").disabled   # 检查完恢复原状


def test_doctor_uses_configured_ripgrep_setting(mimir_home, monkeypatch):
    write_user_config(mimir_home, {
        "agent": {"default_model": "m"},
        "models": {"m": {"provider": "openai", "model": "a", "api_key": "k"}},
        "tools": {"search": {"ripgrep": "off"}},
    })
    calls = _fake_locate(monkeypatch, (None, None))
    console = make_console()
    assert run_doctor(console, offline=True) == 0
    assert calls == ["off"]
    assert "ripgrep" in console.file.getvalue()


def test_doctor_ripgrep_missing_does_not_fail(mimir_home, monkeypatch):
    """找不到 rg 只是提示，不影响 doctor 的退出码。"""
    write_user_config(mimir_home, {
        "agent": {"default_model": "m"},
        "models": {"m": {"provider": "openai", "model": "a", "api_key": "k"}},
    })
    monkeypatch.delattr(sys, "frozen", raising=False)
    calls = _fake_locate(monkeypatch, (None, None))
    console = make_console()
    assert run_doctor(console, offline=True) == 0
    assert calls == ["auto"]
    assert "建议安装 ripgrep" in console.file.getvalue()


def test_doctor_without_config_checks_ripgrep_with_auto(mimir_home, monkeypatch):
    calls = _fake_locate(monkeypatch, (None, None))
    run_doctor(make_console(), offline=True)
    assert calls == ["auto"]


@pytest.mark.skipif(shutil.which("rg") is None, reason="PATH 里没有 rg")
def test_check_ripgrep_real_rg(monkeypatch):
    """用真实的 rg 跑一遍探针（CI 的 Ubuntu 上装了 rg）。"""
    monkeypatch.delattr(sys, "_MEIPASS", raising=False)
    status, detail, problems = check_ripgrep("auto")
    assert status == "✓" and problems == 0 and detail.startswith("PATH · ripgrep ")


# ---------------- --version：只在 exe 里显示内置 ripgrep ----------------
def _fake_meipass(monkeypatch, tmp_path, content: str | None, *, frozen: bool) -> None:
    d = tmp_path / "mimir" / "bin"
    d.mkdir(parents=True)
    if content is not None:
        (d / "ripgrep.txt").write_text(content, encoding="utf-8")
    monkeypatch.setattr(sys, "_MEIPASS", str(tmp_path), raising=False)
    if frozen:
        monkeypatch.setattr(sys, "frozen", True, raising=False)
    else:
        monkeypatch.delattr(sys, "frozen", raising=False)


def test_version_not_frozen_has_no_ripgrep_line(monkeypatch, capsys):
    monkeypatch.delattr(sys, "frozen", raising=False)
    assert bundled_ripgrep_version() is None
    with pytest.raises(SystemExit) as e:
        main(["--version"])
    assert e.value.code == 0
    out = capsys.readouterr().out
    assert out.startswith("mimir ") and "ripgrep" not in out


def test_version_not_frozen_ignores_meipass(monkeypatch, tmp_path):
    """非 exe 环境下即使有 _MEIPASS 和 ripgrep.txt 也不显示（只看 sys.frozen）。"""
    _fake_meipass(monkeypatch, tmp_path, "15.2.0\nabc\n", frozen=False)
    assert bundled_ripgrep_version() is None


def test_version_frozen_shows_bundled_ripgrep(monkeypatch, tmp_path, capsys):
    _fake_meipass(monkeypatch, tmp_path,
                  "15.2.0\n71b2fef860abe467217a538ff31de02f5258807c0129f771846f87bd029aafc5\n", frozen=True)
    with pytest.raises(SystemExit):
        main(["--version"])
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith("mimir ") and lines[1] == "内置 ripgrep 15.2.0"


@pytest.mark.parametrize("content", [None, "", "\n"])
def test_version_frozen_without_version_file(monkeypatch, tmp_path, content):
    """读不到版本号（文件不存在或为空）时不显示这一行，也不报错。"""
    _fake_meipass(monkeypatch, tmp_path, content, frozen=True)
    assert bundled_ripgrep_version() is None
    assert "ripgrep" not in version_text()


# ---------------- doctor：shell 检查项与 install.ps1 ASCII 校验 ----------------

def test_check_shell_four_outcomes(monkeypatch):
    from mimir.onboarding import check_shell
    from mimir.tools.shell import ShellSpec

    # 1. 关闭
    status, detail, problems = check_shell("auto", enabled=False)
    assert status == "·" and problems == 0 and "已关闭" in detail

    # 2. 显式路径不存在：✗，计入 1 个问题
    fallback_spec = ShellSpec(kind="sh", executable="/bin/sh", display_name="sh")
    monkeypatch.setattr(
        "mimir.tools.shell.detect_shell",
        lambda setting: (fallback_spec, f"tools.shell.executable 指定的 {setting} 不存在，已退回 sh"),
    )
    status, detail, problems = check_shell("/no/such/shell")
    assert status == "✗" and problems == 1 and "/no/such/shell" in detail

    # 3. Windows auto 退回 PowerShell：!，提示安装 Git for Windows，不计入问题
    ps_spec = ShellSpec(
        kind="pwsh",
        executable=r"C:\Windows\powershell.exe",
        display_name="PowerShell",
        fallback_from_git_bash=True,
    )
    monkeypatch.setattr(
        "mimir.tools.shell.detect_shell",
        lambda setting: (ps_spec, "未找到 Git Bash，Shell 命令将使用 PowerShell"),
    )
    status, detail, problems = check_shell("auto")
    assert status == "!" and problems == 0 and "winget install Git.Git" in detail

    # 4. 正常可用：✓
    gb_spec = ShellSpec(kind="bash", executable=r"C:\Program Files\Git\bin\bash.exe", display_name="Git Bash",
                        is_git_bash=True)
    monkeypatch.setattr("mimir.tools.shell.detect_shell", lambda setting: (gb_spec, None))
    status, detail, problems = check_shell("auto")
    assert status == "✓" and problems == 0 and "Git Bash" in detail


def test_doctor_outputs_shell_and_counts_bad_executable(mimir_home, monkeypatch):
    from mimir.tools.shell import ShellSpec

    write_user_config(mimir_home, {
        "agent": {"default_model": "m"},
        "models": {"m": {"provider": "openai", "model": "a", "api_key": "k"}},
        "tools": {"shell": {"executable": "/missing/shell"}},
    })
    _fake_locate(monkeypatch, (None, None))
    monkeypatch.setattr(
        "mimir.tools.shell.detect_shell",
        lambda setting: (ShellSpec(kind="sh", executable="/bin/sh", display_name="sh"),
                         f"tools.shell.executable 指定的 {setting} 不存在，已退回 sh"),
    )
    console = make_console()
    assert run_doctor(console, offline=True) == 1
    out = console.file.getvalue()
    assert "shell" in out and "/missing/shell" in out


def test_install_ps1_is_pure_ascii_and_mentions_git_hint():
    script_path = Path(__file__).resolve().parents[2] / "install.ps1"
    raw = script_path.read_bytes()
    assert all(b < 128 for b in raw), "install.ps1 必须保持纯 ASCII（irm ... | iex 编码要求）"
    text = raw.decode("ascii")
    assert "winget install Git.Git" in text
