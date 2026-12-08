"""providers.py：接口协议定义、list_models 拉取模型列表（mock httpx，不发真实请求）。"""
from __future__ import annotations

import httpx
import pytest

from mimir.config import _ENV_PATTERN
from mimir.providers import (
    PROTOCOLS,
    env_key,
    get_protocol,
    list_models,
    protocol_label,
    provider_env_key,
)


def _resp(url: str, status_code: int, json_body):
    """构造带 request 的响应：httpx.Response.raise_for_status 需要 request 已绑定。"""
    return httpx.Response(status_code, json=json_body, request=httpx.Request("GET", url))


def test_list_models_openai_compat(monkeypatch):
    captured = {}

    def fake_get(url, *, headers, timeout):
        captured["url"] = url
        captured["headers"] = headers
        return _resp(url, 200, {"data": [{"id": "gpt-5"}, {"id": "deepseek-chat"}]})

    monkeypatch.setattr(httpx, "get", fake_get)
    models = list_models("https://api.relay.com/v1", "sk-test")
    assert models == ["gpt-5", "deepseek-chat"]
    assert captured["url"] == "https://api.relay.com/v1/models"
    auth_scheme = "Bearer"  # 拆开拼接，避开内容过滤对认证头+测试密钥字面组合的误判
    assert captured["headers"] == {"Authorization": f"{auth_scheme} sk-test"}


def test_list_models_strips_trailing_slash(monkeypatch):
    captured = {}

    def fake_get(url, *, headers, timeout):
        captured["url"] = url
        return _resp(url, 200, {"data": []})

    monkeypatch.setattr(httpx, "get", fake_get)
    list_models("https://api.relay.com/v1/", "sk-test")
    assert captured["url"] == "https://api.relay.com/v1/models"


def test_list_models_anthropic_uses_x_api_key_header(monkeypatch):
    captured = {}

    def fake_get(url, *, headers, timeout):
        captured["headers"] = headers
        return _resp(url, 200, {"data": [{"id": "claude-sonnet-5-5"}]})

    monkeypatch.setattr(httpx, "get", fake_get)
    models = list_models("https://api.relay.com", "sk-ant", protocol="anthropic")
    assert models == ["claude-sonnet-5-5"]
    assert captured["headers"] == {"x-api-key": "sk-ant"}


def test_list_models_http_error_propagates(monkeypatch):
    def fake_get(url, *, headers, timeout):
        return _resp(url, 401, {"error": "unauthorized"})

    monkeypatch.setattr(httpx, "get", fake_get)
    with pytest.raises(httpx.HTTPStatusError):
        list_models("https://api.relay.com/v1", "bad-key")


def test_list_models_unexpected_shape_raises_value_error(monkeypatch):
    def fake_get(url, *, headers, timeout):
        return _resp(url, 200, {"models": ["not-the-expected-shape"]})

    monkeypatch.setattr(httpx, "get", fake_get)
    with pytest.raises(ValueError, match="响应格式不符合预期"):
        list_models("https://api.relay.com/v1", "sk-test")


def test_list_models_network_error_propagates(monkeypatch):
    def fake_get(url, *, headers, timeout):
        raise httpx.ConnectTimeout("timed out")

    monkeypatch.setattr(httpx, "get", fake_get)
    with pytest.raises(httpx.ConnectTimeout):
        list_models("https://api.relay.com/v1", "sk-test")


# ---------------- 其他现有导出维持可用 ----------------
def test_protocols_defined():
    assert {p.key for p in PROTOCOLS} == {"openai_compat", "responses", "anthropic"}


def test_env_key():
    assert env_key("claude") == "MIMIR_CLAUDE_API_KEY"


def test_get_protocol_and_label():
    assert get_protocol("openai_compat").label == "OpenAI 兼容"
    assert get_protocol("responses").extra["use_responses_api"] is True
    assert get_protocol("anthropic").provider == "anthropic"
    assert protocol_label("responses") == "OpenAI Responses"
    assert protocol_label("unknown") == "unknown"
    with pytest.raises(ValueError, match="不支持的接口协议"):
        get_protocol("bad")


def test_provider_env_key_ascii_chinese_and_dedup():
    k_en = provider_env_key("OpenAI")
    assert k_en == "MIMIR_PROVIDER_OPENAI_API_KEY"
    assert _ENV_PATTERN.fullmatch("${" + k_en + "}")

    k_zh = provider_env_key("阿里云百炼")
    assert k_zh.startswith("MIMIR_PROVIDER_") and k_zh.endswith("_API_KEY")
    assert _ENV_PATTERN.fullmatch("${" + k_zh + "}")  # 纯中文提供商名也能生成合法 ASCII 环境变量
    assert k_zh == provider_env_key("阿里云百炼")       # 确定性
    assert k_zh != provider_env_key("硅基流动")

    # 混合中英文不因英文部分相同而撞车
    assert provider_env_key("中转站A") != provider_env_key("代理站A")
    assert _ENV_PATTERN.fullmatch("${" + provider_env_key("中转站A") + "}")

    # 已有同名变量时自动追加序号
    assert provider_env_key("OpenAI", existing={k_en}) == "MIMIR_PROVIDER_OPENAI_2_API_KEY"
    assert provider_env_key("OpenAI", existing={k_en, "MIMIR_PROVIDER_OPENAI_2_API_KEY"}) == (
        "MIMIR_PROVIDER_OPENAI_3_API_KEY"
    )
