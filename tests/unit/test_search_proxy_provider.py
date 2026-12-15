"""proxy 搜索后端：只发查询和可选令牌，不发 Tavily Key。"""
from __future__ import annotations

import dataclasses
import json

import httpx
import pytest

from mimir.onboarding import check_search
from mimir.tools.web import build_web_tools, search_web

ENDPOINT = "https://search.example.com/search"


def cfg_for(cfg, **kw):
    return dataclasses.replace(cfg, **({"web_search_provider": "proxy", "web_search_endpoint": ENDPOINT} | kw))


def client_for(handler):
    return httpx.Client(transport=httpx.MockTransport(handler), trust_env=False)


def test_proxy_request_goes_to_endpoint_with_optional_token(tools_config):
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(200, json={"results": [{"title": "t", "url": "https://a.example", "content": "c"}]})

    with client_for(handler) as client:
        assert search_web("q", 3, cfg=cfg_for(tools_config), client=client) == [
            {"title": "t", "url": "https://a.example", "snippet": "c"}]
        search_web("q", 3, cfg=cfg_for(tools_config, web_search_api_key="tok"), client=client)
    assert str(seen[0].url) == ENDPOINT and "authorization" not in seen[0].headers
    assert seen[1].headers["authorization"] == "Bearer tok"
    assert json.loads(seen[0].content)["query"] == "q"


def test_proxy_tool_registered_without_key_and_needs_endpoint(tools_config):
    names = lambda c: {t.name for t in build_web_tools(c)}  # noqa: E731
    assert "web_search" in names(cfg_for(tools_config))
    assert "web_search" not in names(cfg_for(tools_config, web_search_endpoint=""))


def test_proxy_errors_name_the_proxy(tools_config):
    with client_for(lambda r: httpx.Response(401)) as client:
        with pytest.raises(httpx.HTTPStatusError) as e:
            search_web("q", cfg=cfg_for(tools_config), client=client)
    from mimir.tools.web import search_error_message
    assert "搜索代理鉴权失败" in search_error_message(e.value, "proxy")


def test_doctor_check_for_proxy(tools_config):
    assert check_search(cfg_for(tools_config), offline=True)[:2] == ("✓", "搜索代理 · 已配置（未测试连接）")
    assert check_search(cfg_for(tools_config, web_search_endpoint=""), offline=True)[0] == "!"
