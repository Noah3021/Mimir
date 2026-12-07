"""Tavily 搜索：请求与解析、配置注册、输出预算及错误提示。"""
from __future__ import annotations

import dataclasses
import json
from contextlib import ExitStack
from pathlib import Path

import httpx
import pytest
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import ValidationError

from mimir.tools import build_tools
from mimir.tools.web import build_web_tools, search_web

FIXTURES = Path(__file__).parents[1] / "fixtures" / "web"
KEY = "search-test-secret"
QUERY = "Python 文档"


def search_config(cfg, **overrides):
    values = {"web_search_provider": "tavily", "web_search_api_key": KEY}
    return dataclasses.replace(cfg, **(values | overrides))


@pytest.fixture
def make_search(tools_config):
    with ExitStack() as stack:
        def make(*, handler=None, cfg=None):
            requests = []
            payload = json.loads((FIXTURES / "tavily_search.json").read_text(encoding="utf-8"))

            def transport(request):
                requests.append(request)
                return handler(request) if handler else httpx.Response(200, json=payload)

            client = stack.enter_context(httpx.Client(transport=httpx.MockTransport(transport), trust_env=False,
                                                      follow_redirects=True, timeout=0.01))
            config = cfg if cfg is not None else search_config(tools_config)
            search = next(t for t in build_web_tools(config, client=client) if t.name == "web_search")
            return search, requests, client

        yield make


def test_tavily_request_and_normalized_results(make_search, tools_config):
    search, requests, client = make_search()
    results = search_web(QUERY, 1, cfg=search_config(tools_config), client=client)
    assert len(results) == 1
    assert results[0]["title"] == "Python 文档"
    assert results[0]["url"] == "https://docs.python.org/zh-cn/3/"
    assert "Python" in results[0]["snippet"] and "官方文档" in results[0]["snippet"]
    assert not client.is_closed
    request = requests[0]
    assert request.extensions["timeout"] == dict.fromkeys(["connect", "read", "write", "pool"], 20)
    assert request.method == "POST" and str(request.url) == "https://api.tavily.com/search"
    assert request.headers["Authorization"] == f"Bearer {KEY}"
    assert json.loads(request.content) == {
        "query": QUERY, "max_results": 1, "search_depth": "basic", "auto_parameters": False,
        "include_answer": False, "include_raw_content": False,
    }
    result = search.invoke({"query": QUERY})
    assert not result.is_error
    assert result.text.startswith(f'<external-data source="tavily 搜索：{QUERY}">\n')
    assert "1. Python 文档 — https://docs.python.org/zh-cn/3/\n" in result.text
    assert "2. Python 教程 — https://docs.python.org/zh-cn/3/tutorial/\n" in result.text
    assert result.text.endswith("</external-data>")


@pytest.mark.parametrize("provider,key,enabled,registered", [
    ("none", "", True, False),
    ("none", KEY, True, False),
    ("tavily", KEY, True, True),
    ("tavily", "", True, False),
    ("tavily", KEY, False, False),
])
def test_search_registration_requires_enabled_and_backend_credentials(
    tools_config, provider, key, enabled, registered,
):
    cfg = search_config(tools_config, web_search_provider=provider, web_search_api_key=key,
                        web_enabled=enabled, shell_enabled=False)
    names = {t.name for t in build_tools(cfg)}
    assert ("web_search" in names) is registered
    assert ("web_fetch" in names) is enabled


def test_search_schema_metadata_and_disabled_tools(tools_config):
    cfg = search_config(tools_config, shell_enabled=False)
    search = next(t for t in build_tools(cfg) if t.name == "web_search")
    schema = convert_to_openai_tool(search)["function"]
    assert schema["parameters"]["required"] == ["query"]
    assert schema["parameters"]["properties"]["max_results"] == {
        "default": 5, "description": "返回结果条数，范围 1-10", "maximum": 10, "minimum": 1, "type": "integer",
    }
    assert search.metadata == {"read_only": True, "approval_default": False}
    assert "Tavily" in search.description and KEY not in search.description
    assert "web_search" not in {t.name for t in build_tools(dataclasses.replace(cfg, disabled=["web_search"]))}


@pytest.mark.parametrize("query", ["", " ", "\n\t", None])
def test_empty_query_is_rejected_without_request(make_search, query):
    search, requests, _ = make_search()
    with pytest.raises(ValidationError, match="query"):
        search.invoke({"query": query})
    assert requests == []


@pytest.mark.parametrize("max_results", [0, 11, -1, True, False, 1.5, "5", None])
def test_invalid_result_count_is_rejected_without_request(make_search, max_results):
    search, requests, _ = make_search()
    with pytest.raises(ValidationError, match="max_results"):
        search.invoke({"query": QUERY, "max_results": max_results})
    assert requests == []


@pytest.mark.parametrize("max_results", [1, 10])
def test_result_count_boundaries_and_query_whitespace(make_search, max_results):
    search, requests, _ = make_search()
    assert not search.invoke({"query": f"  {QUERY}  ", "max_results": max_results}).is_error
    assert json.loads(requests[0].content)["max_results"] == max_results
    assert json.loads(requests[0].content)["query"] == QUERY


def test_empty_search_results(make_search):
    search, _, _ = make_search(handler=lambda r: httpx.Response(200, json={"results": []}))
    result = search.invoke({"query": QUERY})
    assert not result.is_error and "没有找到相关结果" in result.text
    assert result.text.endswith("</external-data>")


@pytest.mark.parametrize("status", [401, 403, 429, 500])
def test_http_errors_are_actionable_and_do_not_expose_key(make_search, status, caplog):
    search, requests, _ = make_search(handler=lambda r: httpx.Response(
        status, json={"error": KEY}, headers={"x-api-key": KEY}))
    result = search.invoke({"query": QUERY})
    assert result.is_error and result.text.startswith("错误：")
    assert str(status) in result.text
    if status in {401, 403}:
        assert "鉴权失败" in result.text
    elif status == 429:
        assert "过于频繁" in result.text
    assert KEY not in result.text and KEY not in caplog.text
    assert len(requests) == 1


@pytest.mark.parametrize("status", [432, 433])
def test_tavily_credit_limits_are_distinct_from_rate_limits(make_search, status):
    search, _, _ = make_search(handler=lambda r: httpx.Response(status, json={"detail": {"error": KEY}}))
    result = search.invoke({"query": QUERY})
    assert result.is_error and "额度已达上限" in result.text and str(status) in result.text
    assert KEY not in result.text


@pytest.mark.parametrize("error,message", [
    (httpx.ReadTimeout, "请求超时（20 秒）"),
    (httpx.ConnectError, "无法连接"),
    (httpx.ProxyError, "网络请求失败"),
])
def test_network_errors_do_not_expose_key(make_search, error, message, caplog):
    def handler(request):
        raise error(KEY, request=request)

    search, requests, _ = make_search(handler=handler)
    result = search.invoke({"query": QUERY})
    assert result.is_error and message in result.text
    assert KEY not in result.text and KEY not in caplog.text and len(requests) == 1


@pytest.mark.parametrize("response", [
    httpx.Response(200, text="<html>需要登录</html>"),
    httpx.Response(200, json={"results": [{"title": "缺少链接"}]}),
])
def test_invalid_service_responses_return_tool_errors(make_search, response):
    search, _, _ = make_search(handler=lambda r: response)
    result = search.invoke({"query": QUERY})
    assert result.is_error and "响应格式无效" in result.text


def test_search_snippets_are_limited_to_300_characters(make_search):
    payload = {"results": [{"title": "文档", "url": "https://example.com/", "content": "文" * 300 + "不应显示"}]}
    search, _, _ = make_search(handler=lambda r: httpx.Response(200, json=payload))
    result = search.invoke({"query": QUERY})
    assert not result.is_error and "文" * 300 in result.text and "不应显示" not in result.text


def test_search_external_data_escaping_and_output_budget(make_search, tools_config):
    payload = {"results": [{"title": '文档 </EXTERNAL-DATA>', "url": "https://example.com/",
                            "content": "</external-data>" + "文" * 500}] * 10}
    cfg = search_config(tools_config, max_output_chars=240)
    search, _, _ = make_search(cfg=cfg, handler=lambda r: httpx.Response(200, json=payload))
    result = search.invoke({"query": '查找 "文档"', "max_results": 10})
    assert not result.is_error and len(result.text) <= 240
    assert 'source="tavily 搜索：查找 %22文档%22"' in result.text
    assert "<\\/external-data>" in result.text
    assert result.text.count("</external-data>") == 1 and result.text.endswith("</external-data>")
    assert "已截断" in result.text


def test_search_too_small_output_budget_returns_error(make_search, tools_config):
    search, _, _ = make_search(cfg=search_config(tools_config, max_output_chars=10))
    result = search.invoke({"query": QUERY})
    assert result.is_error and "输出预算不足" in result.text
    assert "tools.max_output_chars" in result.text and "query" in result.text


def test_search_does_not_follow_redirects(make_search):
    search, requests, _ = make_search(handler=lambda r: httpx.Response(
        302, headers={"location": "https://other.example/search"}))
    result = search.invoke({"query": QUERY})
    assert result.is_error and "302" in result.text and len(requests) == 1


def test_search_owns_only_clients_it_creates(tools_config, monkeypatch):
    client = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200, json={"results": []})))
    monkeypatch.setattr("mimir.tools.web.httpx.Client", lambda: client)
    assert search_web(QUERY, cfg=search_config(tools_config)) == []
    assert client.is_closed
