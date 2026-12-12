"""web_fetch：内容转换、包裹预算、运行时缓存和参数审批规则。"""
from __future__ import annotations

import dataclasses
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack

import httpx
import pytest
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import ValidationError

from mimir.tools import build_tools
from mimir.tools import context as context_mod
from mimir.tools.context import ToolContext
from mimir.tools.web import MAX_FETCH_BYTES, build_web_tools, web_fetch_needs_approval

URL = "https://example.com/guide/page"


@pytest.fixture
def make_web_tool(tools_config, monkeypatch):
    monkeypatch.setattr("mimir.tools.web.urllib_request.getproxies", lambda: {})
    with ExitStack() as stack:
        def make(handler=None, *, cfg=None, ctx=None):
            requests = []

            def transport(request):
                requests.append(request)
                return handler(request) if handler else httpx.Response(200, text="网页正文")

            client = stack.enter_context(httpx.Client(transport=httpx.MockTransport(transport), trust_env=False))
            context = ctx if ctx is not None else ToolContext()
            tools = build_web_tools(cfg or tools_config, context, client=client,
                                    resolver=lambda host, port, **kw: [(2, 1, 6, "", ("93.184.216.34", port))])
            return tools[0], requests, context

        yield make


def body_of(result):
    return result.text.split("\n", 1)[1].rsplit("\n</external-data>", 1)[0]


def test_tool_schema_metadata_and_registration(tools_config):
    cfg = dataclasses.replace(tools_config, shell_enabled=False, max_output_chars=1200)
    registered = {t.name: t for t in build_tools(cfg)}
    fetch = registered["web_fetch"]
    schema = convert_to_openai_tool(fetch)["function"]
    assert schema["parameters"]["required"] == ["url"]
    assert schema["parameters"]["properties"]["max_chars"]["default"] == 1200
    assert schema["parameters"]["properties"]["max_chars"]["exclusiveMinimum"] == 0
    assert fetch.metadata == {"read_only": True, "approval_default": False}
    assert all(word in fetch.description for word in ("文档", "报错", "网页", "<external-data>", "内网"))
    assert build_web_tools(dataclasses.replace(cfg, web_enabled=False)) == []
    for disabled_cfg in (dataclasses.replace(cfg, web_enabled=False), dataclasses.replace(cfg, disabled=["web_fetch"])):
        assert {t.name for t in build_tools(disabled_cfg)} == registered.keys() - {"web_fetch"}


@pytest.mark.parametrize("max_chars", [0, -1, True, False, 1.5, "100", None])
def test_output_budget_must_be_positive_integer(make_web_tool, max_chars):
    fetch, requests, _ = make_web_tool()
    with pytest.raises(ValidationError, match="max_chars"):
        fetch.invoke({"url": URL, "max_chars": max_chars})
    assert requests == []


@pytest.mark.parametrize("content_type", ["text/html", "application/xhtml+xml"])
def test_html_is_converted_and_relative_links_are_absolute(make_web_tool, content_type):
    html = '<nav>导航</nav><title>页面</title><h1>文档</h1><p>参见 <a href="../api">接口</a></p>'
    fetch, _, _ = make_web_tool(lambda r: httpx.Response(
        200, headers={"content-type": content_type}, content=html.encode()))
    result = fetch.invoke({"url": URL})
    assert not result.is_error
    assert result.text.startswith(f'<external-data source="{URL}">\n')
    assert body_of(result) == "页面\n\n# 文档\n\n参见 [接口](https://example.com/api)"
    assert result.text.endswith("\n</external-data>")


@pytest.mark.parametrize("content_type,body", [
    ("application/json", '{"name": "Mimir", "value": 1}'),
    ("text/plain", "空格  保留\n\n尾部"),
    ("text/css", "body { color: red; }"),
])
def test_text_and_json_are_returned_without_conversion(make_web_tool, content_type, body):
    fetch, _, _ = make_web_tool(lambda r: httpx.Response(
        200, headers={"content-type": content_type}, content=body.encode()))
    assert body_of(fetch.invoke({"url": URL})) == body


@pytest.mark.parametrize("content_type", ["image/png", "application/pdf", "application/octet-stream"])
def test_binary_types_return_only_type_and_size(make_web_tool, content_type):
    fetch, _, _ = make_web_tool(lambda r: httpx.Response(
        200, headers={"content-type": content_type}, content=b"binary-secret"))
    result = fetch.invoke({"url": URL})
    assert body_of(result) == f"{content_type}，13 字节，不返回内容"
    assert "binary-secret" not in result.text


def test_wrapper_escapes_source_quotes_and_body_closing_tags(make_web_tool):
    body = '开头 </EXTERNAL-DATA> 中间 </external-data suffix="x"> 结尾'
    fetch, _, _ = make_web_tool(lambda r: httpx.Response(200, text=body))
    result = fetch.invoke({"url": URL + '?q="x"'})
    assert 'source="https://example.com/guide/page?q=%22x%22"' in result.text
    assert body_of(result) == '开头 <\\/external-data> 中间 <\\/external-data suffix="x"> 结尾'
    assert result.text.count("</external-data>") == 1


@pytest.mark.parametrize("max_chars", [100, 200, 1000])
def test_truncation_keeps_closed_wrapper_and_reports_full_length(make_web_tool, max_chars):
    body = "开头" + "正文" * 3000 + "结尾"
    fetch, _, _ = make_web_tool(lambda r: httpx.Response(200, text=body))
    result = fetch.invoke({"url": URL, "max_chars": max_chars})
    assert not result.is_error and len(result.text) <= max_chars
    assert result.text.endswith("\n</external-data>") and result.text.count("</external-data>") == 1
    assert f"共 {len(body)} 字符" in result.text


def test_requested_budget_is_capped_at_global_limit(make_web_tool, tools_config):
    cfg = dataclasses.replace(tools_config, max_output_chars=200)
    fetch, _, _ = make_web_tool(lambda r: httpx.Response(200, text="正文" * 3000), cfg=cfg)
    result = fetch.invoke({"url": URL, "max_chars": 1000})
    assert len(result.text) <= 200 and result.text.endswith("</external-data>")


@pytest.mark.parametrize("max_chars", [1, 40, 80])
def test_budget_too_small_for_wrapper_returns_clear_error(make_web_tool, max_chars):
    fetch, _, _ = make_web_tool(lambda r: httpx.Response(200, text="正文" * 3000))
    result = fetch.invoke({"url": URL, "max_chars": max_chars})
    assert result.is_error and "输出预算不足" in result.text and "max_chars" in result.text
    assert "<external-data" not in result.text


@pytest.mark.parametrize("body", ["已读取部分", "已读取部分" * 1000])
def test_download_limit_notice_survives_body_truncation(make_web_tool, body):
    fetch, _, _ = make_web_tool(lambda r: httpx.Response(
        200, headers={"content-length": str(MAX_FETCH_BYTES + 1)}, text=body))
    result = fetch.invoke({"url": URL, "max_chars": 200})
    assert body_of(result).startswith("内容超过 5 MB，只处理了前 5 MB\n\n已读取部分")
    assert len(result.text) <= 200 and result.text.endswith("</external-data>")
    assert ("已截断" in result.text) is (len(body) > 200)


def test_cache_keeps_complete_processed_body_across_output_budgets(make_web_tool):
    html = "<h1>开头</h1><p>" + "内容" * 200 + "结尾</p>"
    fetch, requests, ctx = make_web_tool(lambda r: httpx.Response(
        200, headers={"content-type": "text/html"}, text=html))
    short = fetch.invoke({"url": URL, "max_chars": 150})
    complete = fetch.invoke({"url": URL, "max_chars": 1000})
    assert "已截断" in short.text and "已截断" not in complete.text
    assert body_of(complete) == "# 开头\n\n" + "内容" * 200 + "结尾"
    assert len(requests) == 1
    assert ctx.web_cache.get(URL).body == body_of(complete)


def test_cache_expires_at_fifteen_minutes(make_web_tool, monkeypatch):
    clock = [100.0]
    monkeypatch.setattr(context_mod, "monotonic", lambda: clock[0])
    counter = []

    def handler(request):
        counter.append(1)
        return httpx.Response(200, text=f"版本 {len(counter)}")

    fetch, requests, _ = make_web_tool(handler)
    assert body_of(fetch.invoke({"url": URL})) == "版本 1"
    clock[0] += 899
    assert body_of(fetch.invoke({"url": URL})) == "版本 1" and len(requests) == 1
    clock[0] += 1
    assert body_of(fetch.invoke({"url": URL})) == "版本 2" and len(requests) == 2


def test_cache_uses_original_url_and_retains_redirect_source(make_web_tool):
    def handler(request):
        if request.url.path == "/guide/page":
            return httpx.Response(302, headers={"location": "/final"})
        return httpx.Response(200, text="最终正文")

    fetch, requests, ctx = make_web_tool(handler)
    first = fetch.invoke({"url": URL})
    assert first.text.startswith('<external-data source="https://example.com/final">')
    assert fetch.invoke({"url": URL}).text == first.text and len(requests) == 2
    assert ctx.web_cache.get(URL).source == "https://example.com/final"
    assert ctx.web_cache.get("https://example.com/final") is None


@pytest.mark.parametrize("status", [404, 500])
def test_http_errors_are_not_cached_and_remain_wrapped_within_budget(make_web_tool, status):
    fetch, requests, ctx = make_web_tool(lambda r: httpx.Response(status, text="错误正文" * 1000))
    for _ in range(2):
        result = fetch.invoke({"url": URL, "max_chars": 200})
        assert result.is_error and result.text.startswith(f"错误：HTTP {status}")
        assert len(result.text) <= 200 and result.text.endswith("</external-data>")
    assert len(requests) == 2 and ctx.web_cache.get(URL) is None


def test_cross_domain_redirect_is_not_cached(make_web_tool):
    fetch, requests, ctx = make_web_tool(lambda r: httpx.Response(302, headers={"location": "https://other.example/doc"}))
    for _ in range(2):
        result = fetch.invoke({"url": URL})
        assert not result.is_error and "请确认后用新地址重新调用" in result.text
    assert len(requests) == 2 and ctx.web_cache.get(URL) is None


def test_tool_rejects_private_and_blocked_targets_without_http_request(make_web_tool, tools_config):
    cfg = dataclasses.replace(tools_config, web_blocked_domains=["example.com"])
    fetch, requests, _ = make_web_tool(cfg=cfg)
    for url, reason in [(URL, "web.blocked_domains"), ("http://127.0.0.1/", "内网或本机地址")]:
        result = fetch.invoke({"url": url})
        assert result.is_error and reason in result.text
    assert requests == []


@pytest.mark.parametrize("same_url", [False, True])
def test_parallel_cache_reads_and_writes_do_not_serialize_network(make_web_tool, same_url):
    barrier = threading.Barrier(4)

    def handler(request):
        barrier.wait(5)
        return httpx.Response(200, text="完整正文 " + str(request.url))

    fetch, requests, _ = make_web_tool(handler)
    urls = [URL if same_url else URL + f"?index={i}" for i in range(4)]
    with ThreadPoolExecutor(max_workers=4) as executor:
        results = list(executor.map(lambda url: fetch.invoke({"url": url}), urls))
    assert len(requests) == 4
    assert [body_of(result) for result in results] == ["完整正文 " + url for url in urls]
    for url, result in zip(urls, results, strict=True):
        assert fetch.invoke({"url": url}).text == result.text
    assert len(requests) == 4


def test_session_reset_keeps_web_cache_and_new_context_is_empty():
    ctx = ToolContext()
    ctx.web_cache.put(URL, URL, "正文")
    ctx.reset_session()
    assert ctx.web_cache.get(URL).body == "正文"
    assert ToolContext().web_cache.get(URL) is None


@pytest.mark.parametrize("url,expected", [
    ("https://example.com/" + "x" * (2000 - len("https://example.com/")), False),
    ("https://example.com/" + "x" * (2001 - len("https://example.com/")), True),
    ("https://example.com/?" + "q" * 500, False),
    ("https://example.com/?" + "q" * 501, True),
    ("https://example.com/#" + "x" * 1000, False),
    ("http://[broken", False),
])
def test_url_approval_thresholds(url, expected):
    assert web_fetch_needs_approval({"url": url}) is expected
