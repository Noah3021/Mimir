"""搜索结果经过工具节点后保留错误状态、输出上限和外部数据标签。"""
from __future__ import annotations

import dataclasses

import httpx
import pytest
from langchain_core.messages import HumanMessage, ToolMessage

from mimir.tools.web import build_web_tools
from tests.fakes import ScriptedChatModel, run_config, tool_call


@pytest.mark.parametrize("status", [200, 429])
def test_search_results_through_graph(make_graph, tools_config, status):
    cfg = dataclasses.replace(tools_config, web_search_provider="tavily", web_search_api_key="test-search-key",
                              max_output_chars=240)
    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(status, json={"results": [
            {"title": "Python 文档", "url": "https://docs.python.org/", "content": "官方文档内容" * 100},
        ]})

    model = ScriptedChatModel(script=[tool_call("web_search", {"query": "Python 文档"}), "搜索完成"])
    with httpx.Client(transport=httpx.MockTransport(handler), trust_env=False) as client:
        graph = make_graph(model, tools=build_web_tools(cfg, client=client), max_tool_output_chars=240)
        final = graph.invoke({"messages": [HumanMessage("搜索 Python 文档")]}, run_config())

    message = next(m for m in final["messages"] if isinstance(m, ToolMessage))
    assert message.status == ("success" if status == 200 else "error")
    assert len(message.content) <= 240 and "test-search-key" not in message.content
    assert len(requests) == 1 and final["messages"][-1].content == "搜索完成"
    if status == 200:
        assert message.content.startswith('<external-data source="tavily 搜索：Python 文档">')
        assert message.content.endswith("</external-data>") and "已截断" in message.content
    else:
        assert "429" in message.content
