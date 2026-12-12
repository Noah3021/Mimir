"""模型请求连接中断、限流（429）与服务端暂时异常（5xx）时的自动重试。"""
from __future__ import annotations

import threading
import time

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from tests.fakes import ScriptedChatModel, run_config


class APIConnectionError(Exception):
    """与 openai SDK 同名，按类名识别为可重试错误。"""


class RateLimitError(Exception):
    def __init__(self, msg: str = "rate limited", *, headers: dict[str, str] | None = None):
        super().__init__(msg)
        self.status_code = 429
        if headers is not None:
            self.headers = headers


class APIStatusError(Exception):
    def __init__(self, status_code: int, msg: str = "status error", *, headers: dict[str, str] | None = None):
        super().__init__(msg)
        self.status_code = status_code
        if headers is not None:
            self.headers = headers


@pytest.fixture
def delays(monkeypatch):
    seen = []

    def fake_wait(cancel_event: threading.Event, delay: float) -> bool:
        seen.append(delay)
        return cancel_event.is_set()

    monkeypatch.setattr("mimir.graph._wait_retry", fake_wait)
    return seen


def stream(graph, text="你好"):
    events, final = [], None
    for mode, data in graph.stream({"messages": [HumanMessage(text)]}, run_config(), stream_mode=["custom", "values"]):
        if mode == "custom":
            events.append(data)
        else:
            final = data
    return events, final


def test_retry_then_success(make_graph, delays):
    model = ScriptedChatModel(script=[APIConnectionError("断了"), APIConnectionError("又断了"), "终于好了"])
    events, final = stream(make_graph(model, max_stream_retries=5))
    assert final["messages"][-1].content == "终于好了"
    assert [type(m) for m in final["messages"]] == [HumanMessage, AIMessage]  # 失败的请求不留消息
    assert delays == [1, 2]
    retries = [e for e in events if e.get("type") == "retry"]
    assert [(e["attempt"], e["max"], e["delay"]) for e in retries] == [(1, 5, 1), (2, 5, 2)]
    assert "APIConnectionError" in retries[0]["error"]
    # 每次重发的请求内容一致
    assert [m.content for m in model.calls[0]] == [m.content for m in model.calls[2]]


def test_non_transient_error_not_retried(make_graph, delays):
    model = ScriptedChatModel(script=[ValueError("参数错误")])
    with pytest.raises(ValueError, match="参数错误"):
        stream(make_graph(model))
    assert len(model.calls) == 1
    assert delays == []


def test_retries_exhausted(make_graph, delays):
    model = ScriptedChatModel(script=[APIConnectionError(str(i)) for i in range(3)])
    with pytest.raises(APIConnectionError):
        stream(make_graph(model, max_stream_retries=2))
    assert len(model.calls) == 3
    assert delays == [1, 2]


def test_retry_disabled(make_graph, delays):
    model = ScriptedChatModel(script=[APIConnectionError("断了")])
    with pytest.raises(APIConnectionError):
        stream(make_graph(model, max_stream_retries=0))
    assert len(model.calls) == 1


def test_backoff_capped(make_graph, delays):
    model = ScriptedChatModel(script=[*[APIConnectionError(str(i)) for i in range(6)], "好"])
    stream(make_graph(model, max_stream_retries=6))
    assert delays == [1, 2, 4, 8, 8, 8]


def test_rate_limit_and_5xx_retry_with_retry_after(make_graph, delays):
    model = ScriptedChatModel(script=[
        RateLimitError("too many requests", headers={"Retry-After": "3"}),
        APIStatusError(503, "unavailable", headers={"Retry-After": "120"}),
        APIStatusError(529, "overloaded"),
        "恢复成功",
    ])
    events, final = stream(make_graph(model, max_stream_retries=5))
    assert final["messages"][-1].content == "恢复成功"
    # Retry-After=3 生效；Retry-After=120 被钳制到 60s；无头时按第 3 次指数退避 4s
    assert delays == [3.0, 60.0, 4]
    retries = [e for e in events if e.get("type") == "retry"]
    assert [(e["attempt"], e["delay"]) for e in retries] == [(1, 3.0), (2, 60.0), (3, 4)]


@pytest.mark.parametrize("status_code", [400, 401, 403, 404, 422])
def test_client_status_error_not_retried(make_graph, delays, status_code):
    model = ScriptedChatModel(script=[APIStatusError(status_code, "client error")])
    with pytest.raises(APIStatusError):
        stream(make_graph(model, max_stream_retries=3))
    assert len(model.calls) == 1
    assert delays == []


def test_retry_wait_interrupted_immediately_by_cancel_event(make_graph):
    """退避等待期间 cancel_event 置位时应立刻唤醒并结束本轮，不继续重试也不空等。"""
    cancel_event = threading.Event()
    model = ScriptedChatModel(script=[
        RateLimitError("slow down", headers={"Retry-After": "30"}),
        "不应被调用",
    ])
    graph = make_graph(model, max_stream_retries=3, cancel_event=cancel_event)

    def cancel_soon():
        time.sleep(0.05)
        cancel_event.set()

    started = time.perf_counter()
    worker = threading.Thread(target=cancel_soon, daemon=True)
    worker.start()
    events, final = stream(graph)
    elapsed = time.perf_counter() - started
    worker.join(timeout=2)

    assert elapsed < 2.0
    assert len(model.calls) == 1
    assert [e for e in events if e.get("type") == "retry"]
    assert [type(m) for m in final["messages"]] == [HumanMessage]
