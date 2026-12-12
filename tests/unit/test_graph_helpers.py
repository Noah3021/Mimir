"""graph.py 中的纯函数。"""
from __future__ import annotations

from datetime import UTC, datetime, timedelta
from email.utils import format_datetime

import pytest
from langchain_core.messages import AIMessage
from langchain_core.tools import tool
from langgraph.errors import GraphBubbleUp

from mimir.graph import (
    _adapt_for_profile,
    _execute_tool_call,
    _normalize_decision,
    context_state,
    extract_chunk,
    extract_retry_after,
    invalid_tool_call_message,
    is_transient_error,
    message_text,
)


class APIConnectionError(Exception):
    """与 openai SDK 同名，is_transient_error 按类名识别。"""


class SubConnError(APIConnectionError):
    pass


def chained(inner: BaseException, outer: BaseException) -> BaseException:
    try:
        try:
            raise inner
        except BaseException as e:
            raise outer from e
    except BaseException as e:
        return e


def test_transient_error_detection():
    assert is_transient_error(APIConnectionError())
    assert is_transient_error(SubConnError())
    assert is_transient_error(chained(APIConnectionError(), RuntimeError("wrapped")))
    assert not is_transient_error(ValueError("x"))


def test_transient_error_implicit_context():
    try:
        try:
            raise APIConnectionError()
        except APIConnectionError:
            raise RuntimeError("during handling")  # noqa: B904  测试 __context__
    except RuntimeError as e:
        assert is_transient_error(e)


def test_transient_error_cycle_terminates():
    a, b = ValueError("a"), ValueError("b")
    a.__cause__, b.__cause__ = b, a
    assert not is_transient_error(a)


def test_transient_error_real_httpx():
    httpx = pytest.importorskip("httpx")
    assert is_transient_error(httpx.ReadError("x"))
    assert is_transient_error(httpx.ConnectTimeout("x"))
    req = httpx.Request("POST", "https://api.example.com/v1/chat")
    for status in (429, 500, 502, 503, 504, 529):
        err = httpx.HTTPStatusError("transient", request=req, response=httpx.Response(status, request=req))
        assert is_transient_error(err)
    for status in (400, 401, 403, 404, 422):
        err = httpx.HTTPStatusError("client", request=req, response=httpx.Response(status, request=req))
        assert not is_transient_error(err)


def test_transient_error_api_status_and_rate_limit():
    class RateLimitError(Exception):
        pass

    class InternalServerError(Exception):
        pass

    class OverloadedError(Exception):
        pass

    class APIStatusError(Exception):
        def __init__(self, status_code: int):
            super().__init__(f"HTTP {status_code}")
            self.status_code = status_code

    class BadRequestError(APIStatusError):
        pass

    assert is_transient_error(RateLimitError("429"))
    assert is_transient_error(InternalServerError("500"))
    assert is_transient_error(OverloadedError("529"))
    assert is_transient_error(APIStatusError(429))
    assert is_transient_error(APIStatusError(529))
    assert is_transient_error(APIStatusError(503))
    assert not is_transient_error(BadRequestError(400))
    assert not is_transient_error(APIStatusError(401))
    assert not is_transient_error(APIStatusError(403))
    assert not is_transient_error(APIStatusError(404))
    assert not is_transient_error(APIStatusError(422))


def test_extract_retry_after_variants():
    class Resp:
        def __init__(self, headers):
            self.headers = headers

    class ApiErr(Exception):
        def __init__(self, *, headers=None, response=None):
            super().__init__("rate limited")
            if headers is not None:
                self.headers = headers
            if response is not None:
                self.response = response

    now = datetime(2026, 12, 12, 12, 0, 0, tzinfo=UTC)
    assert extract_retry_after(ApiErr(headers={"Retry-After": "5"})) == 5.0
    assert extract_retry_after(ApiErr(response=Resp({"retry-after": "1.5"}))) == 1.5
    assert extract_retry_after(ApiErr(headers={"Retry-After": "999"}), max_delay=60.0) == 60.0
    assert extract_retry_after(ApiErr(headers={"Retry-After": "-3"})) == 0.0
    assert extract_retry_after(ApiErr(headers={"Retry-After": "0"})) == 0.0
    assert extract_retry_after(ApiErr(headers={"retry-after-ms": "2500"})) == 2.5

    future_http_date = format_datetime(now + timedelta(seconds=12), usegmt=True)
    assert extract_retry_after(ApiErr(headers={"Retry-After": future_http_date}), now=now) == pytest.approx(12.0)

    far_future = format_datetime(now + timedelta(seconds=300), usegmt=True)
    assert extract_retry_after(ApiErr(headers={"Retry-After": far_future}), max_delay=30.0, now=now) == 30.0

    past_http_date = format_datetime(now - timedelta(seconds=10), usegmt=True)
    assert extract_retry_after(ApiErr(headers={"Retry-After": past_http_date}), now=now) == 0.0

    # 无效值跳过并继续查找异常链内层
    inner = ApiErr(response=Resp({"Retry-After": "7"}))
    outer = ApiErr(headers={"Retry-After": "not-a-number"})
    assert extract_retry_after(chained(inner, outer)) == 7.0
    assert extract_retry_after(ApiErr(headers={"Retry-After": "nan"})) is None
    assert extract_retry_after(ValueError("no headers")) is None


def test_extract_chunk_variants():
    assert extract_chunk(AIMessage("hi")) == ("", "hi")
    responses_api = AIMessage([{"type": "reasoning", "summary": [{"type": "summary_text", "text": "想"}]},
                               {"type": "output_text", "text": "答"}])
    assert extract_chunk(responses_api) == ("想", "答")
    claude = AIMessage([{"type": "thinking", "thinking": "T"}, {"type": "text", "text": "x"}, "y"])
    assert extract_chunk(claude) == ("T", "xy")
    deepseek = AIMessage("答", additional_kwargs={"reasoning_content": "R"})
    assert extract_chunk(deepseek) == ("R", "答")


def test_message_text():
    assert message_text(AIMessage([{"type": "thinking", "thinking": "T"}, {"type": "text", "text": "x"}])) == "x"
    assert message_text(AIMessage("plain")) == "plain"


@pytest.mark.parametrize("decision, expected", [
    ({"approved": True, "feedback": "ok"}, (True, "ok")),
    ({"approved": False}, (False, "")),
    (True, (True, "")),
    (False, (False, "")),
    ("y", (True, "")),
    (" YES ", (True, "")),
    ("是", (True, "")),
    ("n", (False, "")),
    (None, (False, "")),
])
def test_normalize_decision(decision, expected):
    assert _normalize_decision(decision) == expected


def test_adapt_for_profile():
    calls = [{"name": "read_file", "args": {"path": "a"}, "id": "c1", "type": "tool_call"}]
    invalid = [{"name": "edit_file", "args": "{bad", "id": "c2", "error": "JSONDecodeError",
                "type": "invalid_tool_call"}]
    other = AIMessage([{"type": "thinking", "thinking": "T"}, {"type": "text", "text": "x"}],
                      tool_calls=calls, invalid_tool_calls=invalid, id="m1",
                      response_metadata={"agent_profile": "other"})
    same = AIMessage("y", response_metadata={"agent_profile": "test"})
    legacy = AIMessage("z")
    out = _adapt_for_profile([other, same, legacy], "test")
    assert out[0].content == "x"
    assert out[0].id == "m1"
    assert out[0].tool_calls[0]["id"] == "c1"
    assert out[0].invalid_tool_calls[0]["id"] == "c2"
    assert out[1] is same and out[2] is legacy


def test_invalid_tool_call_message():
    msg = invalid_tool_call_message({"name": "edit_file", "args": "{bad", "id": "c_bad", "error": "Unterminated"})
    assert msg.tool_call_id == "c_bad"
    assert msg.name == "edit_file"
    assert msg.status == "error"
    assert "edit_file" in msg.content and "Unterminated" in msg.content and "{bad" in msg.content

    long_raw = "x" * 260
    fallback = invalid_tool_call_message({"name": "", "args": long_raw, "id": None, "error": None}, index=2)
    assert fallback.tool_call_id == "invalid_call_2"
    assert fallback.name == "unknown"
    assert "…" in fallback.content and len(fallback.content) < 300


def test_context_state_defaults():
    assert context_state({}) == ("", 0, 0)
    assert context_state({"summary": "s", "summary_cut": 3, "clear_before": 2}) == ("s", 3, 2)


def test_tool_control_flow_propagates_and_restores_call_id():
    from mimir.tools._common import current_tool_call_id

    @tool
    def bubble() -> str:
        """抛出图控制流异常。"""
        assert current_tool_call_id.get() == "c1"
        raise GraphBubbleUp("暂停")

    token = current_tool_call_id.set("outer")
    try:
        with pytest.raises(GraphBubbleUp, match="暂停"):
            _execute_tool_call(
                {"name": "bubble", "args": {}, "id": "c1"}, {"bubble": bubble}, (True, ""), 8000,
            )
        assert current_tool_call_id.get() == "outer"
    finally:
        current_tool_call_id.reset(token)
