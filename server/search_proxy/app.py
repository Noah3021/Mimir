"""Mimir 搜索代理：Tavily Key 只保存在这台服务器上，客户端只能发起搜索。

环境变量：
  TAVILY_API_KEY          必填，Tavily Key
  MIMIR_PROXY_TOKENS      可选，逗号分隔的访问令牌；设置后客户端必须带 Authorization: Bearer <令牌>
  MIMIR_PROXY_RATE        可选，每个客户端 IP 每分钟最多请求数，默认 20
  MIMIR_PROXY_TRUST_XFF   设为 1 时取 X-Forwarded-For 最后一个地址作客户端 IP（仅在 Nginx 等反向代理之后启用）
"""
from __future__ import annotations

import hmac
import os
import time
from collections import defaultdict, deque

import httpx
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

TAVILY_URL = "https://api.tavily.com/search"
WINDOW = 60.0

app = FastAPI(title="Mimir search proxy", docs_url=None, redoc_url=None, openapi_url=None)
_hits: dict[str, deque[float]] = defaultdict(deque)


class SearchBody(BaseModel):
    query: str = Field(min_length=1, max_length=400, pattern=r"\S")
    max_results: int = Field(default=5, ge=1, le=10)


def _client_ip(request: Request) -> str:
    if os.environ.get("MIMIR_PROXY_TRUST_XFF") == "1":
        forwarded = request.headers.get("x-forwarded-for", "")
        if forwarded:
            return forwarded.split(",")[-1].strip()
    return request.client.host if request.client else "unknown"


def _check_token(request: Request) -> None:
    tokens = [t.strip() for t in os.environ.get("MIMIR_PROXY_TOKENS", "").split(",") if t.strip()]
    if not tokens:
        return
    supplied = request.headers.get("authorization", "").removeprefix("Bearer ").strip()
    if not any(hmac.compare_digest(supplied, t) for t in tokens):
        raise HTTPException(401, "invalid token")


def _check_rate(ip: str) -> None:
    limit = int(os.environ.get("MIMIR_PROXY_RATE", "20"))
    now = time.monotonic()
    hits = _hits[ip]
    while hits and now - hits[0] > WINDOW:
        hits.popleft()
    if len(hits) >= limit:
        raise HTTPException(429, "rate limit exceeded")
    hits.append(now)
    if len(_hits) > 10_000:  # 防止内存被大量不同 IP 撑大
        for key in [k for k, v in _hits.items() if not v or now - v[-1] > WINDOW]:
            del _hits[key]


@app.get("/healthz")
def healthz() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/search")
def search(body: SearchBody, request: Request) -> dict:
    _check_token(request)
    _check_rate(_client_ip(request))
    key = os.environ.get("TAVILY_API_KEY", "")
    if not key:
        raise HTTPException(503, "search backend not configured")
    try:
        response = httpx.post(
            TAVILY_URL,
            headers={"Authorization": f"Bearer {key}"},
            json={"query": body.query, "max_results": body.max_results, "search_depth": "basic",
                  "auto_parameters": False, "include_answer": False, "include_raw_content": False},
            timeout=20, follow_redirects=False,
        )
    except httpx.HTTPError:
        raise HTTPException(502, "upstream unreachable") from None
    if response.status_code in {432, 433}:
        raise HTTPException(503, "search quota exhausted")
    if response.status_code == 429:
        raise HTTPException(429, "upstream rate limit")
    if response.status_code != 200:
        raise HTTPException(502, "upstream error")
    # 只转发客户端需要的字段，不把上游的其他内容带出去。
    return {"results": [{"title": r["title"], "url": r["url"], "content": r.get("content") or ""}
                        for r in response.json()["results"][: body.max_results]]}
