# Mimir 搜索代理

Tavily Key 只保存在这台服务器上，Mimir 客户端把查询 POST 到 `/search`，由代理转发给 Tavily。

## 部署（Docker + Nginx）

```bash
cd server/search_proxy
cp .env.example .env          # 填入 TAVILY_API_KEY，建议同时设置 MIMIR_PROXY_TOKENS
docker build -t mimir-search-proxy .
docker run -d --name mimir-search --restart=always --env-file .env -p 127.0.0.1:8787:8787 mimir-search-proxy
```

用 Nginx / Caddy 在前面做 HTTPS（客户端只接受 `https://`），反代到 `127.0.0.1:8787`，并设置 `MIMIR_PROXY_TRUST_XFF=1` 让限流按真实 IP 计算（直接暴露在公网时不要开启）。

验证：`curl -X POST https://你的域名/search -H "Content-Type: application/json" -d '{"query":"Mimir"}'`

## 接口

`POST /search`，请求 `{"query": "...", "max_results": 5}`，响应 `{"results": [{"title", "url", "content"}]}`（与 Tavily 兼容）。`GET /healthz` 用于探活。