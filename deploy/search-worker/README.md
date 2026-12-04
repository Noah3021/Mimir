# Mimir 搜索服务

部署在 Cloudflare Workers 的 Tavily 搜索接口，由维护者统一提供服务。Tavily API Key 保存在 Worker Secret 中，调用方只需发送搜索词和结果条数。

## 部署

维护者准备一个 Cloudflare 账号、一个 Tavily API Key，以及可运行 `node`、`npx` 的终端。使用 Workers 免费计划和默认的 `workers.dev` 域名即可开始。

在本目录执行：

```powershell
cd D:\Mimir\deploy\search-worker
npx wrangler login
npx wrangler deploy
npx wrangler secret put TAVILY_API_KEY
```

`login` 会打开浏览器，使用自己的 Cloudflare 账号登录并授权。`deploy` 输出实际的 Worker 地址。`secret put` 提示输入密钥时，粘贴自己的 Tavily API Key；密钥存储在 Cloudflare Secret 中。

部署命令只由维护者执行。Mimir 使用者无需 Cloudflare 或 Tavily 账号。

## 验证

打开部署命令输出的 Worker 根地址。正常返回：

```json
{"service":"mimir-search","status":"ok"}
```

根地址用于连通性检查，不调用 Tavily。

向同一地址下的 `/search` 发起 POST 请求，正文为：

```json
{"query":"Python 官方文档","max_results":5}
```

接口返回 `results` 数组，每项包含 `title`、`url`、`content`。这一步会执行一次真实 Tavily 基础搜索。

## 接口

- `POST /search`：JSON 请求，`query` 为非空字符串，`max_results` 默认 5，范围 1–10。
- 固定使用 Tavily 基础搜索，关闭自动参数选择、答案生成和原始正文返回。
- `GET /`：检查服务是否可访问，不校验 Tavily Key。
- 400 表示请求参数无效，429 表示搜索限流，432 / 433 表示服务额度耗尽，502 表示上游服务异常，503 表示维护者未配置密钥，504 表示请求超时。

## 接入 Mimir 发布版

取得实际的 `/search` 地址后，需将它接入 Mimir 发布版：客户端默认向该地址发送搜索词和结果条数，并在无需本地 Tavily Key 的情况下注册 `web_search`。Tavily 密钥仅由服务端保存。

## 使用限制

这是供客户端直接调用的公共搜索接口，所有请求共同使用维护者的 Tavily 额度。Tavily 免费计划当前每月提供 1,000 credits，基础搜索每次使用 1 credit；Cloudflare Workers 免费计划也有独立的请求额度。使用量应按全部用户合计估算。

服务可用性需要在实际用户网络中验证。根地址连通并不代表 Tavily 密钥有效，真实搜索请求才能验证完整链路。

## 离线测试

```powershell
node --test deploy/search-worker/worker.test.mjs
```

在仓库根目录运行。测试替换上游 HTTP 请求，不使用真实密钥、不消耗 Tavily 额度。

## 官方文档

- [Workers 部署](https://developers.cloudflare.com/workers/get-started/guide/)
- [Worker Secrets](https://developers.cloudflare.com/workers/configuration/secrets/)
- [Workers 使用限制](https://developers.cloudflare.com/workers/platform/limits/)
- [Tavily 搜索接口](https://docs.tavily.com/documentation/api-reference/endpoint/search)
- [Tavily 额度](https://docs.tavily.com/documentation/api-credits)
