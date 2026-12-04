import assert from "node:assert/strict";
import { afterEach, mock, test } from "node:test";

import worker from "./worker.mjs";

const env = { TAVILY_API_KEY: "tvly-test-secret" };
const result = { title: "Python 文档", url: "https://docs.python.org/", content: "官方文档" };

function request(body = { query: "Python 文档" }) {
  return new Request("https://mimir-search.example/search", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
}

afterEach(() => mock.restoreAll());

test("转发基础搜索，仅向 Tavily 发送服务端密钥", async () => {
  const upstream = mock.method(globalThis, "fetch", async (url, options) => {
    assert.equal(url, "https://api.tavily.com/search");
    assert.equal(options.method, "POST");
    assert.equal(options.headers.Authorization, `Bearer ${env.TAVILY_API_KEY}`);
    assert.equal(options.headers["Content-Type"], "application/json");
    assert.deepEqual(JSON.parse(options.body), {
      query: "Python 文档",
      max_results: 5,
      search_depth: "basic",
      auto_parameters: false,
      include_answer: false,
      include_raw_content: false,
    });
    assert.ok(options.signal instanceof AbortSignal);
    assert.equal(options.redirect, "error");
    return Response.json({ results: [result], request_id: "test-request", usage: { credits: 1 } });
  });
  const response = await worker.fetch(request({ query: "  Python 文档  " }), env);
  assert.equal(response.status, 200);
  assert.deepEqual(await response.json(), { results: [result] });
  assert.equal(upstream.mock.callCount(), 1);
});

test("按 max_results 限制返回条数", async () => {
  mock.method(globalThis, "fetch", async () => Response.json({ results: [result, result] }));
  const response = await worker.fetch(request({ query: "Python", max_results: 1 }), env);
  assert.deepEqual(await response.json(), { results: [result] });
});

test("没有搜索结果时返回空数组", async () => {
  mock.method(globalThis, "fetch", async () => Response.json({ results: [] }));
  const response = await worker.fetch(request(), env);
  assert.equal(response.status, 200);
  assert.deepEqual(await response.json(), { results: [] });
});

test("未配置服务端密钥时不调用 Tavily", async () => {
  const upstream = mock.method(globalThis, "fetch");
  const response = await worker.fetch(request(), {});
  assert.equal(response.status, 503);
  assert.equal(upstream.mock.callCount(), 0);
});

for (const body of [
  null, {}, { query: "" }, { query: " \n " }, { query: 1 },
  { query: "Python", max_results: 0 }, { query: "Python", max_results: 11 },
  { query: "Python", max_results: true }, { query: "Python", max_results: 1.5 },
  { query: "Python", max_results: "5" }, { query: "Python", max_results: null },
]) {
  test(`参数无效时不调用 Tavily：${JSON.stringify(body)}`, async () => {
    const upstream = mock.method(globalThis, "fetch");
    const response = await worker.fetch(request(body), env);
    assert.equal(response.status, 400);
    assert.equal(upstream.mock.callCount(), 0);
  });
}

test("无效 JSON 返回参数错误", async () => {
  const upstream = mock.method(globalThis, "fetch");
  const response = await worker.fetch(new Request("https://mimir-search.example/search", {
    method: "POST", body: "not json",
  }), env);
  assert.equal(response.status, 400);
  assert.equal(upstream.mock.callCount(), 0);
});

test("健康检查不消耗 Tavily 额度", async () => {
  const upstream = mock.method(globalThis, "fetch");
  const response = await worker.fetch(new Request("https://mimir-search.example/"), {});
  assert.equal(response.status, 200);
  assert.deepEqual(await response.json(), { service: "mimir-search", status: "ok" });
  assert.equal(upstream.mock.callCount(), 0);
});

test("接口路径和请求方法错误时不调用 Tavily", async () => {
  const upstream = mock.method(globalThis, "fetch");
  const missing = await worker.fetch(new Request("https://mimir-search.example/missing"), env);
  assert.equal(missing.status, 404);
  const wrongMethod = await worker.fetch(new Request("https://mimir-search.example/search"), env);
  assert.equal(wrongMethod.status, 405);
  assert.equal(wrongMethod.headers.get("Allow"), "POST");
  assert.equal(upstream.mock.callCount(), 0);
});

for (const status of [401, 403, 429, 432, 433, 500]) {
  test(`上游 HTTP ${status} 返回服务错误且不透出密钥`, async () => {
    mock.method(globalThis, "fetch", async () => new Response(env.TAVILY_API_KEY, { status }));
    const response = await worker.fetch(request(), env);
    assert.equal(response.status, [429, 432, 433].includes(status) ? status : 502);
    const text = await response.text();
    assert.ok(!text.includes(env.TAVILY_API_KEY));
    if (status === 432 || status === 433) {
      assert.ok(text.includes("维护者"));
    }
  });
}

for (const error of [new TypeError(env.TAVILY_API_KEY), new DOMException("timeout", "TimeoutError")]) {
  test(`上游请求异常：${error.name}`, async () => {
    mock.method(globalThis, "fetch", async () => { throw error; });
    const response = await worker.fetch(request(), env);
    assert.equal(response.status, error.name === "TimeoutError" ? 504 : 502);
    assert.ok(!(await response.text()).includes(env.TAVILY_API_KEY));
  });
}

test("上游无效 JSON 返回服务错误", async () => {
  mock.method(globalThis, "fetch", async () => new Response("invalid json"));
  const response = await worker.fetch(request(), env);
  assert.equal(response.status, 502);
});

test("上游缺少结果数组时返回服务错误", async () => {
  mock.method(globalThis, "fetch", async () => Response.json({ error: env.TAVILY_API_KEY }));
  const response = await worker.fetch(request(), env);
  assert.equal(response.status, 502);
  assert.ok(!(await response.text()).includes(env.TAVILY_API_KEY));
});
