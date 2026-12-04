/** Mimir 的 Tavily 搜索转发服务。 */
export default {
  async fetch(request, env) {
    const path = new URL(request.url).pathname;
    if (path === "/" && request.method === "GET") {
      return Response.json({ service: "mimir-search", status: "ok" });
    }
    if (path !== "/search") {
      return Response.json({ error: "接口不存在" }, { status: 404 });
    }
    if (request.method !== "POST") {
      return Response.json({ error: "请使用 POST 请求" }, {
        status: 405, headers: { Allow: "POST" },
      });
    }
    if (!env.TAVILY_API_KEY) {
      return Response.json({ error: "搜索服务尚未配置完成" }, { status: 503 });
    }

    let input;
    try {
      input = await request.json();
    } catch {
      return Response.json({ error: "请求正文必须为 JSON" }, { status: 400 });
    }
    const { query, max_results: maxResults = 5 } = input ?? {};
    if (typeof query !== "string" || !query.trim()) {
      return Response.json({ error: "query 必须为非空字符串" }, { status: 400 });
    }
    if (!Number.isInteger(maxResults) || maxResults < 1 || maxResults > 10) {
      return Response.json({ error: "max_results 必须为 1-10 的整数" }, { status: 400 });
    }

    try {
      const response = await fetch("https://api.tavily.com/search", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${env.TAVILY_API_KEY}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          query: query.trim(),
          max_results: maxResults,
          search_depth: "basic",
          auto_parameters: false,
          include_answer: false,
          include_raw_content: false,
        }),
        redirect: "error",
        signal: AbortSignal.timeout(20_000),
      });
      if (response.status === 429) {
        return Response.json({ error: "搜索请求过于频繁，请稍后重试" }, { status: 429 });
      }
      if (response.status === 432 || response.status === 433) {
        return Response.json({ error: "搜索服务额度已用尽，请联系维护者" }, { status: response.status });
      }
      if (!response.ok) {
        return Response.json({ error: "搜索服务暂不可用，请稍后重试" }, { status: 502 });
      }
      const data = await response.json();
      if (!Array.isArray(data.results)) {
        return Response.json({ error: "搜索服务返回格式无效" }, { status: 502 });
      }
      return Response.json({
        results: data.results.slice(0, maxResults).map((item) => ({
          title: item.title,
          url: item.url,
          content: item.content ?? "",
        })),
      });
    } catch (error) {
      if (error?.name === "TimeoutError" || error?.name === "AbortError") {
        return Response.json({ error: "搜索请求超时，请稍后重试" }, { status: 504 });
      }
      return Response.json({ error: "搜索服务暂不可用，请稍后重试" }, { status: 502 });
    }
  },
};
