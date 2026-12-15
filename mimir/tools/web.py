"""联网工具的网页转换、请求、搜索和访问限制。"""
from __future__ import annotations

import re
import socket
import ssl
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass, field
from html.parser import HTMLParser
from ipaddress import IPv4Address, IPv6Address, ip_address, ip_network
from urllib import request as urllib_request
from urllib.parse import urljoin, urlsplit

import httpx
from langchain_core.tools import BaseTool, tool
from pydantic import BaseModel, Field

from .. import __version__
from ..config import ToolsConfig
from ._common import ToolResult, escape_external_data, fail, set_meta, truncate_output, wrap_external_data
from .context import ToolContext

_DROP_TAGS = {"script", "style", "nav", "footer", "noscript", "template", "svg", "iframe"}
_VOID_TAGS = {
    "area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source", "track", "wbr",
}
_BLOCK_TAGS = {
    "address", "article", "aside", "blockquote", "caption", "dd", "details", "div", "dl", "dt", "fieldset",
    "figcaption", "figure", "form", "header", "hr", "li", "main", "p", "section", "summary", "td", "th", "tr",
}


@dataclass
class _Element:
    tag: str
    attrs: dict[str, str | None] = field(default_factory=dict)
    children: list[_Element | str] = field(default_factory=list)


class _PageParser(HTMLParser):
    """收集正文结构；结束标签缺失时，由父级结束或文档结束收尾。"""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.root = _Element("")
        self.stack = [self.root]

    def _close_open(self, tags: set[str], boundaries: set[str]) -> None:
        for i in range(len(self.stack) - 1, 0, -1):
            tag = self.stack[i].tag
            if tag in tags:
                del self.stack[i:]
                return
            if tag in boundaries:
                return

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        # li、单元格和行的结束标签可以省略；补全时不能跨出被丢弃的子树。
        if tag == "li":
            self._close_open({"li"}, {"ul", "ol"} | _DROP_TAGS)
        elif tag in {"td", "th"}:
            self._close_open({"td", "th"}, {"tr", "table"} | _DROP_TAGS)
        elif tag == "tr":
            self._close_open({"tr"}, {"table"} | _DROP_TAGS)
        if tag in _BLOCK_TAGS or tag in {"ul", "ol", "table", "pre"} or re.fullmatch(r"h[1-6]", tag):
            self._close_open({"p"}, {"li", "td", "th", "pre"} | _DROP_TAGS)
        node = _Element(tag, dict(attrs))
        self.stack[-1].children.append(node)
        if tag not in _VOID_TAGS:
            self.stack.append(node)

    def handle_endtag(self, tag: str) -> None:
        self._close_open({tag}, set())

    def handle_data(self, data: str) -> None:
        self.stack[-1].children.append(data)


def _plain_text(node: _Element | str) -> str:
    if isinstance(node, str):
        return node
    if node.tag in _DROP_TAGS:
        return ""
    if node.tag == "br":
        return "\n"
    if node.tag == "img":
        return node.attrs.get("alt") or ""
    return "".join(_plain_text(child) for child in node.children)


def _code_fence(text: str, minimum: int) -> str:
    return "`" * max(minimum, max((len(run) + 1 for run in re.findall(r"`+", text)), default=0))


class _MarkdownRenderer:
    def __init__(self, base_url: str) -> None:
        self.base_url = base_url
        self.title = ""

    def _children(self, node: _Element) -> str:
        parts: list[str] = []
        for child in node.children:
            text = self.render(child)
            if not text:
                continue
            if parts and text.startswith("\n"):
                parts[-1] = parts[-1].rstrip(" ")
            if parts and parts[-1].endswith(("\n", " ")):
                text = text.lstrip(" ")
            if text:
                parts.append(text)
        return "".join(parts)

    def _list(self, node: _Element) -> str:
        try:
            number = int(node.attrs.get("start") or "1")
        except ValueError:
            number = 1
        items = []
        for child in node.children:
            if isinstance(child, str) or child.tag != "li":
                continue
            marker = f"{number}. " if node.tag == "ol" else "- "
            content = _normalize_markdown(self._children(child))
            lines = content.split("\n")
            item = marker + lines[0]
            for line in lines[1:]:
                item += "\n" + (" " * len(marker) + line if line else "")
            items.append(item)
            number += 1
        return "\n\n" + "\n".join(items) + "\n\n"

    def _table(self, node: _Element) -> str:
        def rows(parent: _Element):
            for child in parent.children:
                if isinstance(child, str):
                    continue
                if child.tag == "tr":
                    yield child
                elif child.tag in {"thead", "tbody", "tfoot"}:
                    yield from rows(child)

        data = []
        for row in rows(node):
            cells = []
            for cell in row.children:
                if isinstance(cell, str) or cell.tag not in {"td", "th"}:
                    continue
                text = _normalize_markdown(self._children(cell))
                cells.append(re.sub(r"\n+", "<br>", text).replace("|", r"\|"))
            if cells:
                data.append(cells)
        if not data:
            return ""
        width = max(len(row) for row in data)
        lines = ["| " + " | ".join(row + [""] * (width - len(row))) + " |" for row in data]
        lines.insert(1, "| " + " | ".join(["---"] * width) + " |")
        caption = "".join(self.render(child) for child in node.children
                          if isinstance(child, _Element) and child.tag == "caption")
        return "\n\n" + caption + "\n".join(lines) + "\n\n"

    def render(self, node: _Element | str) -> str:
        if isinstance(node, str):
            return re.sub(r"\s+", " ", node)
        tag = node.tag
        if tag in _DROP_TAGS:
            return ""
        if tag == "title":
            if not self.title:
                self.title = re.sub(r"\s+", " ", _plain_text(node)).strip()
            return ""
        if tag == "pre":
            content = _plain_text(node)
            classes = (node.attrs.get("class") or "").split()
            for child in node.children:
                if isinstance(child, _Element) and child.tag == "code":
                    classes.extend((child.attrs.get("class") or "").split())
            language = next((c.removeprefix("language-") for c in classes
                             if re.fullmatch(r"language-[\w+.-]+", c)), "")
            fence = _code_fence(content, 3)
            end = "" if content.endswith("\n") else "\n"
            return f"\n\n{fence}{language}\n{content}{end}{fence}\n\n"
        if tag == "code":
            content = re.sub(r"\s+", " ", _plain_text(node)).strip()
            if not content:
                return ""
            fence = _code_fence(content, 1)
            padding = " " if content.startswith("`") or content.endswith("`") else ""
            return f"{fence}{padding}{content}{padding}{fence}"
        if tag == "img":
            return re.sub(r"\s+", " ", node.attrs.get("alt") or "")
        if tag == "br":
            return "\n"
        if tag in {"ul", "ol"}:
            return self._list(node)
        if tag == "table":
            return self._table(node)

        content = self._children(node)
        if tag == "a":
            href = node.attrs.get("href")
            if href is None or re.match(r"javascript:", href.strip(), re.IGNORECASE):
                return content
            try:
                url = urljoin(self.base_url, href.strip())
            except ValueError:
                return content
            url = url.replace(" ", "%20").replace("(", r"\(").replace(")", r"\)")
            return f"[{content.strip()}]({url})" if content.strip() else ""
        if re.fullmatch(r"h[1-6]", tag):
            return "\n\n" + "#" * int(tag[1]) + " " + content.strip() + "\n\n"
        if tag in _BLOCK_TAGS:
            return "\n\n" + content.strip() + "\n\n"
        return content


def _normalize_markdown(text: str) -> str:
    """收拢正文空行，保留代码围栏内的原始空白。"""
    lines: list[str] = []
    fence = ""
    for line in text.split("\n"):
        if fence:
            lines.append(line)
            if line.strip() == fence:
                fence = ""
            continue
        match = re.fullmatch(r"\s*(`{3,})[^`]*", line)
        if match:
            fence = match[1]
        line = line.rstrip()
        if line.strip():
            lines.append(line)
        elif lines and lines[-1]:
            lines.append("")
    return "\n".join(lines).strip()


def html_to_markdown(html: str, base_url: str) -> str:
    """把网页正文转成 Markdown，补全相对链接并保留代码块空白。"""
    parser = _PageParser()
    parser.feed(html)
    parser.close()
    renderer = _MarkdownRenderer(base_url)
    body = _normalize_markdown(renderer.render(parser.root))
    return "\n\n".join(part for part in (renderer.title, body) if part)


MAX_FETCH_BYTES = 5 * 1024 * 1024
_MAX_REDIRECTS = 5
_FAKE_IP_NETWORK = ip_network("198.18.0.0/15")
_SHARED_NETWORK = ip_network("100.64.0.0/10")
_FETCH_HEADERS = {
    "User-Agent": f"Mimir/{__version__}",
    "Accept": "text/html,application/json,text/*;q=0.9,*/*;q=0.5",
}
_CHARSET_PATTERN = re.compile(r"charset\s*=\s*['\"]?\s*([\w.-]+)", re.IGNORECASE)


@dataclass
class FetchResult:
    """请求结果：text 是解码后的正文，message 非空时直接向用户报告。"""

    url: str
    text: str = ""
    content_type: str = ""
    size: int = 0
    truncated: bool = False
    message: str = ""
    is_error: bool = False

    @property
    def notice(self) -> str:
        return "内容超过 5 MB，只处理了前 5 MB" if self.truncated else ""


def _restricted_address(address: IPv4Address | IPv6Address) -> bool:
    if isinstance(address, IPv6Address) and address.ipv4_mapped is not None:
        address = address.ipv4_mapped
    if isinstance(address, IPv4Address):
        if address in _FAKE_IP_NETWORK:
            return False
        # 共享地址段的 is_private 等属性均为 False，但同样属于需求限定的拒绝范围。
        if address in _SHARED_NETWORK:
            return True
    return (address.is_private or address.is_loopback or address.is_link_local
            or address.is_reserved or address.is_unspecified or address.is_multicast)


def _uses_proxy(url: httpx.URL) -> bool:
    proxies = urllib_request.getproxies()
    return bool((proxies.get(url.scheme) or proxies.get("all"))
                and not urllib_request.proxy_bypass(url.netloc.decode("ascii")))


def _check_fetch_target(url: httpx.URL, cfg: ToolsConfig, resolver: Callable) -> str | None:
    host = url.raw_host.decode("ascii").lower().rstrip(".")
    if url.scheme not in {"http", "https"} or not host:
        return "错误：URL 必须是包含主机名的 http / https 地址，请检查后重试"
    for domain in cfg.web_blocked_domains:
        if host == domain or (domain.startswith("*.") and host.endswith(domain[1:])):
            return f"错误：{host} 在 web.blocked_domains 中，已拒绝访问"
    if cfg.web_allow_private_network:
        return None
    denied = (f"错误：{host} 解析到内网或本机地址，默认不允许访问；"
              "需要访问本地服务时在配置里设置 web.allow_private_network: true")
    if host == "localhost" or host.endswith(".localhost"):
        return denied
    try:
        address = ip_address(host)
    except ValueError:
        if _uses_proxy(url):
            return None
        try:
            addresses = resolver(host, url.port or (443 if url.scheme == "https" else 80), type=socket.SOCK_STREAM)
        except OSError:
            return f"错误：无法解析域名 {host}，请检查域名拼写、网络或代理设置后重试"
        if not addresses:
            return f"错误：无法解析域名 {host}，请检查域名拼写、网络或代理设置后重试"
        if any(_restricted_address(ip_address(info[4][0])) for info in addresses):
            return denied
        return None
    return denied if _restricted_address(address) else None


def _decode_fetch_body(data: bytes, content_type: str) -> str:
    encodings = []
    charset = _CHARSET_PATTERN.search(content_type)
    if charset:
        encodings.append(charset[1])
    if content_type.partition(";")[0].strip().lower() in {"text/html", "application/xhtml+xml"}:
        for meta in re.finditer(r"<meta\b[^>]*>", data[:2048].decode("latin-1"), re.IGNORECASE):
            charset = _CHARSET_PATTERN.search(meta[0])
            if charset:
                encodings.append(charset[1])
    for encoding in encodings:
        try:
            return data.decode(encoding, errors="replace")
        except LookupError:
            continue
    return data.decode("utf-8", errors="replace")


def _wrap_external_data(text: str, source: str) -> str:
    return wrap_external_data(source, text)


def _escape_external_data(text: str) -> str:
    return escape_external_data(text)


def _request_failure(url: str, error: httpx.RequestError) -> FetchResult:
    cause: BaseException | None = error
    while cause is not None:
        if isinstance(cause, ssl.SSLError):
            return FetchResult(url, is_error=True,
                               message="错误：TLS 证书校验或握手失败，请检查系统时间、证书和代理设置后重试")
        cause = cause.__cause__ or cause.__context__
    if isinstance(error, httpx.TimeoutException):
        message = "错误：请求超时（20 秒），请稍后重试或检查网络与代理设置"
    elif isinstance(error, httpx.ConnectError):
        message = "错误：无法连接目标地址，请检查网址、网络或代理设置后重试"
    else:
        message = "错误：网络请求失败，请检查网络与代理设置后重试"
    return FetchResult(url, is_error=True, message=message)


def fetch_url(
    url: str,
    *,
    cfg: ToolsConfig,
    client: httpx.Client | None = None,
    resolver: Callable = socket.getaddrinfo,
) -> FetchResult:
    """按访问限制抓取至多 5 MB；注入的客户端由调用方管理，重定向逐跳校验。"""
    try:
        urlsplit(url)  # httpx 会把未闭合的 IPv6 方括号编码为主机名，这里先检查 URL 语法。
        target = httpx.URL(url)
    except (httpx.InvalidURL, ValueError):
        return FetchResult(url, is_error=True, message="错误：URL 无效，请检查 http / https 地址后重试")
    error = _check_fetch_target(target, cfg, resolver)
    if error:
        return FetchResult(str(target), is_error=True, message=error)

    context = httpx.Client() if client is None else nullcontext(client)
    with context as http:
        redirects = 0
        while True:
            current = str(target)
            try:
                with http.stream("GET", target, headers=_FETCH_HEADERS, timeout=httpx.Timeout(20),
                                 follow_redirects=False) as response:
                    if response.has_redirect_location:
                        try:
                            urlsplit(response.headers["location"])
                            destination = target.join(response.headers["location"])
                        except (httpx.InvalidURL, ValueError):
                            return FetchResult(current, is_error=True,
                                               message="错误：重定向地址无效，请检查目标网址后重试")
                        error = _check_fetch_target(destination, cfg, resolver)
                        if error:
                            return FetchResult(str(destination), is_error=True, message=error)
                        old_host = target.raw_host.decode("ascii").lower().removeprefix("www.")
                        new_host = destination.raw_host.decode("ascii").lower().removeprefix("www.")
                        if old_host != new_host:
                            return FetchResult(current,
                                               message=f"该地址重定向到 {destination}，请确认后用新地址重新调用")
                        if redirects >= _MAX_REDIRECTS:
                            return FetchResult(current, is_error=True,
                                               message="错误：重定向超过 5 跳，请检查网址后重试")
                        redirects += 1
                        target = destination
                        continue

                    try:
                        length = int(response.headers.get("content-length", "0"))
                    except ValueError:
                        length = 0
                    data = bytearray()
                    truncated = length > MAX_FETCH_BYTES
                    for chunk in response.iter_bytes(chunk_size=64 * 1024):
                        data.extend(chunk[:MAX_FETCH_BYTES - len(data)])
                        if len(data) >= MAX_FETCH_BYTES:
                            truncated = True
                            break
                    content_type = response.headers.get("content-type", "application/octet-stream")
                    text = _decode_fetch_body(bytes(data), content_type)
                    result = FetchResult(current, text=text, size=len(data), truncated=truncated,
                                         content_type=content_type.partition(";")[0].strip().lower())
                    if response.is_error:
                        result.is_error = True
                        result.message = f"错误：HTTP {response.status_code} {response.reason_phrase}"
                        if text:
                            result.message += "\n" + _wrap_external_data(text[:500], current)
                        if result.notice:
                            result.message += "\n" + result.notice
                    return result
            except httpx.RequestError as e:
                return _request_failure(current, e)


def web_fetch_needs_approval(args: dict) -> bool:
    """超长 URL 或查询参数可能带出数据，转为人工确认。"""
    url = str(args.get("url") or "")
    if len(url) > 2000:
        return True
    try:
        return len(urlsplit(url).query) > 500
    except ValueError:
        return False  # 无效 URL 由请求层报告，不需要用户确认。


def _format_web_content(body: str, source: str, limit: int) -> ToolResult:
    """先转义、再截断正文，给外部数据标签留足预算。"""
    escaped = _escape_external_data(body)
    budget = limit - len(_wrap_external_data("", source))
    clipped = truncate_output(escaped, max(0, budget), keep="head")
    if budget < 0 or len(clipped) > budget:
        return fail("输出预算不足以容纳网页来源、闭合标签和截断提示，请增大 max_chars 或缩短 URL")
    return ToolResult(_wrap_external_data(clipped, source))


def search_web(
    query: str,
    max_results: int = 5,
    *,
    cfg: ToolsConfig,
    client: httpx.Client | None = None,
) -> list[dict[str, str]]:
    """调用 Tavily 或自建搜索代理，返回标题、地址和摘要；客户端由创建方管理。

    proxy 模式下 Tavily Key 只保存在服务端，本机仅发送查询，api_key（如有）只是代理的访问令牌。
    """
    context = httpx.Client() if client is None else nullcontext(client)
    if cfg.web_search_provider == "proxy":
        url = cfg.web_search_endpoint
        headers = {"Authorization": f"Bearer {cfg.web_search_api_key}"} if cfg.web_search_api_key else {}
    else:
        url = "https://api.tavily.com/search"
        headers = {"Authorization": f"Bearer {cfg.web_search_api_key}"}
    with context as http:
        response = http.post(
            url,
            headers=headers,
            json={"query": query, "max_results": max_results, "search_depth": "basic", "auto_parameters": False,
                  "include_answer": False, "include_raw_content": False},
            timeout=20, follow_redirects=False,
        )
        response.raise_for_status()
        return [{"title": item["title"], "url": item["url"], "snippet": item.get("content") or ""}
                for item in response.json()["results"][:max_results]]


def search_error_message(error: Exception, provider: str = "tavily") -> str:
    """搜索工具和 doctor 共用的错误提示，不包含服务端正文或密钥。"""
    name = "搜索代理" if provider == "proxy" else "Tavily 搜索"
    if isinstance(error, httpx.HTTPStatusError):
        status = error.response.status_code
        if status in {401, 403}:
            return f"{name}鉴权失败（HTTP {status}），请检查 tools.web.search.api_key"
        if status in {432, 433}:
            return f"{name}额度已达上限（HTTP {status}），请在 Tavily 控制台检查套餐或付费额度"
        if status == 429:
            return f"{name}请求过于频繁（HTTP 429），请稍后重试"
        return f"{name}失败（HTTP {status}），请检查搜索服务后重试"
    if isinstance(error, httpx.RequestError):
        return _request_failure("", error).message
    return f"{name}响应格式无效，请检查搜索服务配置后重试"


def search_configured(cfg: ToolsConfig) -> bool:
    """tavily 需要 Key；proxy 只需要代理地址（令牌可选）。"""
    if cfg.web_search_provider == "tavily":
        return bool(cfg.web_search_api_key)
    return cfg.web_search_provider == "proxy" and bool(cfg.web_search_endpoint)


def build_web_tools(
    cfg: ToolsConfig,
    ctx: ToolContext | None = None,
    *,
    client: httpx.Client | None = None,
    resolver: Callable = socket.getaddrinfo,
) -> list[BaseTool]:
    if not cfg.web_enabled:
        return []
    cache = (ctx if ctx is not None else ToolContext()).web_cache

    class WebFetchArgs(BaseModel):
        """网页地址与单次输出预算。"""

        url: str = Field(min_length=1, description="要读取的 http / https 网页地址")
        max_chars: int = Field(default=cfg.max_output_chars, gt=0, strict=True,
                               description="返回的最大字符数，必须为正整数")

    @tool(args_schema=WebFetchArgs)
    def web_fetch(url: str, max_chars: int = cfg.max_output_chars) -> ToolResult:
        """抓取网页，用于查文档、查报错和读取网页正文。HTML 转为 Markdown，结果在 <external-data> 中；默认拒绝访问内网或本机地址。"""  # noqa: E501
        limit = min(max_chars, cfg.max_output_chars)
        entry = cache.get(url)
        if entry is None:
            result = fetch_url(url, cfg=cfg, client=client, resolver=resolver)
            if result.message:
                if result.is_error and result.text:
                    prefix = result.message.split("\n", 1)[0] + "\n"
                    notice = "\n" + result.notice if result.notice else ""
                    excerpt = _format_web_content(result.text[:500], result.url, limit - len(prefix) - len(notice))
                    if excerpt.is_error:
                        return excerpt
                    return ToolResult(prefix + excerpt.text + notice, is_error=True)
                return ToolResult(truncate_output(result.message, limit, keep="head"), is_error=result.is_error)
            if result.content_type in {"text/html", "application/xhtml+xml"}:
                body = html_to_markdown(result.text, result.url)
            elif result.content_type == "application/json" or result.content_type.startswith("text/"):
                body = result.text
            else:
                body = f"{result.content_type}，{result.size} 字节，不返回内容"
            if result.notice:
                body = result.notice + "\n\n" + body
            entry = cache.put(url, result.url, body)
        return _format_web_content(entry.body, entry.source, limit)

    set_meta(web_fetch, read_only=True, approval_default=False)
    if not search_configured(cfg):
        return [web_fetch]

    class WebSearchArgs(BaseModel):
        """搜索关键词与返回条数。"""

        query: str = Field(min_length=1, pattern=r"\S", description="要搜索的关键词，不能为空白")
        max_results: int = Field(default=5, ge=1, le=10, strict=True, description="返回结果条数，范围 1-10")

    @tool(args_schema=WebSearchArgs)
    def web_search(query: str, max_results: int = 5) -> ToolResult:
        """使用 Tavily 搜索互联网，查找文档、报错和资料，返回标题、链接与摘要；结果在 <external-data> 中。"""
        query = query.strip()
        try:
            results = search_web(query, max_results, cfg=cfg, client=client)
        except (httpx.HTTPError, ValueError, KeyError, TypeError) as e:
            return fail(search_error_message(e, cfg.web_search_provider))
        body = "\n\n".join(f'{i}. {item["title"]} — {item["url"]}\n{item["snippet"][:300]}'
                           for i, item in enumerate(results, 1)) or "没有找到相关结果"
        result = _format_web_content(body, f"{cfg.web_search_provider} 搜索：{query}", cfg.max_output_chars)
        if result.is_error:
            return fail("输出预算不足以容纳搜索来源、闭合标签和截断提示，请增大 tools.max_output_chars 或缩短 query")
        return result

    set_meta(web_search, read_only=True, approval_default=False)
    return [web_fetch, web_search]
