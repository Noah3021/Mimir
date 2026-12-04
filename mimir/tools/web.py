"""联网工具的网页内容转换。"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from html.parser import HTMLParser
from urllib.parse import urljoin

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
