"""网页转 Markdown：正文结构、链接、代码空白和残缺 HTML。"""
from __future__ import annotations

from pathlib import Path

import pytest

from mimir.tools.web import html_to_markdown

BASE_URL = "https://docs.example.com/guide/index.html"
FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "web"


@pytest.mark.parametrize("tag", ["script", "style", "nav", "footer", "noscript", "template", "svg", "iframe"])
def test_non_body_subtrees_are_removed(tag):
    html = f"<p>开头</p><{tag}><div>不应保留<span>隐藏内容</span></div></{tag}><p>结尾</p>"
    assert html_to_markdown(html, BASE_URL) == "开头\n\n结尾"


@pytest.mark.parametrize("tag", ["script", "style", "nav", "footer", "noscript", "template", "svg", "iframe"])
def test_hidden_subtree_does_not_close_the_surrounding_paragraph(tag):
    html = f"<p>开头<{tag}><div>隐藏内容</div></{tag}>结尾</p>"
    assert html_to_markdown(html, BASE_URL) == "开头结尾"


def test_template_items_do_not_close_the_surrounding_list_item():
    html = "<ul><li>第一项<template><li>隐藏项<li>另一隐藏项</template></li><li>第二项</li></ul>"
    assert html_to_markdown(html, BASE_URL) == "- 第一项\n- 第二项"


@pytest.mark.parametrize("level", range(1, 7))
def test_heading_levels(level):
    assert html_to_markdown(f"<h{level}>标题</h{level}>", BASE_URL) == "#" * level + " 标题"


def test_paragraphs_breaks_entities_and_whitespace():
    html = "\n <p> 一段  <span> 文字 </span> &amp; 内容&nbsp; </p><p>下一段<br> 换行<br/>末行</p>\n"
    assert html_to_markdown(html, BASE_URL) == "一段 文字 & 内容\n\n下一段\n换行\n末行"


def test_blank_lines_are_limited_outside_code():
    html = "<div><p>第一段</p></div><div>\n\n<p>第二段</p><br><br><br><p>第三段</p></div>"
    assert html_to_markdown(html, BASE_URL) == "第一段\n\n第二段\n\n第三段"


def test_nested_unordered_and_ordered_lists():
    html = """<ul>
      <li>第一项<ul><li>子项</li><li>另一子项</li></ul></li>
      <li>第二项<ol><li>步骤一</li><li>步骤二</li></ol></li>
    </ul>"""
    assert html_to_markdown(html, BASE_URL) == (
        "- 第一项\n\n  - 子项\n  - 另一子项\n- 第二项\n\n  1. 步骤一\n  2. 步骤二"
    )


def test_ordered_lists_keep_start_and_indent_continuations():
    html = '<ol start="10"><li><p>步骤</p><p>说明</p><ul><li>子项</li></ul></li><li>完成</li></ol>'
    assert html_to_markdown(html, BASE_URL) == "10. 步骤\n\n    说明\n\n    - 子项\n11. 完成"


@pytest.mark.parametrize("language_on", ["pre", "code"])
def test_pre_preserves_whitespace_and_language(language_on):
    attrs = ' class="highlight language-python"'
    html = f"<pre{attrs if language_on == 'pre' else ''}><code{attrs if language_on == 'code' else ''}>"
    code = '\n  if a &lt; b:\n\tprint("ok")  \n\n\n  done\n'
    html += code + "</code></pre><p>结尾</p>"
    expected = '\n  if a < b:\n\tprint("ok")  \n\n\n  done\n'
    assert html_to_markdown(html, BASE_URL) == f"```python\n{expected}```\n\n结尾"


def test_code_fence_does_not_end_at_backticks_in_code():
    html = "<pre>```md\n示例\n```\n</pre><p>结尾</p>"
    assert html_to_markdown(html, BASE_URL) == "````\n```md\n示例\n```\n````\n\n结尾"


def test_inline_code_backticks_and_whitespace():
    html = "<p>运行 <code> python  -m\n mimir </code>，示例 <code>`name`</code>。</p>"
    assert html_to_markdown(html, BASE_URL) == "运行 `python -m mimir`，示例 `` `name` ``。"


@pytest.mark.parametrize("href,expected", [
    ("../api?lang=zh#fetch", "https://docs.example.com/api?lang=zh#fetch"),
    ("/intro", "https://docs.example.com/intro"),
    ("#install", "https://docs.example.com/guide/index.html#install"),
    ("//example.org/docs", "https://example.org/docs"),
    ("https://example.org/docs", "https://example.org/docs"),
    ("manual (v1).html", r"https://docs.example.com/guide/manual%20\(v1\).html"),
])
def test_links_are_absolute(href, expected):
    assert html_to_markdown(f'<a href="{href}">链接</a>', BASE_URL) == f"[链接]({expected})"


@pytest.mark.parametrize("href", ["javascript:alert(1)", " JaVaScRiPt:alert(1)"])
def test_javascript_links_keep_only_text(href):
    assert html_to_markdown(f'<a href="{href}">链接</a>', BASE_URL) == "链接"


def test_named_anchors_and_images():
    html = '<p><a id="name">正文</a><img src="image.png" alt="图片 &amp; 说明"><img src="empty.png"></p>'
    assert html_to_markdown(html, BASE_URL) == "正文图片 & 说明"


def test_table_uses_first_row_and_escapes_cell_content():
    html = """<table><thead><tr><td>名称</td><td>说明</td></tr></thead>
    <tbody><tr><td>A | B</td><td>第一行<br>第二行</td></tr>
    <tr><td colspan="2">合并内容</td></tr></tbody></table>"""
    assert html_to_markdown(html, BASE_URL) == (
        "| 名称 | 说明 |\n| --- | --- |\n| A \\| B | 第一行<br>第二行 |\n| 合并内容 |  |"
    )


def test_table_caption_and_empty_table():
    html = "<table><caption>参数</caption><tr><th>名称</th></tr><tr><td>url</td></tr></table><table></table>"
    assert html_to_markdown(html, BASE_URL) == "参数\n\n| 名称 |\n| --- |\n| url |"


def test_title_appears_on_first_line():
    html = "<html><head><title> 页面  &amp;\n 文档 </title></head><body><h1>正文</h1></body></html>"
    assert html_to_markdown(html, BASE_URL) == "页面 & 文档\n\n# 正文"


@pytest.mark.parametrize("html,expected", [
    ("", ""),
    ("   ", ""),
    ("普通  文本 &amp;\n内容", "普通 文本 & 内容"),
    ("<title>标题</title>", "标题"),
    ("<p>正文 <b>加粗", "正文 加粗"),
    ("<h2>标题</h2></div><p>尾部", "## 标题\n\n尾部"),
    ("<ul><li>第一项<li>第二项</ul>", "- 第一项\n- 第二项"),
    ("<table><tr><th>列一<th>列二<tr><td>值一<td>值二</table>",
     "| 列一 | 列二 |\n| --- | --- |\n| 值一 | 值二 |"),
    ('<p>开头<pre><code class="language-python">  a = 1\n\n', "开头\n\n```python\n  a = 1\n\n```"),
    ('<a href="http://[broken">链接</a>', "链接"),
    ("<style>不完整样式", ""),
    ("<div><p>正文</div>结尾</p>", "正文\n\n结尾"),
])
def test_incomplete_and_misnested_html_keeps_available_text(html, expected):
    assert html_to_markdown(html, BASE_URL) == expected


@pytest.mark.parametrize("name,base_url", [
    ("github_readme", "https://github.com/example/mimir/blob/main/README.md"),
    ("docs_page", "https://docs.example.com/guide/start/"),
])
def test_page_fragments_match_expected_markdown(name, base_url):
    html = (FIXTURES / f"{name}.html").read_text(encoding="utf-8")
    expected = (FIXTURES / f"{name}.md").read_text(encoding="utf-8").rstrip("\n")
    assert html_to_markdown(html, base_url) == expected
