快速开始 — Mimir 文档

# 快速开始

使用 `html_to_markdown` 转换网页。
查看 [接口说明](https://docs.example.com/guide/api/#fetch)。

## 步骤

1. 读取文档
2. 解析正文

   - 去掉导航
   - 保留代码

```python
from mimir.tools.web import html_to_markdown

text = html_to_markdown("<p>正文</p>", "https://example.com/")
  # 示例缩进
```

| 配置 | 说明 |
| --- | --- |
| `mode` | head \| tail<br>默认 head |
| 只读转换 |  |

转换流程 展示示例
