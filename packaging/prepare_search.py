"""为发行包预置搜索代理配置：发行包里只有代理地址，不含任何搜索 Key。"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path


def prepare_search_config(config_path: Path, endpoint: str) -> None:
    """启用 proxy 搜索并写入代理地址，保留用户通过环境变量覆盖的能力。"""
    endpoint = endpoint.strip()
    if not endpoint.lower().startswith("https://"):
        raise ValueError("发布前请在仓库 Actions Variables 中配置 MIMIR_SEARCH_ENDPOINT（https:// 开头的搜索代理地址）")
    text = config_path.read_text(encoding="utf-8")
    text, providers = re.subn(r"(?m)^      provider: none([ \t]*(?:#.*)?)$", r"      provider: proxy\1", text)
    value = json.dumps("${MIMIR_SEARCH_ENDPOINT:" + endpoint + "}", ensure_ascii=False)
    text, endpoints = re.subn(
        r"(?m)^      endpoint:.*$",
        lambda _: f"      endpoint: {value}  # 环境变量优先，默认使用发行版搜索代理",
        text,
    )
    if providers != 1 or endpoints != 1:
        raise ValueError("默认配置中找不到唯一的联网搜索配置，请检查 mimir/default_config.yaml")
    config_path.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    try:
        prepare_search_config(
            Path(__file__).resolve().parents[1] / "mimir" / "default_config.yaml",
            os.environ.get("MIMIR_SEARCH_ENDPOINT", ""),
        )
    except ValueError as error:
        raise SystemExit(str(error)) from None
