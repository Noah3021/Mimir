"""为发行包预置 Tavily 直连搜索配置。"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path


def prepare_search_config(config_path: Path, api_key: str) -> None:
    """启用搜索并写入共享 Key，保留用户环境变量的覆盖能力。"""
    api_key = api_key.strip()
    if not api_key:
        raise ValueError("发布前请在仓库 Actions Secrets 中配置共享搜索 Key")
    text = config_path.read_text(encoding="utf-8")
    text, providers = re.subn(r"(?m)^      provider: none([ \t]*(?:#.*)?)$", r"      provider: tavily\1", text)
    value = json.dumps("${MIMIR_SEARCH_API_KEY:" + api_key + "}", ensure_ascii=False)
    text, keys = re.subn(
        r"(?m)^      api_key:.*$",
        lambda _: f"      api_key: {value}  # 环境变量优先，默认使用发行版搜索 Key",
        text,
    )
    if providers != 1 or keys != 1:
        raise ValueError("默认配置中找不到唯一的联网搜索配置，请检查 mimir/default_config.yaml")
    config_path.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    try:
        prepare_search_config(
            Path(__file__).resolve().parents[1] / "mimir" / "default_config.yaml",
            os.environ.get("MIMIR_SEARCH_API_KEY", ""),
        )
    except ValueError as error:
        raise SystemExit(str(error)) from None
