"""发行包搜索配置：共享 Key 默认启用、用户覆盖与发布前校验。"""
from __future__ import annotations

import runpy
from pathlib import Path

import pytest
import yaml

from mimir.config import load_settings
from mimir.tools import build_tools

ROOT = Path(__file__).resolve().parents[2]
prepare_search_config = runpy.run_path(str(ROOT / "packaging" / "prepare_search.py"))["prepare_search_config"]
SHARED_KEY = "tvly-release-test-key"


@pytest.fixture
def release_config(tmp_path):
    path = tmp_path / "default_config.yaml"
    path.write_bytes((ROOT / "mimir" / "default_config.yaml").read_bytes())
    return path


def test_release_preparation_changes_only_search_provider_and_key(release_config):
    expected = yaml.safe_load(release_config.read_text(encoding="utf-8"))
    expected["tools"]["web"]["search"] = {
        "provider": "tavily", "api_key": "${MIMIR_SEARCH_API_KEY:" + SHARED_KEY + "}",
    }
    prepare_search_config(release_config, SHARED_KEY)
    assert yaml.safe_load(release_config.read_text(encoding="utf-8")) == expected


@pytest.mark.parametrize("own_key,provider,expected_key,registered", [
    (None, None, SHARED_KEY, True),
    ("tvly-user-test-key", None, "tvly-user-test-key", True),
    (None, "none", SHARED_KEY, False),
])
def test_release_search_works_without_user_search_config(
    release_config, tmp_path, workspace, monkeypatch, own_key, provider, expected_key, registered,
):
    prepare_search_config(release_config, SHARED_KEY)
    monkeypatch.setattr("mimir.config.DEFAULT_CONFIG_PATH", release_config)
    monkeypatch.delenv("MIMIR_SEARCH_API_KEY", raising=False)
    if own_key:
        monkeypatch.setenv("MIMIR_SEARCH_API_KEY", own_key)
    user = {"models": {"test": {"provider": "openai", "model": "test", "api_key": "test-key"}}}
    if provider:
        user["tools"] = {"web": {"search": {"provider": provider}}}
    user_path = tmp_path / "config.yaml"
    user_path.write_text(yaml.safe_dump(user), encoding="utf-8")
    cfg = load_settings(user_path, workspace=workspace).tools
    assert cfg.web_search_api_key == expected_key
    assert ("web_search" in {tool.name for tool in build_tools(cfg)}) is registered


@pytest.mark.parametrize("key", ["", " \n "])
def test_missing_release_key_fails_before_changing_config(release_config, key):
    original = release_config.read_bytes()
    with pytest.raises(ValueError, match="共享搜索 Key"):
        prepare_search_config(release_config, key)
    assert release_config.read_bytes() == original


def test_missing_search_config_fails_before_writing(release_config):
    release_config.write_text("tools:\n  web:\n    enabled: true\n", encoding="utf-8")
    original = release_config.read_bytes()
    with pytest.raises(ValueError, match="联网搜索配置"):
        prepare_search_config(release_config, SHARED_KEY)
    assert release_config.read_bytes() == original
