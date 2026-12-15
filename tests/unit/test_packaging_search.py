"""发行包搜索配置：代理地址默认启用、用户覆盖、不含任何 Key 与发布前校验。"""
from __future__ import annotations

import runpy
from pathlib import Path

import pytest
import yaml

from mimir.config import load_settings
from mimir.tools import build_tools

ROOT = Path(__file__).resolve().parents[2]
prepare_search_config = runpy.run_path(str(ROOT / "packaging" / "prepare_search.py"))["prepare_search_config"]
ENDPOINT = "https://search.example.com/search"


@pytest.fixture
def release_config(tmp_path):
    path = tmp_path / "default_config.yaml"
    path.write_bytes((ROOT / "mimir" / "default_config.yaml").read_bytes())
    return path


def test_release_preparation_changes_only_search_provider_and_endpoint(release_config):
    expected = yaml.safe_load(release_config.read_text(encoding="utf-8"))
    expected["tools"]["web"]["search"]["provider"] = "proxy"
    expected["tools"]["web"]["search"]["endpoint"] = "${MIMIR_SEARCH_ENDPOINT:" + ENDPOINT + "}"
    prepare_search_config(release_config, ENDPOINT)
    assert yaml.safe_load(release_config.read_text(encoding="utf-8")) == expected
    assert "tvly" not in release_config.read_text(encoding="utf-8")


@pytest.mark.parametrize("own_endpoint,provider,expected,registered", [
    (None, None, ENDPOINT, True),
    ("https://own.example.com/search", None, "https://own.example.com/search", True),
    (None, "none", ENDPOINT, False),
])
def test_release_search_works_without_user_search_config(
    release_config, tmp_path, workspace, monkeypatch, own_endpoint, provider, expected, registered,
):
    prepare_search_config(release_config, ENDPOINT)
    monkeypatch.setattr("mimir.config.DEFAULT_CONFIG_PATH", release_config)
    monkeypatch.delenv("MIMIR_SEARCH_ENDPOINT", raising=False)
    monkeypatch.delenv("MIMIR_SEARCH_API_KEY", raising=False)
    if own_endpoint:
        monkeypatch.setenv("MIMIR_SEARCH_ENDPOINT", own_endpoint)
    user = {"models": {"test": {"provider": "openai", "model": "test", "api_key": "test-key"}}}
    if provider:
        user["tools"] = {"web": {"search": {"provider": provider}}}
    user_path = tmp_path / "config.yaml"
    user_path.write_text(yaml.safe_dump(user), encoding="utf-8")
    cfg = load_settings(user_path, workspace=workspace).tools
    assert cfg.web_search_endpoint == expected
    assert cfg.web_search_api_key == ""
    assert ("web_search" in {tool.name for tool in build_tools(cfg)}) is registered


@pytest.mark.parametrize("endpoint", ["", " \n ", "http://insecure.example.com/search"])
def test_missing_release_endpoint_fails_before_changing_config(release_config, endpoint):
    original = release_config.read_bytes()
    with pytest.raises(ValueError, match="MIMIR_SEARCH_ENDPOINT"):
        prepare_search_config(release_config, endpoint)
    assert release_config.read_bytes() == original


def test_missing_search_config_fails_before_writing(release_config):
    release_config.write_text("tools:\n  web:\n    enabled: true\n", encoding="utf-8")
    original = release_config.read_bytes()
    with pytest.raises(ValueError, match="联网搜索配置"):
        prepare_search_config(release_config, ENDPOINT)
    assert release_config.read_bytes() == original
