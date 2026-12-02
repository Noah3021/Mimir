"""ripgrep 查找顺序：exe 自带 > PATH > 内置实现（需求文档第 4.6、4.9 节）。"""
from __future__ import annotations

import sys

import pytest

from mimir.tools import build_tools
from mimir.tools import search
from mimir.tools.context import ToolContext
from mimir.tools.search import bundled_bin_dir, bundled_ripgrep, find_ripgrep, locate_ripgrep


@pytest.fixture
def no_path_rg(monkeypatch):
    """PATH 里找不到 rg。"""
    monkeypatch.setattr(search.shutil, "which", lambda name: None)


@pytest.fixture
def path_rg(monkeypatch, tmp_path):
    """PATH 里有一个 rg。"""
    fake = tmp_path / "path-bin" / "rg"
    fake.parent.mkdir()
    fake.write_text("")
    monkeypatch.setattr(search.shutil, "which", lambda name: str(fake) if name == "rg" else None)
    return fake


@pytest.fixture
def meipass(monkeypatch, tmp_path):
    """模拟 PyInstaller 单文件 exe：sys._MEIPASS 下有 mimir/bin/rg.exe。"""
    base = tmp_path / "meipass"
    exe = base / "mimir" / "bin" / "rg.exe"
    exe.parent.mkdir(parents=True)
    exe.write_text("")
    monkeypatch.setattr(sys, "_MEIPASS", str(base), raising=False)
    return exe


def test_not_frozen_has_no_bundled(monkeypatch):
    monkeypatch.delattr(sys, "_MEIPASS", raising=False)
    assert bundled_bin_dir() is None
    assert bundled_ripgrep() is None


def test_bundled_missing_file(monkeypatch, tmp_path):
    """打包时漏了 rg.exe：不报错，当作没有自带的。"""
    monkeypatch.setattr(sys, "_MEIPASS", str(tmp_path), raising=False)
    assert bundled_bin_dir() == tmp_path / "mimir" / "bin"
    assert bundled_ripgrep() is None


@pytest.mark.parametrize("setting", ["auto", None, "", "  Auto  "])
def test_bundled_preferred_over_path(meipass, path_rg, setting):
    assert locate_ripgrep(setting) == (meipass, "bundled")


def test_path_when_no_bundled(monkeypatch, path_rg):
    monkeypatch.delattr(sys, "_MEIPASS", raising=False)
    assert locate_ripgrep("auto") == (path_rg, "path")


def test_none_when_nothing(monkeypatch, no_path_rg):
    monkeypatch.delattr(sys, "_MEIPASS", raising=False)
    assert locate_ripgrep("auto") == (None, None)
    assert find_ripgrep("auto") is None


@pytest.mark.parametrize("setting", ["off", "OFF"])
def test_off_ignores_everything(meipass, path_rg, setting):
    assert locate_ripgrep(setting) == (None, None)


def test_custom_path(meipass, tmp_path):
    custom = tmp_path / "my-rg.exe"
    custom.write_text("")
    assert locate_ripgrep(str(custom)) == (custom, "custom")


def test_custom_command_name(monkeypatch, tmp_path):
    """填的不是路径而是 PATH 里的命令名，也能找到。"""
    fake = tmp_path / "rg-14"
    fake.write_text("")
    monkeypatch.setattr(search.shutil, "which", lambda name: str(fake) if name == "rg-14" else None)
    assert locate_ripgrep("rg-14") == (fake, "custom")


def test_custom_missing_warns(no_path_rg, tmp_path, caplog):
    with caplog.at_level("WARNING", logger="mimir.tools.search"):
        assert locate_ripgrep(str(tmp_path / "nope.exe")) == (None, None)
    assert "nope.exe" in caplog.text


def test_build_tools_records_rg_path_once(monkeypatch, tools_config, path_rg):
    """build_tools 时查找一次，结果存进 ToolContext；reset_session 不清空它。"""
    monkeypatch.delattr(sys, "_MEIPASS", raising=False)
    ctx = ToolContext()
    build_tools(tools_config, ctx)
    assert ctx.rg_path == path_rg
    ctx.reset_session()
    assert ctx.rg_path == path_rg


def test_build_tools_respects_off(monkeypatch, tools_config, path_rg):
    tools_config.search_ripgrep = "off"
    ctx = ToolContext()
    build_tools(tools_config, ctx)
    assert ctx.rg_path is None
