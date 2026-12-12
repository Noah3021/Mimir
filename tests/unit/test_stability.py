"""阶段 1（稳定性与错误恢复）的单元测试：配置校验、循环签名、决策规范化与渲染。"""
from __future__ import annotations

import io
from pathlib import Path

import pytest
import yaml
from rich.console import Console

from mimir.cli import AgentCLI
from mimir.config import ConfigError, load_settings
from mimir.graph import normalize_loop_decision, tool_call_signature


def _write_cfg(tmp_path: Path, extra_agent: dict) -> Path:
    tmp_path.mkdir(parents=True, exist_ok=True)
    cfg = tmp_path / "config.yaml"
    data = {
        "models": {"m1": {"model": "fake", "api_key": "k"}},
        "agent": {"default_model": "m1", **extra_agent},
    }
    cfg.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    return cfg


def test_loop_detect_threshold_config_valid(tmp_path):
    default_s = load_settings(_write_cfg(tmp_path, {}))
    assert default_s.agent.loop_detect_threshold == 3

    zero_s = load_settings(_write_cfg(tmp_path, {"loop_detect_threshold": 0}))
    assert zero_s.agent.loop_detect_threshold == 0

    max_s = load_settings(_write_cfg(tmp_path, {"loop_detect_threshold": 20}))
    assert max_s.agent.loop_detect_threshold == 20


@pytest.mark.parametrize("bad", [-1, 21, True, False, 1.5, "abc"])
def test_loop_detect_threshold_config_invalid(tmp_path, bad):
    with pytest.raises(ConfigError, match="loop_detect_threshold"):
        load_settings(_write_cfg(tmp_path, {"loop_detect_threshold": bad}))


def test_tool_call_signature_canonical():
    assert tool_call_signature("edit_file", {"b": 2, "a": 1}) == tool_call_signature("edit_file", {"a": 1, "b": 2})
    assert tool_call_signature("read_file", None) == "read_file:{}"
    assert tool_call_signature("edit_file", {"a": 1}) != tool_call_signature("edit_file", {"a": 2})


@pytest.mark.parametrize("decision, expected", [
    ({"action": "stop"}, ("stop", "")),
    ({"action": "continue"}, ("continue", "")),
    ({"action": "guide", "feedback": "换 grep"}, ("guide", "换 grep")),
    ({"feedback": "用另一个文件"}, ("guide", "用另一个文件")),
    ({"action": "unknown"}, ("stop", "")),
    (True, ("continue", "")),
    (False, ("stop", "")),
    ("continue", ("continue", "")),
    ("停止", ("stop", "")),
    ("先检查目录", ("guide", "先检查目录")),
    (None, ("stop", "")),
])
def test_normalize_loop_decision(decision, expected):
    assert normalize_loop_decision(decision) == expected


def test_loop_detect_result_text():
    assert "已中断" in AgentCLI.loop_detect_result_text(None, interrupted=True).plain
    assert "继续再试一次" in AgentCLI.loop_detect_result_text({"action": "continue"}).plain
    assert "换思路" in AgentCLI.loop_detect_result_text({"action": "guide", "feedback": "换思路"}).plain
    assert "已停止" in AgentCLI.loop_detect_result_text({"action": "stop"}).plain


def test_loop_detect_panel_renders(mimir_home, workspace):
    from mimir.agent import AgentRuntime
    from tests.fakes import ScriptedChatModel

    cfg = _write_cfg(mimir_home, {})
    settings = load_settings(cfg, workspace=workspace)
    model = ScriptedChatModel(script=[])
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr("mimir.agent.create_llm", lambda *a, **kw: model)
        rt = AgentRuntime(settings)
    try:
        buf = io.StringIO()
        console = Console(file=buf, force_terminal=False, width=100)
        cli = AgentCLI(rt, console)
        console.print(cli.loop_detect_panel({
            "tool": "read_file",
            "args": {"path": "missing.txt"},
            "count": 3,
            "last_error": "错误：找不到文件 missing.txt",
        }))
        out = buf.getvalue()
        assert "read_file" in out
        assert "连续 3 次" in out
        assert "missing.txt" in out
    finally:
        rt.close()
