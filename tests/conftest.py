"""公共 fixture。所有测试离线运行：不访问网络，不读取真实的 .env。"""
from __future__ import annotations

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from mimir.approval import ApprovalPolicy
from mimir.config import ToolsConfig
from mimir.graph import build_agent_graph

SYSTEM_PROMPT = "你是测试助手。"


@pytest.fixture(autouse=True)
def no_env_files(monkeypatch):
    """不加载任何 .env，避免读到本机的真实密钥。"""
    monkeypatch.setattr("mimir.config.load_env_files", lambda: [])


@pytest.fixture(autouse=True)
def mimir_home(tmp_path, monkeypatch):
    """MIMIR_HOME 指向临时目录，测试不会读写本机的 ~/.mimir。"""
    home = tmp_path / "mimir_home"
    monkeypatch.setenv("MIMIR_HOME", str(home))
    return home


@pytest.fixture
def workspace(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    return ws


@pytest.fixture
def tools_config(workspace):
    return ToolsConfig(workspace=workspace, max_output_chars=8000, shell_timeout=10)


@pytest.fixture
def make_graph():
    """用假模型构造完整的图：make_graph(model, tools=[...], approval=..., **build_agent_graph 的其他参数)。"""

    def factory(model, *, tools=(), approval=None, checkpointer=None, system_prompt=SYSTEM_PROMPT, **kwargs):
        kwargs.setdefault("max_stream_retries", 5)
        return build_agent_graph(
            llm=model,
            tools=list(tools),
            system_prompt=lambda: system_prompt,
            approval=approval or ApprovalPolicy([]),
            checkpointer=checkpointer or InMemorySaver(),
            profile="test",
            **kwargs,
        )

    return factory


def pytest_sessionstart(session):
    """CI 的 Ubuntu 任务设置 MIMIR_TEST_REQUIRE_RG=1：这时 PATH 里必须有 rg。

    rg 专属的测试在找不到 rg 时会跳过；不加这道检查的话，CI 里 rg 没装上也只会让这些测试
    静默跳过，rg 后端实际上没被测到却显示全绿。
    """
    import os
    import shutil

    if os.environ.get("MIMIR_TEST_REQUIRE_RG") == "1" and shutil.which("rg") is None:
        pytest.exit("MIMIR_TEST_REQUIRE_RG=1，但 PATH 里找不到 rg：rg 后端的测试会被全部跳过。"
                    "请先安装 ripgrep（CI 里检查“安装 ripgrep”这一步）", returncode=1)
