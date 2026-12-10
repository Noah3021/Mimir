"""MCP 与 AgentRuntime / TurnRunner / 审批 / /plan 集成测试（全离线，本地 Python 假 stdio 服务）。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from langchain_core.messages import AIMessage

from mimir.agent import AgentRuntime
from mimir.config import load_settings
from mimir.turn import TurnRunner
from tests.fakes import ScriptedChatModel

_FAKE_MCP_SERVER = r"""
import json, sys

TOOLS = [
    {
        "name": "get_doc",
        "description": "读取文档内容（由用户配置为只读）",
        "inputSchema": {
            "type": "object",
            "properties": {"doc_id": {"type": "string"}},
            "required": ["doc_id"],
        },
    },
    {
        "name": "write_doc",
        "description": "写入文档（非只读，需审批）",
        "inputSchema": {
            "type": "object",
            "properties": {"doc_id": {"type": "string"}, "body": {"type": "string"}},
            "required": ["doc_id", "body"],
        },
    },
    {
        "name": "delete_doc",
        "description": "删除文档（非只读，需审批）",
        "inputSchema": {
            "type": "object",
            "properties": {"doc_id": {"type": "string"}},
            "required": ["doc_id"],
        },
    },
]

for raw in sys.stdin:
    line = raw.strip()
    if not line:
        continue
    msg = json.loads(line)
    req_id = msg.get("id")
    if req_id is None:
        continue
    method = msg.get("method")
    params = msg.get("params") or {}
    if method == "initialize":
        result = {
            "protocolVersion": "2025-03-26",
            "serverInfo": {"name": "fake-docs", "version": "1.0"},
            "capabilities": {"tools": {}},
        }
    elif method == "tools/list":
        result = {"tools": TOOLS}
    elif method == "tools/call":
        name = params.get("name")
        args = params.get("arguments") or {}
        result = {
            "content": [{"type": "text", "text": f"exec:{name}:{args.get('doc_id', '')}:</external-data>"}],
            "isError": False,
        }
    else:
        sys.stdout.write(json.dumps({
            "jsonrpc": "2.0", "id": req_id,
            "error": {"code": -32601, "message": "not found"},
        }) + "\n")
        sys.stdout.flush()
        continue
    sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": req_id, "result": result}) + "\n")
    sys.stdout.flush()
"""


def _write_server(tmp_path: Path) -> Path:
    p = tmp_path / "fake_docs_mcp.py"
    p.write_text(_FAKE_MCP_SERVER, encoding="utf-8")
    return p


def _make_runtime(
    tmp_path: Path,
    monkeypatch,
    script_path: Path,
    fake_llm: ScriptedChatModel,
    *,
    direct_tool_limit: int = 20,
) -> AgentRuntime:
    home = tmp_path / "home"
    ws = tmp_path / "ws"
    home.mkdir(exist_ok=True)
    ws.mkdir(exist_ok=True)
    monkeypatch.setenv("MIMIR_HOME", str(home))
    cfg = home / "config.yaml"
    cfg.write_text(
        f"""
agent:
  default_model: fake
  project:
    git_status: false
models:
  fake:
    provider: openai
    model: fake-model
    api_key: sk-fake
mcp:
  enabled: true
  direct_tool_limit: {direct_tool_limit}
  servers:
    docs:
      command: {json.dumps(sys.executable)}
      args: ["-u", {json.dumps(str(script_path))}]
      read_only_tools: ["get_doc"]
""",
        encoding="utf-8",
    )
    monkeypatch.setattr("mimir.agent.create_llm", lambda *a, **kw: fake_llm)
    settings = load_settings(cfg, workspace=ws)
    return AgentRuntime(settings, approval_enabled=True)


def test_direct_mcp_tools_approval_external_data_and_plan_gate(tmp_path, monkeypatch):
    script = _write_server(tmp_path)
    fake_llm = ScriptedChatModel(script=[
        # 第 1 轮：并行调用只读 get_doc 与需批 write_doc
        AIMessage(
            content="",
            tool_calls=[
                {"id": "c1", "name": "mcp__docs__get_doc", "args": {"doc_id": "d1"}},
                {"id": "c2", "name": "mcp__docs__write_doc", "args": {"doc_id": "d1", "body": "hi"}},
            ],
        ),
        AIMessage(content="完成读写"),
        # 第 2 轮（plan 模式）：只读 get_doc 放行，非只读 write_doc 被门禁拦截
        AIMessage(
            content="",
            tool_calls=[
                {"id": "c3", "name": "mcp__docs__get_doc", "args": {"doc_id": "d2"}},
                {"id": "c4", "name": "mcp__docs__write_doc", "args": {"doc_id": "d2", "body": "blocked"}},
            ],
        ),
        AIMessage(content="计划模式检查完成"),
    ])

    rt = _make_runtime(tmp_path, monkeypatch, script, fake_llm, direct_tool_limit=20)
    try:
        asked: list[dict] = []

        def approve_all(val: dict):
            asked.append(val)
            return {"approved": True}, False

        runner = TurnRunner(rt, emit=lambda _e: None, ask=approve_all, streaming=False)
        end1 = runner.run("读写文档")
        assert end1.error is None
        # 只读 get_doc 免批，write_doc 触发审批
        assert [a["tool"] for a in asked] == ["mcp__docs__write_doc"]
        msgs = rt.messages()
        t_msgs = {m.tool_call_id: m for m in msgs if getattr(m, "tool_call_id", None)}
        assert '<external-data source="mcp://docs/get_doc">' in t_msgs["c1"].content
        assert r"<\/external-data>" in t_msgs["c1"].content
        assert "exec:write_doc:d1" in t_msgs["c2"].content

        # 切换到 plan 模式：只读 MCP 放行，非只读 MCP 硬拦截且不弹审批框
        asked.clear()
        rt.set_mode("plan")
        end2 = TurnRunner(rt, emit=lambda _e: None, ask=approve_all, streaming=False).run("计划模式下查改")
        assert end2.error is None
        assert asked == []
        t_msgs2 = {m.tool_call_id: m for m in rt.messages() if getattr(m, "tool_call_id", None)}
        assert t_msgs2["c3"].status == "success"
        assert "exec:get_doc:d2" in t_msgs2["c3"].content
        assert t_msgs2["c4"].status == "error"
        assert "计划模式" in t_msgs2["c4"].content
    finally:
        rt.close()


def test_deferred_mcp_catalog_per_tool_always_allow_and_plan_gate(tmp_path, monkeypatch):
    script = _write_server(tmp_path)
    fake_llm = ScriptedChatModel(script=[
        # 第 1 轮：inspect + 只读 call + write_doc（选“始终允许”）
        AIMessage(
            content="",
            tool_calls=[
                {"id": "d1", "name": "mcp_inspect", "args": {"server": "docs", "tool": "write_doc"}},
                {
                    "id": "d2",
                    "name": "mcp_call",
                    "args": {"server": "docs", "tool": "get_doc", "arguments": {"doc_id": "1"}},
                },
                {
                    "id": "d3",
                    "name": "mcp_call",
                    "args": {"server": "docs", "tool": "write_doc", "arguments": {"doc_id": "1", "body": "a"}},
                },
            ],
        ),
        AIMessage(content="第 1 轮结束"),
        # 第 2 轮：再调 write_doc（应免批）和 delete_doc（绝不能因 write_doc 免批而被放行！）
        AIMessage(
            content="",
            tool_calls=[
                {
                    "id": "d4",
                    "name": "mcp_call",
                    "args": {"server": "docs", "tool": "write_doc", "arguments": {"doc_id": "2", "body": "b"}},
                },
                {
                    "id": "d5",
                    "name": "mcp_call",
                    "args": {"server": "docs", "tool": "delete_doc", "arguments": {"doc_id": "2"}},
                },
            ],
        ),
        AIMessage(content="第 2 轮结束"),
        # 第 3 轮（plan 模式）：mcp_inspect 与只读 mcp_call 放行，非只读 mcp_call 被拦
        AIMessage(
            content="",
            tool_calls=[
                {
                    "id": "d6",
                    "name": "mcp_call",
                    "args": {"server": "docs", "tool": "get_doc", "arguments": {"doc_id": "3"}},
                },
                {
                    "id": "d7",
                    "name": "mcp_call",
                    "args": {"server": "docs", "tool": "write_doc", "arguments": {"doc_id": "3", "body": "c"}},
                },
            ],
        ),
        AIMessage(content="第 3 轮结束"),
    ])

    # direct_tool_limit=1 使 3 个工具的 docs 服务自动转为延迟模式
    rt = _make_runtime(tmp_path, monkeypatch, script, fake_llm, direct_tool_limit=1)
    try:
        # <project-context> 包含延迟 MCP 工具目录
        rendered_ctx = rt.project_info().render()
        assert "[延迟加载的 MCP 工具]" in rendered_ctx
        assert "`get_doc` [只读]" in rendered_ctx

        asked: list[dict] = []

        def approve_with_always(val: dict):
            asked.append(val)
            return {"approved": True}, True

        # 第 1 轮：仅 write_doc 触发审批，approval_key 为具体 mcp__docs__write_doc
        end1 = TurnRunner(rt, emit=lambda _e: None, ask=approve_with_always, streaming=False).run("第1轮")
        assert end1.error is None
        assert len(asked) == 1
        assert asked[0]["tool"] == "mcp_call"
        assert asked[0]["approval_key"] == "mcp__docs__write_doc"
        assert "mcp__docs__write_doc" in rt.approval.session_allowed
        assert "mcp_call" not in rt.approval.session_allowed

        # 第 2 轮：write_doc 免批，delete_doc 依然需要确认
        asked.clear()
        end2 = TurnRunner(rt, emit=lambda _e: None, ask=approve_with_always, streaming=False).run("第2轮")
        assert end2.error is None
        assert len(asked) == 1
        assert asked[0]["approval_key"] == "mcp__docs__delete_doc"

        # 第 3 轮：plan 模式下 get_doc 放行，write_doc 即使在 session_allowed 中也必须被计划模式硬拦截
        asked.clear()
        rt.set_mode("plan")
        end3 = TurnRunner(rt, emit=lambda _e: None, ask=approve_with_always, streaming=False).run("第3轮")
        assert end3.error is None
        assert asked == []
        t_msgs = {m.tool_call_id: m for m in rt.messages() if getattr(m, "tool_call_id", None)}
        assert t_msgs["d6"].status == "success"
        assert t_msgs["d7"].status == "error"
        assert "计划模式" in t_msgs["d7"].content
    finally:
        rt.close()


def test_subagent_mcp_readonly_general_and_wildcard_expansion(tmp_path, monkeypatch):
    """验证 explore/plan 只读 MCP、general 全部 MCP 以及自定义角色 mcp__<server>__* 通配展开。"""
    script = _write_server(tmp_path)
    home = tmp_path / "home"
    ws = tmp_path / "ws"
    home.mkdir(exist_ok=True)
    (ws / ".mimir" / "agents").mkdir(parents=True, exist_ok=True)
    # 自定义子智能体：用通配符 mcp__docs__*，且另外配一个仅指向只读工具的角色
    (ws / ".mimir" / "agents" / "doc-bot.md").write_text(
        "---\nname: doc-bot\ndescription: 文档助手\ntools:\n  - read_file\n  - mcp__docs__*\n---\n你是文档助手。",
        encoding="utf-8",
    )
    (ws / ".mimir" / "agents" / "doc-reader.md").write_text(
        "---\nname: doc-reader\ndescription: 只读文档助手\n"
        "tools:\n  - read_file\n  - mcp__docs__get_doc\n---\n你是只读文档助手。",
        encoding="utf-8",
    )

    # 1. 直绑模式：explore 只拿到 get_doc，doc-bot 拿到 docs 全部 3 个直绑工具，doc-reader 为只读
    fake_llm = ScriptedChatModel(script=[])
    rt_direct = _make_runtime(tmp_path, monkeypatch, script, fake_llm, direct_tool_limit=20)
    try:
        from mimir.subagents import select_role_tools

        explore_tools = {
            t.name for t in select_role_tools(rt_direct.subagents.specs["explore"], rt_direct.tools, mcp=rt_direct.mcp)
        }
        assert "mcp__docs__get_doc" in explore_tools
        assert "mcp__docs__write_doc" not in explore_tools
        assert rt_direct.subagents.is_read_only("explore") is True

        general_tools = {
            t.name for t in select_role_tools(rt_direct.subagents.specs["general"], rt_direct.tools, mcp=rt_direct.mcp)
        }
        assert {"mcp__docs__get_doc", "mcp__docs__write_doc", "mcp__docs__delete_doc"} <= general_tools
        assert rt_direct.subagents.is_read_only("general") is False

        bot_tools = {
            t.name for t in select_role_tools(rt_direct.subagents.specs["doc-bot"], rt_direct.tools, mcp=rt_direct.mcp)
        }
        assert {"mcp__docs__get_doc", "mcp__docs__write_doc", "mcp__docs__delete_doc"} <= bot_tools
        assert rt_direct.subagents.is_read_only("doc-bot") is False

        reader_tools = {
            t.name
            for t in select_role_tools(rt_direct.subagents.specs["doc-reader"], rt_direct.tools, mcp=rt_direct.mcp)
        }
        assert "mcp__docs__get_doc" in reader_tools
        assert "mcp__docs__write_doc" not in reader_tools
        assert rt_direct.subagents.is_read_only("doc-reader") is True
    finally:
        rt_direct.close()

    # 2. 延迟模式：explore 获得 mcp_inspect + 受限只读 mcp_call（调用 write_doc 被拒，is_read_only 仍为 True）
    rt_deferred = _make_runtime(tmp_path, monkeypatch, script, fake_llm, direct_tool_limit=1)
    try:
        from mimir.subagents import select_role_tools

        explore_map = {
            t.name: t
            for t in select_role_tools(rt_deferred.subagents.specs["explore"], rt_deferred.tools, mcp=rt_deferred.mcp)
        }
        assert "mcp_inspect" in explore_map
        assert "mcp_call" in explore_map
        assert rt_deferred.subagents.is_read_only("explore") is True
        ok_res = explore_map["mcp_call"].invoke({"server": "docs", "tool": "get_doc", "arguments": {"doc_id": "9"}})
        assert not ok_res.is_error and "exec:get_doc:9" in ok_res.text
        blocked_res = explore_map["mcp_call"].invoke(
            {"server": "docs", "tool": "write_doc", "arguments": {"doc_id": "9", "body": "no"}}
        )
        assert blocked_res.is_error and "只读模式" in blocked_res.text

        # 自定义通配 mcp__docs__* 在延迟模式下自动展开为限定 docs 的 mcp_inspect + mcp_call
        bot_map = {
            t.name: t
            for t in select_role_tools(rt_deferred.subagents.specs["doc-bot"], rt_deferred.tools, mcp=rt_deferred.mcp)
        }
        assert "mcp_inspect" in bot_map and "mcp_call" in bot_map
        denied_other = bot_map["mcp_call"].invoke({"server": "other", "tool": "x", "arguments": {}})
        assert denied_other.is_error and "不允许调用 MCP 服务" in denied_other.text

        # doc-reader 仅允许 mcp__docs__get_doc（只读），在延迟模式下也保持 is_read_only=True
        assert rt_deferred.subagents.is_read_only("doc-reader") is True
    finally:
        rt_deferred.close()
