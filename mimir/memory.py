"""会话持久化：共享连接与锁，分别保存主会话元信息、子智能体运行记录和图状态。"""
from __future__ import annotations

import sqlite3
import threading
import uuid
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from langgraph.checkpoint.sqlite import SqliteSaver


@dataclass
class SessionInfo:
    thread_id: str
    title: str
    model: str
    created_at: str
    updated_at: str


@dataclass
class SubagentRun:
    parent_thread_id: str
    agent_id: str
    agent_name: str
    description: str
    model: str
    status: str
    steps: int
    input_tokens: int
    output_tokens: int
    elapsed_ms: int
    created_at: str
    updated_at: str


class SessionStore:
    def __init__(self, db_path: Path):
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self.lock = threading.RLock()
        self.checkpointer = SqliteSaver(self.conn)
        # delete() 持锁调用 checkpointer；它的游标也取同一把锁，因此必须可重入。
        self.checkpointer.lock = self.lock
        with self.lock:
            self.checkpointer.setup()
            self.conn.execute(
                """CREATE TABLE IF NOT EXISTS agent_sessions (
                       thread_id  TEXT PRIMARY KEY,
                       title      TEXT,
                       model      TEXT,
                       created_at TEXT,
                       updated_at TEXT
                   )"""
            )
            self.conn.execute(
                """CREATE TABLE IF NOT EXISTS subagent_runs (
                       parent_thread_id TEXT NOT NULL,
                       agent_id         TEXT NOT NULL,
                       agent_name       TEXT NOT NULL,
                       description      TEXT NOT NULL,
                       model            TEXT NOT NULL,
                       status           TEXT NOT NULL,
                       steps            INTEGER NOT NULL,
                       input_tokens     INTEGER NOT NULL,
                       output_tokens    INTEGER NOT NULL,
                       elapsed_ms       INTEGER NOT NULL,
                       created_at       TEXT NOT NULL,
                       updated_at       TEXT NOT NULL,
                       PRIMARY KEY (parent_thread_id, agent_id)
                   )"""
            )
            self.conn.commit()

    @staticmethod
    def new_session_id() -> str:
        return uuid.uuid4().hex[:12]

    def touch(self, thread_id: str, title: str, model: str) -> None:
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self.lock:
            self.conn.execute(
                """INSERT INTO agent_sessions (thread_id, title, model, created_at, updated_at)
                   VALUES (?, ?, ?, ?, ?)
                   ON CONFLICT(thread_id) DO UPDATE SET model = excluded.model, updated_at = excluded.updated_at""",
                (thread_id, title, model, now, now),
            )
            self.conn.commit()

    def list(self, limit: int = 20) -> list[SessionInfo]:
        with self.lock:
            rows = self.conn.execute(
                "SELECT thread_id, title, model, created_at, updated_at FROM agent_sessions "
                "ORDER BY updated_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [SessionInfo(*r) for r in rows]

    def find(self, key: str) -> list[SessionInfo]:
        """按 ID 或 ID 前缀查找。"""
        with self.lock:
            rows = self.conn.execute(
                "SELECT thread_id, title, model, created_at, updated_at FROM agent_sessions "
                "WHERE thread_id LIKE ? ORDER BY updated_at DESC",
                (key.strip() + "%",),
            ).fetchall()
        return [SessionInfo(*r) for r in rows]

    def save_subagent_run(
        self,
        parent_thread_id: str,
        agent_id: str,
        *,
        agent_name: str,
        description: str,
        model: str,
        status: str = "running",
        steps: int = 0,
        input_tokens: int = 0,
        output_tokens: int = 0,
        elapsed_ms: int = 0,
    ) -> None:
        """保存子智能体运行记录；续聊更新时保留首次创建时间，不写入主会话列表。"""
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self.lock:
            self.conn.execute(
                """INSERT INTO subagent_runs (
                       parent_thread_id, agent_id, agent_name, description, model, status,
                       steps, input_tokens, output_tokens, elapsed_ms, created_at, updated_at
                   ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(parent_thread_id, agent_id) DO UPDATE SET
                       agent_name = excluded.agent_name, description = excluded.description,
                       model = excluded.model, status = excluded.status, steps = excluded.steps,
                       input_tokens = excluded.input_tokens, output_tokens = excluded.output_tokens,
                       elapsed_ms = excluded.elapsed_ms, updated_at = excluded.updated_at""",
                (parent_thread_id, agent_id, agent_name, description, model, status,
                 steps, input_tokens, output_tokens, elapsed_ms, now, now),
            )
            self.conn.commit()

    def get_subagent_run(self, parent_thread_id: str, agent_id: str) -> SubagentRun | None:
        with self.lock:
            row = self.conn.execute(
                "SELECT * FROM subagent_runs WHERE parent_thread_id = ? AND agent_id = ?",
                (parent_thread_id, agent_id),
            ).fetchone()
        return SubagentRun(*row) if row else None

    def list_subagent_runs(self, parent_thread_id: str) -> list[SubagentRun]:
        with self.lock:
            rows = self.conn.execute(
                "SELECT * FROM subagent_runs WHERE parent_thread_id = ? ORDER BY created_at, agent_id",
                (parent_thread_id,),
            ).fetchall()
        return [SubagentRun(*row) for row in rows]

    def delete(self, thread_id: str) -> None:
        with self.lock:
            for run in self.list_subagent_runs(thread_id):
                self.checkpointer.delete_thread(f"sub:{thread_id}:{run.agent_id}")
            self.checkpointer.delete_thread(thread_id)
            self.conn.execute("DELETE FROM subagent_runs WHERE parent_thread_id = ?", (thread_id,))
            self.conn.execute("DELETE FROM agent_sessions WHERE thread_id = ?", (thread_id,))
            self.conn.commit()

    def close(self) -> None:
        try:
            with self.lock:
                self.conn.close()
        except sqlite3.Error:
            pass
