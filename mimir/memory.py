"""会话持久化：共享连接与锁，分别保存主会话元信息、子智能体运行记录和图状态。"""
from __future__ import annotations

import sqlite3
import threading
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from langgraph.checkpoint.sqlite import SqliteSaver

from .snapshots import SnapshotFileRecord, TurnCheckpoint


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
        self.checkpointer.lock = self.lock  # type: ignore[assignment]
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
            self.conn.execute(
                """CREATE TABLE IF NOT EXISTS turn_checkpoints (
                       session_id           TEXT NOT NULL,
                       turn_index           INTEGER NOT NULL,
                       user_preview         TEXT NOT NULL,
                       before_checkpoint_id TEXT NOT NULL,
                       after_checkpoint_id  TEXT NOT NULL,
                       file_count           INTEGER NOT NULL DEFAULT 0,
                       used_shell           INTEGER NOT NULL DEFAULT 0,
                       created_at           TEXT NOT NULL,
                       PRIMARY KEY (session_id, turn_index)
                   )"""
            )
            self.conn.execute(
                """CREATE TABLE IF NOT EXISTS snapshot_files (
                       session_id   TEXT NOT NULL,
                       turn_index   INTEGER NOT NULL,
                       rel_path     TEXT NOT NULL,
                       existed      INTEGER NOT NULL,
                       blob_name    TEXT NOT NULL DEFAULT '',
                       sha256       TEXT NOT NULL DEFAULT '',
                       size_bytes   INTEGER NOT NULL DEFAULT 0,
                       after_sha256 TEXT NOT NULL DEFAULT '',
                       created_dir  TEXT NOT NULL DEFAULT '',
                       PRIMARY KEY (session_id, turn_index, rel_path)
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

    # ---------- 轮次检查点与文件快照索引 ----------
    def next_turn_index(self, session_id: str) -> int:
        with self.lock:
            row = self.conn.execute(
                "SELECT COALESCE(MAX(turn_index), 0) + 1 FROM turn_checkpoints WHERE session_id = ?",
                (session_id,),
            ).fetchone()
        return int(row[0]) if row else 1

    def save_turn_checkpoint(
        self,
        session_id: str,
        turn_index: int,
        *,
        user_preview: str,
        before_checkpoint_id: str,
        after_checkpoint_id: str,
        files: Sequence[SnapshotFileRecord] = (),
        used_shell: bool = False,
        created_at: str | None = None,
    ) -> TurnCheckpoint:
        now = created_at or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        file_list = list(files)
        with self.lock:
            self.conn.execute(
                """INSERT INTO turn_checkpoints (
                       session_id, turn_index, user_preview, before_checkpoint_id,
                       after_checkpoint_id, file_count, used_shell, created_at
                   ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(session_id, turn_index) DO UPDATE SET
                       user_preview = excluded.user_preview,
                       before_checkpoint_id = excluded.before_checkpoint_id,
                       after_checkpoint_id = excluded.after_checkpoint_id,
                       file_count = excluded.file_count,
                       used_shell = excluded.used_shell,
                       created_at = excluded.created_at""",
                (
                    session_id, turn_index, user_preview, before_checkpoint_id,
                    after_checkpoint_id, len(file_list), int(bool(used_shell)), now,
                ),
            )
            self.conn.execute(
                "DELETE FROM snapshot_files WHERE session_id = ? AND turn_index = ?",
                (session_id, turn_index),
            )
            if file_list:
                self.conn.executemany(
                    """INSERT INTO snapshot_files (
                           session_id, turn_index, rel_path, existed, blob_name,
                           sha256, size_bytes, after_sha256, created_dir
                       ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    [
                        (
                            session_id, turn_index, f.rel_path, int(bool(f.existed)),
                            f.blob_name, f.sha256, int(f.size_bytes), f.after_sha256, f.created_dir,
                        )
                        for f in file_list
                    ],
                )
            self.conn.commit()
        return TurnCheckpoint(
            session_id=session_id,
            turn_index=turn_index,
            user_preview=user_preview,
            before_checkpoint_id=before_checkpoint_id,
            after_checkpoint_id=after_checkpoint_id,
            file_count=len(file_list),
            used_shell=bool(used_shell),
            created_at=now,
        )

    @staticmethod
    def _row_to_checkpoint(row: tuple) -> TurnCheckpoint:
        return TurnCheckpoint(
            session_id=row[0],
            turn_index=int(row[1]),
            user_preview=row[2],
            before_checkpoint_id=row[3],
            after_checkpoint_id=row[4],
            file_count=int(row[5]),
            used_shell=bool(row[6]),
            created_at=row[7],
        )

    def list_turn_checkpoints(self, session_id: str) -> list[TurnCheckpoint]:
        with self.lock:
            rows = self.conn.execute(
                """SELECT session_id, turn_index, user_preview, before_checkpoint_id,
                          after_checkpoint_id, file_count, used_shell, created_at
                   FROM turn_checkpoints
                   WHERE session_id = ?
                   ORDER BY turn_index ASC""",
                (session_id,),
            ).fetchall()
        return [self._row_to_checkpoint(r) for r in rows]

    def get_turn_checkpoint(self, session_id: str, turn_index: int) -> TurnCheckpoint | None:
        with self.lock:
            row = self.conn.execute(
                """SELECT session_id, turn_index, user_preview, before_checkpoint_id,
                          after_checkpoint_id, file_count, used_shell, created_at
                   FROM turn_checkpoints
                   WHERE session_id = ? AND turn_index = ?""",
                (session_id, turn_index),
            ).fetchone()
        return self._row_to_checkpoint(row) if row else None

    def latest_file_turn(self, session_id: str) -> TurnCheckpoint | None:
        with self.lock:
            row = self.conn.execute(
                """SELECT session_id, turn_index, user_preview, before_checkpoint_id,
                          after_checkpoint_id, file_count, used_shell, created_at
                   FROM turn_checkpoints
                   WHERE session_id = ? AND file_count > 0
                   ORDER BY turn_index DESC LIMIT 1""",
                (session_id,),
            ).fetchone()
        return self._row_to_checkpoint(row) if row else None

    def list_file_turn_indices(self, session_id: str) -> list[int]:
        with self.lock:
            rows = self.conn.execute(
                "SELECT turn_index FROM turn_checkpoints "
                "WHERE session_id = ? AND file_count > 0 ORDER BY turn_index ASC",
                (session_id,),
            ).fetchall()
        return [int(r[0]) for r in rows]

    def list_snapshot_files(
        self,
        session_id: str,
        *,
        from_turn: int | None = None,
        to_turn: int | None = None,
    ) -> list[tuple[int, list[SnapshotFileRecord]]]:
        clauses = ["session_id = ?"]
        params: list[object] = [session_id]
        if from_turn is not None:
            clauses.append("turn_index >= ?")
            params.append(from_turn)
        if to_turn is not None:
            clauses.append("turn_index <= ?")
            params.append(to_turn)
        sql = (
            "SELECT turn_index, rel_path, existed, blob_name, sha256, size_bytes, after_sha256, created_dir "
            f"FROM snapshot_files WHERE {' AND '.join(clauses)} ORDER BY turn_index ASC, rel_path ASC"
        )
        with self.lock:
            rows = self.conn.execute(sql, params).fetchall()
        grouped: dict[int, list[SnapshotFileRecord]] = {}
        for row in rows:
            t_idx = int(row[0])
            grouped.setdefault(t_idx, []).append(
                SnapshotFileRecord(
                    rel_path=row[1],
                    existed=bool(row[2]),
                    blob_name=row[3],
                    sha256=row[4],
                    size_bytes=int(row[5]),
                    after_sha256=row[6],
                    created_dir=row[7],
                )
            )
        return [(t_idx, grouped[t_idx]) for t_idx in sorted(grouped)]

    def clear_snapshot_files_for_turns(self, session_id: str, turn_indices: Sequence[int]) -> None:
        """淘汰或清空指定轮次的文件快照记录，保留 turn_checkpoints 对话索引。"""
        indices = list(turn_indices)
        if not indices:
            return
        placeholders = ",".join("?" for _ in indices)
        with self.lock:
            self.conn.execute(
                f"DELETE FROM snapshot_files WHERE session_id = ? AND turn_index IN ({placeholders})",
                [session_id, *indices],
            )
            self.conn.execute(
                f"UPDATE turn_checkpoints SET file_count = 0 WHERE session_id = ? AND turn_index IN ({placeholders})",
                [session_id, *indices],
            )
            self.conn.commit()

    def delete_turns_from(self, session_id: str, from_turn: int) -> list[int]:
        """删除 turn_index >= from_turn 的所有轮次检查点与文件快照记录，返回被删轮次序号列表。"""
        with self.lock:
            rows = self.conn.execute(
                "SELECT turn_index FROM turn_checkpoints "
                "WHERE session_id = ? AND turn_index >= ? ORDER BY turn_index ASC",
                (session_id, from_turn),
            ).fetchall()
            removed = [int(r[0]) for r in rows]
            self.conn.execute(
                "DELETE FROM snapshot_files WHERE session_id = ? AND turn_index >= ?",
                (session_id, from_turn),
            )
            self.conn.execute(
                "DELETE FROM turn_checkpoints WHERE session_id = ? AND turn_index >= ?",
                (session_id, from_turn),
            )
            self.conn.commit()
        return removed

    def delete(self, thread_id: str) -> None:
        with self.lock:
            for run in self.list_subagent_runs(thread_id):
                self.checkpointer.delete_thread(f"sub:{thread_id}:{run.agent_id}")
            self.checkpointer.delete_thread(thread_id)
            self.conn.execute("DELETE FROM snapshot_files WHERE session_id = ?", (thread_id,))
            self.conn.execute("DELETE FROM turn_checkpoints WHERE session_id = ?", (thread_id,))
            self.conn.execute("DELETE FROM subagent_runs WHERE parent_thread_id = ?", (thread_id,))
            self.conn.execute("DELETE FROM agent_sessions WHERE thread_id = ?", (thread_id,))
            self.conn.commit()

    def list(self, limit: int = 20) -> list[SessionInfo]:
        with self.lock:
            rows = self.conn.execute(
                "SELECT thread_id, title, model, created_at, updated_at FROM agent_sessions "
                "ORDER BY updated_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [SessionInfo(*r) for r in rows]

    def close(self) -> None:
        try:
            with self.lock:
                self.conn.close()
        except sqlite3.Error:
            pass
