"""单元测试：mimir/snapshots.py 原始字节备份、冲突检测、范围还原、路径安全与过期淘汰。"""
from __future__ import annotations

import os
from pathlib import Path

import pytest

from mimir.snapshots import (
    SnapshotConflictError,
    SnapshotError,
    SnapshotFileRecord,
    SnapshotStore,
    sha256_bytes,
)


@pytest.fixture
def snap_store(tmp_path: Path) -> SnapshotStore:
    return SnapshotStore(tmp_path / "snapshots", enabled=True, max_turns_per_session=5, max_file_bytes=1024)


def test_raw_bytes_lossless_restore_gbk_bom_crlf(snap_store: SnapshotStore, workspace: Path):
    """GBK、UTF-8-SIG（BOM）与 CRLF 必须 100% 原始字节无损还原。"""
    gbk_file = workspace / "gbk.txt"
    gbk_bytes = "中文内容第一行\r\n第二行测试\r\n".encode("gbk")
    gbk_file.write_bytes(gbk_bytes)

    bom_file = workspace / "bom.txt"
    bom_bytes = b"\xef\xbb\xbfhello\r\nworld\r\n"
    bom_file.write_bytes(bom_bytes)

    rec = snap_store.new_recorder("sess1", 1, workspace)
    rec.capture(gbk_file)
    rec.capture(bom_file)

    # 模拟模型把文件改成了 UTF-8 LF
    gbk_file.write_bytes("被改坏了\n".encode())
    bom_file.write_bytes(b"changed\n")
    records = rec.finalize()
    assert len(records) == 2

    plan = snap_store.build_restore_plan("sess1", workspace, [(1, records)])
    assert not plan.conflicts
    assert len(plan.actions) == 2
    res = snap_store.apply_restore_plan(workspace, plan)
    assert sorted(res.restored) == ["bom.txt", "gbk.txt"]
    assert not res.deleted
    assert not res.warnings
    assert gbk_file.read_bytes() == gbk_bytes
    assert bom_file.read_bytes() == bom_bytes


def test_same_turn_multiple_edits_keep_initial_state(snap_store: SnapshotStore, workspace: Path):
    """同一轮内对同一文件多次修改，只保留本轮开始前的最初状态，轮末哈希反映最终内容。"""
    f = workspace / "app.py"
    f.write_bytes(b"v0\n")

    rec = snap_store.new_recorder("sess1", 1, workspace)
    first = rec.capture(f)
    f.write_bytes(b"v1\n")
    second = rec.capture(f)
    f.write_bytes(b"v2\n")
    records = rec.finalize()

    assert first is not None and second is not None
    assert first.sha256 == second.sha256 == sha256_bytes(b"v0\n")
    assert len(records) == 1
    assert records[0].sha256 == sha256_bytes(b"v0\n")
    assert records[0].after_sha256 == sha256_bytes(b"v2\n")

    plan = snap_store.build_restore_plan("sess1", workspace, [(1, records)])
    assert not plan.conflicts
    snap_store.apply_restore_plan(workspace, plan)
    assert f.read_bytes() == b"v0\n"


def test_new_file_restore_deletes_file_and_only_created_empty_dirs(snap_store: SnapshotStore, workspace: Path):
    """新建文件还原时删除文件，仅清理本轮新建且如今变空的目录，不误删已有空目录或非空目录。"""
    existing_empty = workspace / "keep_empty"
    existing_empty.mkdir()
    existing_parent = workspace / "src"
    existing_parent.mkdir()
    (existing_parent / "stay.py").write_text("ok", encoding="utf-8")

    new_nested = workspace / "src" / "gen" / "sub" / "a.py"
    new_in_empty = existing_empty / "tmp.txt"

    rec = snap_store.new_recorder("sess1", 1, workspace)
    rec.capture(new_nested)
    rec.capture(new_in_empty)

    # 仅新建文件不应在快照根目录创建空轮次目录
    assert not snap_store.turn_dir("sess1", 1).exists()

    new_nested.parent.mkdir(parents=True, exist_ok=True)
    new_nested.write_text("created", encoding="utf-8")
    new_in_empty.write_text("tmp", encoding="utf-8")
    records = rec.finalize()

    plan = snap_store.build_restore_plan("sess1", workspace, [(1, records)])
    assert not plan.conflicts
    res = snap_store.apply_restore_plan(workspace, plan)
    assert sorted(res.deleted) == ["keep_empty/tmp.txt", "src/gen/sub/a.py"]
    assert not new_nested.exists()
    assert not (workspace / "src" / "gen").exists()
    assert existing_parent.is_dir() and (existing_parent / "stay.py").is_file()
    assert existing_empty.is_dir()  # 原本就存在的目录绝不删除


def test_multi_turn_range_restore_merges_earliest_orig_and_latest_after(snap_store: SnapshotStore, workspace: Path):
    """跨多轮合并还原：取最早一轮的原状态还原，取最晚一轮的 after_sha256 检测冲突。"""
    a = workspace / "a.txt"
    b = workspace / "b.txt"
    a.write_bytes(b"a0")

    # Turn 1: 修改 a (a0 -> a1)
    r1 = snap_store.new_recorder("sess1", 1, workspace)
    r1.capture(a)
    a.write_bytes(b"a1")
    recs1 = r1.finalize()

    # Turn 2: 再次修改 a (a1 -> a2) 并新建 b (b1)
    r2 = snap_store.new_recorder("sess1", 2, workspace)
    r2.capture(a)
    r2.capture(b)
    a.write_bytes(b"a2")
    b.write_bytes(b"b1")
    recs2 = r2.finalize()

    # Turn 3: 修改 b (b1 -> b2)
    r3 = snap_store.new_recorder("sess1", 3, workspace)
    r3.capture(b)
    b.write_bytes(b"b2")
    recs3 = r3.finalize()

    # 回退到 Turn 1 之前（撤销 Turn 1..3）：a -> a0，b 被删除，无冲突
    plan = snap_store.build_restore_plan("sess1", workspace, [(1, recs1), (2, recs2), (3, recs3)], used_shell=True)
    assert plan.target_turn == 1
    assert plan.affected_turns == [1, 2, 3]
    assert plan.used_shell is True
    assert not plan.conflicts
    res = snap_store.apply_restore_plan(workspace, plan)
    assert res.restored == ["a.txt"]
    assert res.deleted == ["b.txt"]
    assert res.used_shell is True
    assert a.read_bytes() == b"a0"
    assert not b.exists()


def test_conflict_detection_modified_and_deleted(snap_store: SnapshotStore, workspace: Path):
    """快照后文件被外部修改或删除时检出冲突；默认拒绝覆盖，allow_conflicts=True 后强制还原。"""
    f1 = workspace / "f1.txt"
    f2 = workspace / "f2.txt"
    f1.write_bytes(b"orig1")
    f2.write_bytes(b"orig2")

    rec = snap_store.new_recorder("sess1", 1, workspace)
    rec.capture(f1)
    rec.capture(f2)
    f1.write_bytes(b"ai1")
    f2.write_bytes(b"ai2")
    records = rec.finalize()

    # 用户手工修改 f1、删除 f2
    f1.write_bytes(b"user-edit")
    f2.unlink()

    plan = snap_store.build_restore_plan("sess1", workspace, [(1, records)])
    assert len(plan.conflicts) == 2
    reasons = {c.rel_path: c.reason for c in plan.conflicts}
    assert "修改" in reasons["f1.txt"]
    assert "删除" in reasons["f2.txt"]

    with pytest.raises(SnapshotConflictError) as exc:
        snap_store.apply_restore_plan(workspace, plan)
    assert len(exc.value.conflicts) == 2
    assert f1.read_bytes() == b"user-edit"

    res = snap_store.apply_restore_plan(workspace, plan, allow_conflicts=True)
    assert sorted(res.restored) == ["f1.txt", "f2.txt"]
    assert f1.read_bytes() == b"orig1"
    assert f2.read_bytes() == b"orig2"


def test_oversized_file_and_disabled_recorder(snap_store: SnapshotStore, workspace: Path):
    """超出 max_file_bytes 跳过快照并记录警告；enabled=False 时完全跳过。"""
    big = workspace / "big.bin"
    big.write_bytes(b"x" * 2048)

    rec = snap_store.new_recorder("sess1", 1, workspace)
    assert rec.capture(big) is None
    assert not rec.has_files()
    assert len(rec.warnings) == 1 and "过大" in rec.warnings[0]
    assert not snap_store.turn_dir("sess1", 1).exists()

    disabled_store = SnapshotStore(snap_store.root, enabled=False)
    small = workspace / "small.txt"
    small.write_bytes(b"hi")
    rec2 = disabled_store.new_recorder("sess1", 2, workspace)
    assert rec2.capture(small) is None
    assert not rec2.has_files()


def test_security_outside_workspace_and_traversal_blocked(snap_store: SnapshotStore, tmp_path: Path, workspace: Path):
    """工作区外路径、非法 session_id/blob_name 与路径穿越均被拦截。"""
    outside = tmp_path / "outside.txt"
    outside.write_bytes(b"secret")

    rec = snap_store.new_recorder("sess1", 1, workspace)
    assert rec.capture(outside) is None
    assert not rec.has_files()

    with pytest.raises(SnapshotError):
        snap_store.session_dir("../escape")
    with pytest.raises(SnapshotError):
        snap_store.turn_dir("sess1", -1)
    with pytest.raises(SnapshotError):
        snap_store.blob_path("sess1", 1, "../evil.blob")

    # 伪造恶意记录，还原时必须跳过且不写/删工作区外文件
    bad_rec = SnapshotFileRecord(rel_path="../outside.txt", existed=False)
    plan = snap_store.build_restore_plan("sess1", workspace, [(1, [bad_rec])])
    assert len(plan.conflicts) == 1
    res = snap_store.apply_restore_plan(workspace, plan, allow_conflicts=True)
    assert res.skipped == ["../outside.txt"]
    assert outside.read_bytes() == b"secret"


def test_symlink_escape_blocked_on_restore(snap_store: SnapshotStore, tmp_path: Path, workspace: Path):
    """符号链接指向工作区外时，还原必须拒绝覆盖或删除。"""
    outside = tmp_path / "outside_target.txt"
    outside.write_bytes(b"keep-me")
    link = workspace / "link.txt"
    try:
        os.symlink(outside, link)
    except OSError:
        pytest.skip("当前环境无符号链接创建权限")

    # 伪造一个指向 link.txt 的删除计划，确认不会删掉 link 或 outside
    bad_rec = SnapshotFileRecord(rel_path="link.txt", existed=False)
    plan = snap_store.build_restore_plan("sess1", workspace, [(1, [bad_rec])])
    assert plan.conflicts
    res = snap_store.apply_restore_plan(workspace, plan, allow_conflicts=True)
    assert res.skipped == ["link.txt"]
    assert outside.read_bytes() == b"keep-me"


def test_missing_or_corrupted_blob_skips_safely(snap_store: SnapshotStore, workspace: Path):
    """快照 blob 缺失或损坏时跳过该文件并告警，不破坏当前文件。"""
    f1 = workspace / "f1.txt"
    f2 = workspace / "f2.txt"
    f1.write_bytes(b"orig1")
    f2.write_bytes(b"orig2")

    rec = snap_store.new_recorder("sess1", 1, workspace)
    rec.capture(f1)
    rec.capture(f2)
    f1.write_bytes(b"new1")
    f2.write_bytes(b"new2")
    records = rec.finalize()

    # 删除 f1 的 blob，篡改 f2 的 blob
    by_path = {r.rel_path: r for r in records}
    snap_store.blob_path("sess1", 1, by_path["f1.txt"].blob_name).unlink()
    snap_store.blob_path("sess1", 1, by_path["f2.txt"].blob_name).write_bytes(b"corrupted")

    plan = snap_store.build_restore_plan("sess1", workspace, [(1, records)])
    res = snap_store.apply_restore_plan(workspace, plan)
    assert sorted(res.skipped) == ["f1.txt", "f2.txt"]
    assert len(res.warnings) == 2
    assert f1.read_bytes() == b"new1"
    assert f2.read_bytes() == b"new2"


def test_eviction_and_delete_cleanup(snap_store: SnapshotStore, workspace: Path):
    """过期淘汰计算与按轮/按会话删除能清理磁盘目录与空父目录。"""
    assert snap_store.compute_evicted_turns([1, 2, 3, 4, 5]) == []
    assert snap_store.compute_evicted_turns([1, 2, 3, 4, 5, 6, 7]) == [1, 2]

    f = workspace / "x.txt"
    for turn in (1, 2, 3):
        f.write_bytes(f"v{turn}".encode())
        rec = snap_store.new_recorder("sess1", turn, workspace)
        rec.capture(f)
        f.write_bytes(f"after{turn}".encode())
        rec.finalize()
        assert snap_store.turn_dir("sess1", turn).is_dir()

    snap_store.delete_turns("sess1", [1, 2])
    assert not snap_store.turn_dir("sess1", 1).exists()
    assert not snap_store.turn_dir("sess1", 2).exists()
    assert snap_store.turn_dir("sess1", 3).is_dir()

    snap_store.delete_turn("sess1", 3)
    assert not snap_store.session_dir("sess1").exists()

    # delete_session 清理整个会话目录
    f.write_bytes(b"again")
    rec = snap_store.new_recorder("sess2", 1, workspace)
    rec.capture(f)
    assert snap_store.session_dir("sess2").is_dir()
    snap_store.delete_session("sess2")
    assert not snap_store.session_dir("sess2").exists()


def test_recorder_shell_flag_and_empty_plan(snap_store: SnapshotStore, workspace: Path):
    """mark_shell_used 标志、空计划 has_changes 及新建文件已预先被删除时的清理。"""
    rec = snap_store.new_recorder("sess1", 1, workspace)
    assert rec.used_shell is False
    rec.mark_shell_used()
    assert rec.used_shell is True

    empty_plan = snap_store.build_restore_plan("sess1", workspace, [], used_shell=True)
    assert empty_plan.has_changes is False
    assert empty_plan.used_shell is True

    # 新建文件在还原前已不存在（被外部删掉），依然安全清理其新建的空父目录
    ghost = workspace / "auto_dir" / "nested" / "ghost.txt"
    rec2 = snap_store.new_recorder("sess1", 2, workspace)
    rec2.capture(ghost)
    ghost.parent.mkdir(parents=True, exist_ok=True)
    ghost.write_bytes(b"temp")
    recs = rec2.finalize()
    ghost.unlink()

    plan = snap_store.build_restore_plan("sess1", workspace, [(2, recs)])
    assert plan.has_changes is True
    assert len(plan.conflicts) == 1
    res = snap_store.apply_restore_plan(workspace, plan, allow_conflicts=True)
    assert res.deleted == ["auto_dir/nested/ghost.txt"]
    assert not (workspace / "auto_dir").exists()


def test_nonempty_parent_dir_not_removed_and_symlink_branch_mocked(
    snap_store: SnapshotStore, workspace: Path, monkeypatch: pytest.MonkeyPatch,
):
    """新建目录里有其他文件时不删父目录；并通过 mock 覆盖符号链接安全拦截分支。"""
    gen_dir = workspace / "gen"
    new_file = gen_dir / "a.txt"
    rec = snap_store.new_recorder("sess1", 1, workspace)
    rec.capture(new_file)
    gen_dir.mkdir()
    new_file.write_bytes(b"a")
    recs = rec.finalize()
    (gen_dir / "other.txt").write_bytes(b"stay")

    plan = snap_store.build_restore_plan("sess1", workspace, [(1, recs)])
    res = snap_store.apply_restore_plan(workspace, plan)
    assert res.deleted == ["gen/a.txt"]
    assert gen_dir.is_dir() and (gen_dir / "other.txt").is_file()

    # mock is_symlink=True 覆盖无 Windows symlink 权限环境下的拦截分支
    target_f = workspace / "sym.txt"
    target_f.write_bytes(b"v1")
    orig_is_symlink = Path.is_symlink
    monkeypatch.setattr(Path, "is_symlink", lambda self: self.name == "sym.txt" or orig_is_symlink(self))
    bad_rec = SnapshotFileRecord(rel_path="sym.txt", existed=False)
    sym_plan = snap_store.build_restore_plan("sess1", workspace, [(1, [bad_rec])])
    assert sym_plan.conflicts and "符号链接" in sym_plan.conflicts[0].reason
    sym_res = snap_store.apply_restore_plan(workspace, sym_plan, allow_conflicts=True)
    assert sym_res.skipped == ["sym.txt"]


def test_io_errors_during_capture_and_restore_produce_warnings(
    snap_store: SnapshotStore, workspace: Path, monkeypatch: pytest.MonkeyPatch,
):
    """捕获与还原遇到 OSError/PermissionError 时优雅降级并记警告，不崩溃。"""
    f = workspace / "err.txt"
    f.write_bytes(b"orig")

    # 1. capture 读取失败
    orig_read_bytes = Path.read_bytes

    def fail_read(self: Path) -> bytes:
        if self.name == "err.txt":
            raise OSError("disk read fail")
        return orig_read_bytes(self)

    monkeypatch.setattr(Path, "read_bytes", fail_read)
    rec = snap_store.new_recorder("sess1", 1, workspace)
    assert rec.capture(f) is None
    assert rec.warnings and "无法读取原文件内容" in rec.warnings[0]
    monkeypatch.setattr(Path, "read_bytes", orig_read_bytes)

    # 2. 正常捕获后，还原写入遇到 PermissionError
    rec2 = snap_store.new_recorder("sess1", 2, workspace)
    rec2.capture(f)
    f.write_bytes(b"new")
    recs2 = rec2.finalize()
    plan = snap_store.build_restore_plan("sess1", workspace, [(2, recs2)])

    def fail_replace(_src, _dst):
        raise PermissionError("file locked")

    monkeypatch.setattr("mimir.snapshots.os.replace", fail_replace)
    res = snap_store.apply_restore_plan(workspace, plan)
    assert res.skipped == ["err.txt"]
    assert res.warnings and "无法还原" in res.warnings[0]


def test_session_store_turn_checkpoints_and_cascade_delete(tmp_path: Path):
    """SessionStore 快照索引表 CRUD、淘汰清理、范围删除与 delete() 级联清理，且不污染 agent_sessions。"""
    from mimir.memory import SessionStore

    store = SessionStore(tmp_path / "sessions.db")
    try:
        sid = "sess_a"
        store.touch(sid, "第一轮对话", "m1")
        assert store.next_turn_index(sid) == 1

        # Turn 1：无文件改动
        cp1 = store.save_turn_checkpoint(
            sid, 1, user_preview="你好", before_checkpoint_id="", after_checkpoint_id="ckpt-1",
        )
        assert cp1.turn_index == 1 and cp1.file_count == 0
        assert store.latest_file_turn(sid) is None

        # Turn 2：改了两个文件且用了 shell
        f1 = SnapshotFileRecord("a.py", True, "0001_aa.blob", "sha_a0", 10, "sha_a1")
        f2 = SnapshotFileRecord("sub/b.py", False, "", "", 0, "sha_b1", created_dir="sub")
        cp2 = store.save_turn_checkpoint(
            sid, 2, user_preview="修改代码", before_checkpoint_id="ckpt-1", after_checkpoint_id="ckpt-2",
            files=[f1, f2], used_shell=True,
        )
        assert cp2.file_count == 2 and cp2.used_shell is True
        assert store.next_turn_index(sid) == 3
        assert store.latest_file_turn(sid) == cp2

        # Turn 3：再改 a.py
        f3 = SnapshotFileRecord("a.py", True, "0001_bb.blob", "sha_a1", 12, "sha_a2")
        store.save_turn_checkpoint(
            sid, 3, user_preview="继续修改", before_checkpoint_id="ckpt-2", after_checkpoint_id="ckpt-3",
            files=[f3],
        )
        assert store.list_file_turn_indices(sid) == [2, 3]
        assert len(store.list_turn_checkpoints(sid)) == 3
        assert store.get_turn_checkpoint(sid, 2) == cp2
        assert store.get_turn_checkpoint(sid, 99) is None

        grouped = store.list_snapshot_files(sid, from_turn=2, to_turn=3)
        assert [t for t, _ in grouped] == [2, 3]
        assert [r.rel_path for r in grouped[0][1]] == ["a.py", "sub/b.py"]
        assert grouped[0][1][1].created_dir == "sub"

        # 淘汰 Turn 2 的文件快照，不删除对话检查点行
        store.clear_snapshot_files_for_turns(sid, [2])
        assert store.get_turn_checkpoint(sid, 2).file_count == 0
        assert store.list_file_turn_indices(sid) == [3]

        # delete_turns_from 删除 Turn 3
        removed = store.delete_turns_from(sid, 3)
        assert removed == [3]
        assert [c.turn_index for c in store.list_turn_checkpoints(sid)] == [1, 2]

        # agent_sessions 表依然只含主会话
        assert [s.thread_id for s in store.list()] == [sid]

        # delete() 级联清空 turn_checkpoints 和 snapshot_files
        store.save_turn_checkpoint(
            sid, 3, user_preview="再写", before_checkpoint_id="ckpt-2", after_checkpoint_id="ckpt-3b",
            files=[f3],
        )
        store.delete(sid)
        assert store.list_turn_checkpoints(sid) == []
        assert store.list_snapshot_files(sid) == []
        assert store.list() == []
    finally:
        store.close()


def test_filesystem_tools_capture_snapshots_before_write(snap_store: SnapshotStore, workspace: Path):
    """write_file / edit_file / multi_edit 写前自动留档，失败调用不误留，还原字节无损。"""
    from mimir.config import ToolsConfig
    from mimir.tools.context import ToolContext
    from mimir.tools.filesystem import build_filesystem_tools

    gbk_file = workspace / "note.txt"
    gbk_orig = "原始第一行\r\n第二行\r\n".encode("gbk")
    gbk_file.write_bytes(gbk_orig)

    ctx = ToolContext()
    tools = {t.name: t for t in build_filesystem_tools(ToolsConfig(workspace=workspace), ctx)}

    rec = snap_store.new_recorder("sess_fs", 1, workspace)
    ctx.snapshot_recorder = rec

    # 未读先改必须失败且不留快照
    err = tools["edit_file"].invoke({"path": "note.txt", "old_text": "原始", "new_text": "新"})
    assert "请先用 read_file" in str(err)
    assert not rec.has_files()

    # 先读再 edit_file + multi_edit + 新建文件
    tools["read_file"].invoke({"path": "note.txt"})
    tools["edit_file"].invoke({"path": "note.txt", "old_text": "原始第一行", "new_text": "改后第一行"})
    tools["multi_edit"].invoke({
        "path": "note.txt",
        "edits": [{"old_text": "第二行", "new_text": "改后第二行"}],
    })
    tools["write_file"].invoke({"path": "created/new.py", "content": "print(1)\n"})

    # 校验失败的 multi_edit 不应影响已捕获的原始态
    bad = tools["multi_edit"].invoke({
        "path": "note.txt",
        "edits": [{"old_text": "不存在", "new_text": "x"}],
    })
    assert "失败" in str(bad)

    records = rec.finalize()
    assert sorted(r.rel_path for r in records) == ["created/new.py", "note.txt"]

    # 还原后 note.txt 字节级回到 GBK CRLF 原文，created/new.py 与空目录被删除
    plan = snap_store.build_restore_plan("sess_fs", workspace, [(1, records)])
    assert not plan.conflicts
    res = snap_store.apply_restore_plan(workspace, plan)
    assert res.restored == ["note.txt"]
    assert res.deleted == ["created/new.py"]
    assert gbk_file.read_bytes() == gbk_orig
    assert not (workspace / "created").exists()


def test_shell_tool_marks_used_shell_only_when_executed(snap_store: SnapshotStore, workspace: Path):
    """run_shell 放行执行时标记 used_shell=True；被 blocked_patterns 拦截时不标记。"""
    from mimir.config import ToolsConfig
    from mimir.tools.context import ToolContext
    from mimir.tools.shell import build_shell_tools

    ctx = ToolContext()
    cfg = ToolsConfig(workspace=workspace, blocked_patterns=["rm -rf /"])
    tools = {t.name: t for t in build_shell_tools(cfg, ctx)}

    rec = snap_store.new_recorder("sess_sh", 1, workspace)
    ctx.snapshot_recorder = rec

    res_blocked = tools["run_shell"].invoke({"command": "rm -rf /"})
    assert "拒绝执行" in str(res_blocked)
    assert rec.used_shell is False

    tools["run_shell"].invoke({"command": "echo hi"})
    assert rec.used_shell is True


