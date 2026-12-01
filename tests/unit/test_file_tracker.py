"""FileTracker：未读先改被拒、读后外部修改被拒、内容未变时放行、写后免重读、新建文件豁免、清空。"""
from __future__ import annotations

import time

from mimir.tools.file_tracker import FileTracker


def test_write_without_read_rejected(workspace):
    p = workspace / "a.txt"
    p.write_text("hello", encoding="utf-8")
    t = FileTracker()
    err = t.check_writable(p)
    assert err is not None and "请先用 read_file 读取" in err


def test_record_then_writable(workspace):
    p = workspace / "a.txt"
    p.write_text("hello", encoding="utf-8")
    t = FileTracker()
    t.record(p, p.read_bytes())
    assert t.check_writable(p) is None


def test_external_modification_rejected(workspace):
    p = workspace / "a.txt"
    p.write_text("hello", encoding="utf-8")
    t = FileTracker()
    t.record(p, p.read_bytes())
    time.sleep(0.01)
    p.write_text("changed by someone else", encoding="utf-8")
    err = t.check_writable(p)
    assert err is not None and "在你读取之后被修改过" in err


def test_touch_only_same_content_allowed(workspace):
    """mtime/size 变了，但内容哈希相同（比如只是被 touch 了）：允许通过。"""
    p = workspace / "a.txt"
    p.write_text("hello", encoding="utf-8")
    t = FileTracker()
    t.record(p, p.read_bytes())
    time.sleep(0.01)
    p.write_text("hello", encoding="utf-8")  # 内容相同，但 mtime 变了
    assert t.check_writable(p) is None


def test_write_updates_registration_no_reread_needed(workspace):
    """写入后用新内容更新登记，连续多次编辑不需要每次都重读。"""
    p = workspace / "a.txt"
    p.write_text("v1", encoding="utf-8")
    t = FileTracker()
    t.record(p, p.read_bytes())
    p.write_text("v2", encoding="utf-8")
    t.record(p, p.read_bytes())  # 模拟写入后调用 record 更新登记
    assert t.check_writable(p) is None


def test_clear_requires_reread(workspace):
    p = workspace / "a.txt"
    p.write_text("hello", encoding="utf-8")
    t = FileTracker()
    t.record(p, p.read_bytes())
    assert t.check_writable(p) is None
    t.clear()
    assert t.check_writable(p) is not None


def test_nonexistent_file_errors_gracefully(workspace):
    t = FileTracker()
    p = workspace / "nope.txt"
    err = t.check_writable(p)
    assert err is not None  # 未登记 -> 提示先读取，不抛异常
