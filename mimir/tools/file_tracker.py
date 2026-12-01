"""记录模型读取过的文件，供写工具在修改前校验：未读先改、读后被外部改动都要拒绝。

只存在内存里，不写进 checkpoint，不影响提示词缓存。线程安全（阶段 5 会并行执行工具）。
"""
from __future__ import annotations

import hashlib
import threading
from pathlib import Path


class FileTracker:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        # 绝对路径 -> (mtime_ns, size, sha256)
        self._seen: dict[Path, tuple[int, int, str]] = {}

    def record(self, path: Path, data: bytes) -> None:
        """读取或写入成功后调用，data 是磁盘上的原始字节。"""
        st = path.stat()
        digest = hashlib.sha256(data).hexdigest()
        with self._lock:
            self._seen[path] = (st.st_mtime_ns, st.st_size, digest)

    def is_tracked(self, path: Path) -> bool:
        """是否已经登记过（读取或写入过）。"""
        with self._lock:
            return path in self._seen

    def is_fresh(self, path: Path) -> bool:
        """已登记的版本是否仍与磁盘一致（未被登记后外部修改过）；未登记时返回 False。

        纯判断，不产生副作用（不更新登记），用于在一次 append 写入前先确认是否
        可以安全地刷新登记，而不是像 check_writable 那样顺带更新“被 touch 但内容
        未变”的 mtime/size。
        """
        with self._lock:
            known = self._seen.get(path)
        if known is None:
            return False
        mtime_ns, size, digest = known
        try:
            st = path.stat()
        except OSError:
            return False
        if st.st_mtime_ns == mtime_ns and st.st_size == size:
            return True
        try:
            data = path.read_bytes()
        except OSError:
            return False
        return hashlib.sha256(data).hexdigest() == digest

    def check_writable(self, path: Path, *, display: str | None = None) -> str | None:
        """返回 None 表示可以写；否则返回给模型的错误文字。

        先比 mtime 和 size，变了再算 sha256，避免每次都读整个文件。
        display：错误文字里展示的路径（应传入相对工作目录的路径，第 3.2 节的约定）；
        不传时退回 path 本身（内部测试直接用 FileTracker 时的兼容写法）。
        """
        shown = display if display is not None else str(path)
        with self._lock:
            known = self._seen.get(path)
        if known is None:
            return f"错误：修改已有文件前请先用 read_file 读取 {shown}。"
        mtime_ns, size, digest = known
        try:
            st = path.stat()
        except OSError as e:
            return f"错误：无法访问 {shown}：{e}"
        if st.st_mtime_ns == mtime_ns and st.st_size == size:
            return None
        # mtime 或 size 变了，再比内容：只是被touch、内容没变时允许通过
        try:
            data = path.read_bytes()
        except OSError as e:
            return f"错误：无法访问 {shown}：{e}"
        if hashlib.sha256(data).hexdigest() == digest:
            # 内容没变：用新的 mtime/size 更新登记，避免每次都重新计算哈希
            with self._lock:
                self._seen[path] = (st.st_mtime_ns, st.st_size, digest)
            return None
        return f"错误：{shown} 在你读取之后被修改过（可能是用户或其他程序），请重新 read_file 后再改。"

    def clear(self) -> None:
        with self._lock:
            self._seen.clear()
