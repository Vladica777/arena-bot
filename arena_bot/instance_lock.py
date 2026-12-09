"""Single-instance guard: only one bot process may drive the game at a time.

live finding: two bot GUIs (v16.1 and v16.2) ran on the same Chrome game for 2 h 15 min and fought over the
keys. A bot now takes an exclusive ``fcntl.flock`` (Windows: an ``msvcrt.locking`` byte-range lock) on one lock
file when Start is pressed and releases it on Stop / exit. The kernel drops a flock when its process dies, so a
crashed bot never leaves a stale lock. The lock file holds the owner's PID (informational only).
"""
from __future__ import annotations

import errno
import os
from pathlib import Path

try:
    import fcntl
except ImportError:              # Windows: msvcrt byte-range lock below
    fcntl = None
try:
    import msvcrt
except ImportError:              # POSIX
    msvcrt = None

from .platform.paths import log_dir

LOCK_ENV = 'ARENA_BOT_LOCK'
# Windows: the lock is one byte at this offset, so the PID text at offset 0 stays readable by a refused process.
# Windows drops the byte-range lock when the owning process exits, like flock.
_WIN_LOCK_OFFSET = 4096


def default_path() -> Path:
    env = os.environ.get(LOCK_ENV)
    if env:
        return Path(env)
    return log_dir() / 'bot.lock'


class InstanceLock:
    """Exclusive, non-blocking, process-wide bot lock (``acquire`` / ``release``; idempotent)."""

    def __init__(self, path=None):
        self.path = Path(path) if path is not None else default_path()
        self._fd = None
        self.holder = None           # PID text of the other holder after a refused acquire

    @property
    def held(self) -> bool:
        return self._fd is not None

    def acquire(self) -> bool:
        """True when this process now holds the lock (or already held it); False when another process holds it."""
        if self._fd is not None:
            return True
        if fcntl is None:
            return self._acquire_windows() if msvcrt is not None else True
        self.holder = None
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(str(self.path), os.O_RDWR | os.O_CREAT, 0o644)
        except OSError:
            return True              # cannot even create the file: never block Start on a broken log dir
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            try:
                self.holder = os.pread(fd, 32, 0).decode('ascii', 'replace').strip() or None
            except OSError:
                self.holder = None
            os.close(fd)
            if exc.errno in (errno.EWOULDBLOCK, errno.EAGAIN, errno.EACCES):
                return False
            return True              # unexpected flock error: do not block Start
        try:
            os.ftruncate(fd, 0)
            os.pwrite(fd, str(os.getpid()).encode('ascii'), 0)
        except OSError:
            pass
        self._fd = fd
        return True

    def _acquire_windows(self) -> bool:
        self.holder = None
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(str(self.path), os.O_RDWR | os.O_CREAT, 0o644)
        except OSError:
            return True              # cannot even create the file: never block Start on a broken log dir
        try:
            os.lseek(fd, _WIN_LOCK_OFFSET, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        except OSError:
            try:
                os.lseek(fd, 0, os.SEEK_SET)
                self.holder = os.read(fd, 32).decode('ascii', 'replace').strip() or None
            except OSError:
                self.holder = None
            os.close(fd)
            return False
        try:
            os.lseek(fd, 0, os.SEEK_SET)
            os.write(fd, str(os.getpid()).encode('ascii').ljust(32))
        except OSError:
            pass
        self._fd = fd
        return True

    def _release_windows(self, fd: int) -> None:
        try:
            os.lseek(fd, _WIN_LOCK_OFFSET, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        except OSError:
            pass
        try:
            os.close(fd)
        except OSError:
            pass

    def release(self) -> None:
        fd, self._fd = self._fd, None
        if fd is None:
            return
        if fcntl is None:
            self._release_windows(fd)
            return
        try:
            os.ftruncate(fd, 0)
        except OSError:
            pass
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        except OSError:
            pass
        try:
            os.close(fd)
        except OSError:
            pass

    def refusal(self) -> str:
        who = f' (PID {self.holder})' if self.holder else ''
        return f'Another bot is already running{who}: stop or close it first'
