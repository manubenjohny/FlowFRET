"""Copies of unsaved work, offered again after a crash or a power cut."""

from __future__ import annotations

import contextlib
import json
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import QLockFile

from ..core import project
from ..core.settings import config_dir
from ..core.study import Study


def _lock(copy: Path) -> QLockFile:
    lock = QLockFile(str(copy.with_suffix(".lock")))
    lock.setStaleLockTime(0)  # only a lock whose program is gone counts as free
    return lock


class Recovery:
    """One copy per open window. A lock tells copies in use from those left behind."""

    def __init__(self):
        self.copy = config_dir() / "recovery" / f"{uuid.uuid4().hex}.ffproj"
        self.lock: QLockFile | None = None
        self._pool = ThreadPoolExecutor(1)
        self._job: Future | None = None

    @property
    def busy(self) -> bool:
        return self._job is not None and not self._job.done()

    def failure(self) -> Exception | None:
        """What went wrong with the last copy; told once."""
        if self._job is None or self.busy:
            return None
        job, self._job = self._job, None
        return job.exception()

    def wait(self) -> None:
        if self._job is not None:
            self._job.exception()

    def store(self, study: Study, path: Path | None) -> None:
        """Take down the state now and write it in the background, so that the window stays usable."""
        if self.lock is None:
            self.copy.parent.mkdir(parents=True, exist_ok=True)
            self.lock = _lock(self.copy)
            self.lock.tryLock(0)
        d = project.draft(study, self.copy, recovery_of=path)
        note = json.dumps({"path": str(path or ""), "time": f"{datetime.now():%d %b, %H:%M}"})

        def job() -> None:
            project.write(d)
            self.copy.with_suffix(".json").write_text(note, encoding="utf-8")

        self._job = self._pool.submit(job)

    def clear(self) -> None:
        """The work was saved or given up on purpose."""
        self.wait()
        self._job = None
        remove(self.copy)

    def close(self) -> None:
        self.clear()
        self._pool.shutdown()
        if self.lock:
            self.lock.unlock()
            self.lock = None


def remove(copy: Path) -> None:
    for p in (copy, copy.with_suffix(".json")):
        with contextlib.suppress(OSError):
            p.unlink()


def left_behind() -> list[tuple[Path, str, str]]:
    """(copy, project it belongs to, time) of windows that did not close properly."""
    out = []
    for copy in (config_dir() / "recovery").glob("*.ffproj"):
        lock = _lock(copy)
        if not lock.tryLock(0):
            continue  # another window is using it
        lock.unlock()
        try:
            note = json.loads(copy.with_suffix(".json").read_text(encoding="utf-8"))
            out.append((copy.stat().st_mtime, copy, note["path"], note["time"]))
        except (OSError, ValueError, KeyError):
            continue
    return [row[1:] for row in sorted(out, key=lambda r: r[0], reverse=True)]
