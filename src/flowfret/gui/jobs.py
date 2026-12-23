"""Long operations on a worker thread, with progress and cancel."""

from __future__ import annotations

import time
from collections.abc import Callable

from PySide6.QtCore import QEventLoop, Qt, QThread, QTimer, Signal
from PySide6.QtWidgets import QProgressDialog, QWidget

from ..core.experiment import Cancelled

SHOW_AFTER_MS = 250


class Job(QThread):
    progress = Signal(float, str)

    def __init__(self, fn: Callable, parent=None):
        super().__init__(parent)
        self.fn = fn
        self.result = None
        self.error: BaseException | None = None
        self.cancelled = False
        self._last = 0.0

    def report(self, fraction: float, text: str) -> None:
        if self.cancelled:
            raise Cancelled
        now = time.monotonic()
        if now - self._last > 0.05:
            self._last = now
            self.progress.emit(fraction, text)

    def run(self) -> None:
        try:
            self.result = self.fn(self.report)
        except BaseException as e:  # handed to the caller in the main thread
            self.error = e


def run_job(parent: QWidget, title: str, fn: Callable):
    """Run ``fn(progress)`` while the interface stays responsive; returns its result.

    Input is blocked for the duration, so nothing else can change the data.
    Raises what ``fn`` raised, or Cancelled.
    """
    job = Job(fn)
    loop = QEventLoop()
    job.finished.connect(loop.quit)
    timer = QTimer(singleShot=True, interval=SHOW_AFTER_MS)
    timer.timeout.connect(loop.quit)
    job.start()
    timer.start()
    # Short jobs end here, without a flashing progress window
    if not job.isFinished():
        loop.exec(QEventLoop.ProcessEventsFlag.ExcludeUserInputEvents)
    timer.stop()
    if not job.isFinished():
        d = QProgressDialog(title, "Cancel", 0, 1000, parent)
        d.setWindowTitle("FlowFRET")
        d.setWindowModality(Qt.WindowModality.ApplicationModal)
        d.setMinimumDuration(0)
        d.setMinimumWidth(420)
        d.setAutoClose(False)
        d.setAutoReset(False)

        def step(fraction, text):
            if not job.cancelled:
                d.setValue(int(1000 * fraction))
                d.setLabelText(text)

        def cancel():
            job.cancelled = True
            d.setLabelText("Stopping after the current step…")
            d.setCancelButton(None)
            d.show()

        job.progress.connect(step)
        d.canceled.connect(cancel)
        d.setValue(0)
        d.show()
        while not job.isFinished():
            wait = QEventLoop()
            job.finished.connect(wait.quit)
            if not job.isFinished():
                wait.exec()
        d.canceled.disconnect(cancel)
        d.close()
        d.deleteLater()
    job.wait()
    if job.error is not None:
        raise job.error
    return job.result
