"""Program start: application object, error handling, command-line project."""

from __future__ import annotations

import sys
import traceback
from pathlib import Path

from PySide6.QtCore import QEvent, QObject, QTimer
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import QApplication, QMessageBox

from .. import __version__


class OpenFiles(QObject):
    """macOS hands over double-clicked projects as events, not as arguments."""

    def __init__(self, window) -> None:
        super().__init__(window)
        self.window = window

    def eventFilter(self, obj, event) -> bool:
        if event.type() == QEvent.Type.FileOpen and event.file():
            path = Path(event.file())
            QTimer.singleShot(0, lambda: self.window.open_path(path))
            return True
        return False


def start(project: Path | None = None) -> int:
    import pyqtgraph as pg

    from . import theme
    from .main import MainWindow

    app = QApplication.instance() or QApplication(sys.argv[:1])
    app.setApplicationName("FlowFRET")
    app.setApplicationVersion(__version__)
    app.setWindowIcon(QIcon(str(Path(__file__).with_name("icon.png"))))
    theme.install(app)
    pg.setConfigOptions(antialias=False, imageAxisOrder="row-major")
    window = MainWindow()
    app.installEventFilter(OpenFiles(window))

    def on_error(kind, value, tb) -> None:
        text = "".join(traceback.format_exception(kind, value, tb))
        print(text, file=sys.stderr)
        window.say(text)
        QMessageBox.critical(window, "FlowFRET", f"Something went wrong: {value}\n\nDetails are in the log.")

    sys.excepthook = on_error
    if window.first_start:
        window.showMaximized()
    else:
        window.show()
    if project:
        QTimer.singleShot(0, lambda: window.open_path(Path(project)))
    else:
        QTimer.singleShot(0, window.offer_recovery)
    return app.exec()
