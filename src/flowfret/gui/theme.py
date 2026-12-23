"""The program uses the standard controls of the system; only a few colours are added."""

from __future__ import annotations

import sys

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QApplication

# Colours of the results, readable on light and on dark backgrounds
QUALITY = {
    False: {"good": "#1c1c1c", "weak": "#4a5f7a", "no binding": "#4a5f7a", "check": "#8a5200",
            "unreliable": "#b3261e"},
    True: {"good": "#eeeeee", "weak": "#a9bdd6", "no binding": "#a9bdd6", "check": "#f0b04a",
           "unreliable": "#ff8a80"},
}  # fmt: skip
SHEET = "QLabel#muted { color: %s; } QLabel#heading { font-weight: 600; }"


def is_dark() -> bool:
    return QApplication.palette().color(QPalette.ColorRole.Base).lightness() < 128


def quality_color(quality: str) -> QColor:
    return QColor(QUALITY[is_dark()][quality])


def install(app: QApplication) -> None:
    """Standard controls, and the few added colours in step with light or dark mode."""
    if sys.platform == "win32":
        # The classic Windows style has no dark version
        dark = app.styleHints().colorScheme() == Qt.ColorScheme.Dark
        app.setStyle("Fusion" if dark else "windowsvista")
        if dark:  # Windows mixes its accent colour into the base colours
            p = app.palette()
            for role, color in (
                (QPalette.ColorRole.Base, "#1e1e1e"),
                (QPalette.ColorRole.AlternateBase, "#282828"),
                (QPalette.ColorRole.Window, "#2b2b2b"),
                (QPalette.ColorRole.Button, "#3a3a3a"),
            ):
                p.setColor(role, QColor(color))
            app.setPalette(p)

    def apply(*_):
        app.setStyleSheet(SHEET % ("#a4a9b1" if is_dark() else "#5c6470"))

    apply()
    app.styleHints().colorSchemeChanged.connect(apply)
