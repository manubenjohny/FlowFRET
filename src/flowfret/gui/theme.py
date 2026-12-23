"""Colours, style sheet and icons, for light and dark mode."""

from __future__ import annotations

from PySide6.QtCore import QByteArray, QRectF, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPalette, QPixmap
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import QApplication

LIGHT = {"window": "#f3f4f6", "base": "#ffffff", "ink": "#191919", "muted": "#626a76", "line": "#d9dce2",
         "hover": "#e8eef7", "select": "#d6e6fb", "accent": "#2370cd", "off": "#a3a8b0"}  # fmt: skip
DARK = {"window": "#242528", "base": "#191919", "ink": "#efefef", "muted": "#a4a9b1", "line": "#3d4045",
        "hover": "#30343b", "select": "#1f416b", "accent": "#3b8fea", "off": "#6d7178"}  # fmt: skip

# Line icons on a 24 x 24 grid
ICONS = {
    "run": '<path d="M7 4.5 19 12 7 19.5Z"/>',
    "folder": '<path d="M3 6.5h6l2 2.5h10v10H3Z"/>',
    "open": '<path d="M6 3h8l4 4v14H6ZM14 3v4h4"/><path d="M9 14h6M12 11v6"/>',
    "save": '<path d="M4 4h13l3 3v13H4ZM8 4v5h7V4M7.5 20v-6h9v6"/>',
    "gate": '<path d="M5 8 13 4l6 6-3 9H7Z"/><circle cx="11.5" cy="11.5" r="1"/>'
            '<circle cx="9.5" cy="14.5" r="1"/><circle cx="14" cy="14" r="1"/>',
    "calibrate": '<path d="M4 7h9M17 7h3M4 17h3M11 17h9"/><circle cx="15" cy="7" r="2"/>'
                 '<circle cx="9" cy="17" r="2"/>',
    "fit": '<path d="M4 4v16h16"/><path d="M6 18C8 9 12 8 20 7.5"/>',
    "fitall": '<path d="M4 4v16h16"/><path d="M6 18C7 8 12 6 20 5.5M6 18c3-6 8-7 14-7.5"/>',
    "figure": '<path d="M3.5 5h17v14h-17Z"/><path d="m6 16 4-5 3 3 2-2 3 4"/>',
    "undo": '<path d="M9 5 4 10l5 5"/><path d="M4 10h10a5 5 0 0 1 0 10h-3"/>',
    "redo": '<path d="m15 5 5 5-5 5"/><path d="M20 10H10a5 5 0 0 0 0 10h3"/>',
    "report": '<path d="M6 3h8l4 4v14H6ZM14 3v4h4"/><path d="M9 12h6M9 15h6M9 18h4"/>',
    "settings": '<circle cx="12" cy="12" r="3"/><path d="M12 3v3M12 18v3M3 12h3M18 12h3M5.6 5.6l2.2 2.2'
                'M16.2 16.2l2.2 2.2M18.4 5.6l-2.2 2.2M7.8 16.2l-2.2 2.2"/>',
}  # fmt: skip


def is_dark() -> bool:
    return QApplication.palette().color(QPalette.ColorRole.Base).lightness() < 128


def tokens() -> dict[str, str]:
    return DARK if is_dark() else LIGHT


def quality_color(quality: str) -> QColor:
    dark = is_dark()
    return QColor({"good": "#5cc98a" if dark else "#2e7d4f", "check": "#f0b04a" if dark else "#9a5b00",
                   "unreliable": "#ff8a80" if dark else "#b3261e"}[quality])  # fmt: skip


def icon(name: str) -> QIcon:
    t, out = tokens(), QIcon()
    for mode, color in ((QIcon.Mode.Normal, t["ink"]), (QIcon.Mode.Disabled, t["off"])):
        svg = (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="{color}"'
            f' stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round">{ICONS[name]}</svg>'
        )
        px = QPixmap(72, 72)
        px.fill(Qt.GlobalColor.transparent)
        painter = QPainter(px)
        QSvgRenderer(QByteArray(svg.encode())).render(painter, QRectF(0, 0, 72, 72))
        painter.end()
        out.addPixmap(px, mode)
    return out


def _palette(t: dict[str, str]) -> QPalette:
    r, p = QPalette.ColorRole, QPalette()
    for role, key in (
        (r.Window, "window"), (r.WindowText, "ink"), (r.Base, "base"), (r.AlternateBase, "window"),
        (r.Text, "ink"), (r.Button, "window"), (r.ButtonText, "ink"), (r.ToolTipBase, "base"),
        (r.ToolTipText, "ink"), (r.Highlight, "accent"), (r.Link, "accent"), (r.PlaceholderText, "muted"),
    ):  # fmt: skip
        p.setColor(role, QColor(t[key]))
    p.setColor(r.HighlightedText, QColor("#ffffff"))
    for role in (r.WindowText, r.Text, r.ButtonText):
        p.setColor(QPalette.ColorGroup.Disabled, role, QColor(t["off"]))
    return p


SHEET = """
QToolBar { background: %(base)s; border: 0; border-bottom: 1px solid %(line)s; padding: 4px; spacing: 2px; }
QToolBar::separator { background: %(line)s; width: 1px; margin: 5px 5px; }
QToolButton { border: 1px solid transparent; border-radius: 6px; padding: 4px 8px; }
QToolButton:hover { background: %(hover)s; }
QToolButton:pressed { background: %(select)s; }
QMenuBar { background: %(base)s; }
QMenuBar::item { padding: 4px 9px; border-radius: 4px; background: transparent; }
QMenuBar::item:selected { background: %(hover)s; }
QDockWidget::title { background: %(window)s; padding: 6px 8px; }
QTreeView, QTableView, QPlainTextEdit { background: %(base)s; border: 1px solid %(line)s;
    border-radius: 6px; }
QTreeView::item { padding: 2px 0; }
QTreeView::item:hover, QTableView::item:hover { background: %(hover)s; }
QTreeView::item:selected, QTableView::item:selected { background: %(select)s; color: %(ink)s; }
QTableView { gridline-color: transparent; alternate-background-color: %(window)s; }
QHeaderView::section { background: %(base)s; color: %(muted)s; border: 0;
    border-bottom: 1px solid %(line)s; padding: 4px 6px; }
QPushButton { background: %(base)s; border: 1px solid %(line)s; border-radius: 6px; padding: 5px 12px; }
QPushButton:hover { background: %(hover)s; border-color: %(accent)s; }
QPushButton:pressed { background: %(select)s; }
QPushButton:disabled { color: %(off)s; }
QPushButton:default, QPushButton#primary { background: %(accent)s; color: white; border-color: %(accent)s; }
QPushButton#link { background: transparent; border: 0; text-align: left;
    color: %(accent)s; padding: 4px 6px; }
QPushButton#link:hover { background: %(hover)s; }
QScrollArea { border: 0; background: transparent; }
QLineEdit { background: %(base)s; border: 1px solid %(line)s; border-radius: 5px; padding: 3px 5px; }
QLineEdit:focus { border-color: %(accent)s; }
QLineEdit:disabled { color: %(off)s; background: %(window)s; }
QWidget#card { background: %(base)s; border: 1px solid %(line)s; border-radius: 8px; }
QLabel#muted { color: %(muted)s; }
QLabel#heading { font-weight: 600; }
QLabel#big { font-size: 20pt; font-weight: 600; }
QToolButton#chip { border: 1px solid %(line)s; background: %(base)s; padding: 3px 9px; }
QToolButton#chip:hover { border-color: %(accent)s; }
QToolButton#chip:checked { background: %(select)s; border-color: %(accent)s; color: %(ink)s; }
QToolButton#chip:disabled { color: %(off)s; }
QSplitter::handle { background: transparent; }
QToolTip { background: %(base)s; color: %(ink)s; border: 1px solid %(line)s; padding: 4px; }
"""


def install(app: QApplication) -> None:
    """Use the theme now and whenever the system switches between light and dark."""

    def apply(*_):
        t = DARK if app.styleHints().colorScheme() == Qt.ColorScheme.Dark else LIGHT
        app.setPalette(_palette(t))
        app.setStyleSheet(SHEET % t)

    app.setStyle("Fusion")
    apply()
    app.styleHints().colorSchemeChanged.connect(apply)
