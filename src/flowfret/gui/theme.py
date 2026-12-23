"""One flat look on every system: white surfaces, thin lines and a single accent colour."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QApplication

LIGHT = {
    "surface": "#ffffff", "chrome": "#f4f4f4", "line": "#e3e3e3", "edge": "#c8c8c8", "text": "#1f1f1f",
    "muted": "#666666", "faint": "#a6a6a6", "hover": "#ececec", "press": "#dedede", "accent": "#1f6cb8",
    "accent_hover": "#1a5d9f", "chosen": "#dbe9f7", "unusual": "#8a5200", "link": "#1f6cb8",
}  # fmt: skip
DARK = {
    "surface": "#191919", "chrome": "#232323", "line": "#343434", "edge": "#505050", "text": "#ececec",
    "muted": "#a8a8a8", "faint": "#6c6c6c", "hover": "#303030", "press": "#3b3b3b", "accent": "#3579bd",
    "accent_hover": "#428acf", "chosen": "#243f5a", "unusual": "#f0b04a", "link": "#6db1f0",
}  # fmt: skip

SHEET = """
QLabel#muted { color: %(muted)s; }
QLabel#heading { font-weight: 600; }

QMenuBar, QToolBar, QStatusBar { background: %(chrome)s; border: none; }
QMenuBar::item { padding: 4px 9px; background: transparent; }
QMenuBar::item:selected { background: %(hover)s; }
QToolBar { padding: 3px 6px 6px 6px; spacing: 2px; }
QToolBar::separator { background: %(line)s; width: 1px; margin: 5px 5px; }
QStatusBar::item { border: none; }
QMainWindow::separator { background: %(chrome)s; width: 6px; height: 6px; }
QSplitter::handle { background: transparent; image: none; }
QMainWindow::separator:hover, QSplitter::handle:hover { background: %(press)s; }

QMenu { background: %(surface)s; border: 1px solid %(edge)s; padding: 4px 0; }
QMenu::item { padding: 5px 28px 5px 24px; }
QMenu::item:selected { background: %(chosen)s; color: %(text)s; }
QMenu::item:disabled { color: %(faint)s; }
QMenu::separator { height: 1px; background: %(line)s; margin: 4px 0; }

QPushButton { background: %(surface)s; border: 1px solid %(edge)s; border-radius: 4px;
    padding: 4px 12px; }
QPushButton:hover { background: %(hover)s; }
QPushButton:pressed { background: %(press)s; }
QPushButton:focus { border-color: %(accent)s; }
QPushButton:disabled { color: %(faint)s; border-color: %(line)s; }
QPushButton#primary, QDialog QPushButton:default { background: %(accent)s; color: white;
    border-color: %(accent)s; }
QPushButton#primary:hover, QDialog QPushButton:default:hover { background: %(accent_hover)s; }
QDialog QPushButton:default:disabled { background: %(press)s; color: %(muted)s; border-color: %(press)s; }
QPushButton#flat { background: transparent; border-color: transparent; color: %(link)s;
    padding: 3px 8px; }
QPushButton#flat:hover, QPushButton#flat:focus { background: %(hover)s; }

QToolButton { background: transparent; border: 1px solid transparent; border-radius: 4px;
    padding: 4px 8px; }
QToolButton:hover { background: %(hover)s; }
QToolButton:pressed { background: %(press)s; }
QToolButton:checked { background: %(chosen)s; }
QToolButton:focus { border-color: %(accent)s; }
QToolButton:disabled { color: %(faint)s; }
QToolButton[popupMode="2"] { padding-right: 20px; }
QToolButton::menu-indicator { image: url("%(images)s/arrow.png"); width: 10px; height: 10px;
    subcontrol-position: right center; subcontrol-origin: padding; right: 6px; }
QToolButton#step[place="next"] { color: %(link)s; }
QFrame#segment { border: 1px solid %(edge)s; border-radius: 4px; }
QFrame#segment QToolButton { border-radius: 3px; padding: 3px 9px; }

QLineEdit, QAbstractSpinBox, QComboBox { background: %(surface)s; border: 1px solid %(edge)s;
    border-radius: 4px; padding: 3px 6px; selection-background-color: %(accent)s;
    selection-color: white; }
QLineEdit:focus, QAbstractSpinBox:focus, QComboBox:focus { border-color: %(accent)s; }
QLineEdit:disabled, QAbstractSpinBox:disabled, QComboBox:disabled { color: %(faint)s;
    border-color: %(line)s; }
QAbstractItemView QComboBox { border: none; border-radius: 0; }
QAbstractItemView QLineEdit { border-radius: 0; padding: 0 3px; }
QComboBox { padding-right: 22px; }
QComboBox::drop-down { border: none; width: 20px; }
QComboBox::down-arrow { image: url("%(images)s/arrow.png"); width: 10px; height: 10px; }
QComboBox QAbstractItemView { background: %(surface)s; border: 1px solid %(edge)s; }
QAbstractSpinBox::up-button, QAbstractSpinBox::down-button { border: none; width: 16px; }
QAbstractSpinBox::up-arrow { image: url("%(images)s/arrow_up.png"); width: 8px; height: 8px; }
QAbstractSpinBox::down-arrow { image: url("%(images)s/arrow.png"); width: 8px; height: 8px; }

QCheckBox, QRadioButton { spacing: 7px; }
QCheckBox::indicator, QAbstractItemView::indicator, QRadioButton::indicator { width: 14px;
    height: 14px; border: 1px solid %(muted)s; background: %(surface)s; }
QCheckBox::indicator, QAbstractItemView::indicator { border-radius: 3px; }
QRadioButton::indicator { border-radius: 8px; }
QCheckBox::indicator:hover, QRadioButton::indicator:hover, QCheckBox::indicator:focus,
QRadioButton::indicator:focus { border-color: %(accent)s; }
QCheckBox::indicator:checked, QAbstractItemView::indicator:checked {
    background: %(accent)s; border-color: %(accent)s; image: url("%(images)s/check.png"); }
QRadioButton::indicator:checked { border: 4px solid %(accent)s; width: 8px; height: 8px;
    background: white; }
QCheckBox::indicator:disabled, QRadioButton::indicator:disabled { border-color: %(line)s; }

QSlider::groove:horizontal { height: 3px; border-radius: 1px; background: %(edge)s; }
QSlider::sub-page:horizontal { height: 3px; border-radius: 1px; background: %(accent)s; }
QSlider::handle:horizontal { background: %(accent)s; width: 12px; height: 12px; border-radius: 6px;
    margin: -5px 0; }
QSlider::handle:horizontal:hover { background: %(accent_hover)s; }
QSlider::sub-page:horizontal:disabled, QSlider::handle:horizontal:disabled { background: %(edge)s; }

QGroupBox { border: none; margin-top: 24px; padding: 0; font-weight: 600; }
QGroupBox::title { subcontrol-origin: margin; subcontrol-position: top left; padding: 2px 0; }
QTabWidget::pane { border: none; border-top: 1px solid %(line)s; }
QTabBar::tab { background: transparent; border: none; border-bottom: 2px solid transparent;
    padding: 6px 12px; color: %(muted)s; }
QTabBar::tab:hover { color: %(text)s; }
QTabBar::tab:selected { color: %(text)s; border-bottom-color: %(accent)s; }

QTreeView, QTableView, QListView, QPlainTextEdit, QTextEdit, QScrollArea { background: %(surface)s;
    border: none; }
QDialog QTreeView, QDialog QTableView, QDialog QListView, QDialog QPlainTextEdit, QDialog QTextEdit {
    border: 1px solid %(line)s; }
QTreeView, QTableView, QListView { outline: 0; gridline-color: %(line)s; }
QTreeView::item { padding: 3px 0; }
QAbstractScrollArea::corner { background: transparent; border: none; }
QTreeView::item:selected, QTableView::item:selected, QListView::item:selected {
    background: %(chosen)s; color: %(text)s; }
QHeaderView::section { background: %(surface)s; color: %(muted)s; border: none;
    border-bottom: 1px solid %(line)s; padding: 5px 6px; }
QTableCornerButton::section { background: %(surface)s; border: none; }

QScrollBar { background: transparent; border: none; margin: 0; }
QScrollBar:vertical { width: 11px; }
QScrollBar:horizontal { height: 11px; }
QScrollBar::handle { background: %(edge)s; border-radius: 3px; margin: 2px; }
QScrollBar::handle:vertical { min-height: 28px; }
QScrollBar::handle:horizontal { min-width: 28px; }
QScrollBar::handle:hover { background: %(muted)s; }
QScrollBar::add-line, QScrollBar::sub-line { width: 0; height: 0; }
QScrollBar::add-page, QScrollBar::sub-page { background: transparent; }
QProgressBar { border: none; border-radius: 2px; background: %(line)s; max-height: 6px;
    color: transparent; }
QProgressBar::chunk { background: %(accent)s; border-radius: 2px; }
QToolTip { background: %(surface)s; color: %(text)s; border: 1px solid %(edge)s; padding: 3px; }
"""


def restyle(w) -> None:
    """Apply the look again after a property of a widget changed."""
    w.style().unpolish(w)
    w.style().polish(w)


def is_dark() -> bool:
    return QApplication.palette().color(QPalette.ColorRole.Base).lightness() < 128


def color(name: str) -> str:
    return (DARK if is_dark() else LIGHT)[name]


def _palette(c: dict[str, str]) -> QPalette:
    p, role = QPalette(), QPalette.ColorRole
    for names, key in (
        ((role.Window, role.Base, role.Button, role.ToolTipBase), "surface"),
        ((role.AlternateBase,), "chrome"),
        ((role.WindowText, role.Text, role.ButtonText, role.ToolTipText, role.HighlightedText), "text"),
        ((role.Highlight,), "chosen"),
        ((role.PlaceholderText,), "muted"),
        ((role.Mid,), "edge"),
        ((role.Link, role.Accent), "accent"),
    ):
        for r in names:
            p.setColor(r, QColor(c[key]))
    for r in (role.WindowText, role.Text, role.ButtonText):
        p.setColor(QPalette.ColorGroup.Disabled, r, QColor(c["faint"]))
    return p


def install(app: QApplication) -> None:
    """The look, in step with the light or dark mode of the system."""
    app.setStyle("Fusion")

    def apply(*_):
        c = DARK if app.styleHints().colorScheme() == Qt.ColorScheme.Dark else LIGHT
        app.setPalette(_palette(c))
        app.setStyleSheet(SHEET % (c | {"images": (Path(__file__).parent / "images").as_posix()}))

    apply()
    app.styleHints().colorSchemeChanged.connect(apply)
