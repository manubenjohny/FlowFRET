"""The bar above the plots, and the page shown before any file is loaded."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtCore import QPoint, QRect, QSize, Qt, Signal
from PySide6.QtGui import QIcon, QImage, QPixmap
from PySide6.QtWidgets import (
    QAbstractButton,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLayout,
    QListWidget,
    QMenu,
    QPushButton,
    QRadioButton,
    QSizePolicy,
    QSlider,
    QToolButton,
    QVBoxLayout,
    QWidget,
    QWidgetAction,
)  # fmt: skip

from ..core.render import colormap
from ..core.settings import PlotSettings

COLORMAPS = {"blue": "Blue", "turbo": "Turbo", "jet": "Jet (MATLAB)", "viridis": "Viridis", "magma": "Magma"}
LEAST = 0.005  # opacity at the first step of the slider


def opacity_of(step: int) -> float:
    """Slider steps 0 to 100 are even on a log scale: millions of cells need very faint dots."""
    return 0.0 if step <= 0 else LEAST ** (1 - step / 100)


def step_of(opacity: float) -> int:
    if opacity <= 0:
        return 0
    return max(1, round(100 * (1 - np.log(min(opacity, 1.0)) / np.log(LEAST))))


class FlowLayout(QLayout):
    """Lays groups of controls side by side and wraps them on a narrow window."""

    def __init__(self, parent=None, gap: int = 14):
        super().__init__(parent)
        self.items, self.gap = [], gap
        self.setContentsMargins(0, 0, 0, 0)

    def addItem(self, item) -> None:
        self.items.append(item)

    def count(self) -> int:
        return len(self.items)

    def itemAt(self, i):
        return self.items[i] if 0 <= i < len(self.items) else None

    def takeAt(self, i):
        return self.items.pop(i) if 0 <= i < len(self.items) else None

    def expandingDirections(self):
        return Qt.Orientation(0)

    def hasHeightForWidth(self) -> bool:
        return True

    def heightForWidth(self, width: int) -> int:
        return self._place(QRect(0, 0, width, 0), dry=True)

    def setGeometry(self, rect: QRect) -> None:
        super().setGeometry(rect)
        self._place(rect)

    def sizeHint(self) -> QSize:
        return self.minimumSize()

    def minimumSize(self) -> QSize:
        size = QSize()
        for it in self.items:
            size = size.expandedTo(it.minimumSize())
        return size

    def _place(self, rect: QRect, dry: bool = False) -> int:
        lines, x = [[]], 0
        for it in self.items:
            if it.isEmpty():  # hidden
                continue
            hint = it.sizeHint()
            if x and x + hint.width() > rect.width():
                lines.append([])
                x = 0
            lines[-1].append((it, x, hint))
            x += hint.width() + self.gap
        y = rect.y()
        for line in lines:
            height = max((hint.height() for *_, hint in line), default=0)
            if not dry:
                for it, x, hint in line:
                    it.setGeometry(QRect(QPoint(rect.x() + x, y + (height - hint.height()) // 2), hint))
            y += height + 5
        return y - 5 - rect.y()


def choice(text: str, tip: str, one_of: bool = False) -> QAbstractButton:
    """A check box, or a radio button for one of several."""
    b = (QRadioButton if one_of else QCheckBox)(text)
    b.setToolTip(tip)
    return b


def toggle(text: str, tip: str = "") -> QToolButton:
    """A flat button that stays down while it is on."""
    b = QToolButton(text=text, checkable=True)
    b.setToolTip(tip)
    return b


class Segment(QFrame):
    """One of several, side by side in a thin frame."""

    def __init__(self, options, chosen, parent=None):
        """``options``: (key, text, tip); ``chosen`` is called with the key of a pressed button."""
        super().__init__(parent)
        self.setObjectName("segment")
        lay = QHBoxLayout(self)
        lay.setContentsMargins(1, 1, 1, 1)
        lay.setSpacing(1)
        group = QButtonGroup(self)
        self.buttons: dict[str, QToolButton] = {}
        for key, text, tip in options:
            b = self.buttons[key] = toggle(text, tip)
            group.addButton(b)
            b.clicked.connect(lambda _=False, k=key: chosen(k))
            lay.addWidget(b)


class MoreButton(QToolButton):
    """A button that opens a small sheet with further controls."""

    def __init__(self, text: str, parent=None):
        super().__init__(parent, text=text)
        self.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.sheet = QWidget()
        self.rows = QGridLayout(self.sheet)
        self.rows.setContentsMargins(14, 10, 14, 10)
        self.rows.setVerticalSpacing(9)
        self.rows.setHorizontalSpacing(12)
        menu, action = QMenu(self), QWidgetAction(self)
        action.setDefaultWidget(self.sheet)
        menu.addAction(action)
        self.setMenu(menu)

    def add(self, *widgets) -> None:
        """One widget over the whole width, or a label and its control."""
        r = self.rows.rowCount()
        for c, w in enumerate(widgets):
            self.rows.addWidget(w, r, c, 1, 1 if len(widgets) > 1 else 2)


def swatch(name: str) -> QIcon:
    row = colormap(name)(np.linspace(0, 1, 44), bytes=True).astype(np.uint8)
    img = np.ascontiguousarray(np.repeat(row[None], 12, 0))
    return QIcon(QPixmap.fromImage(QImage(img.data, 44, 12, 44 * 4, QImage.Format.Format_RGBA8888).copy()))


class ColorBox(QComboBox):
    """Density colours, each shown from sparse to crowded."""

    def __init__(self, name: str, parent=None):
        super().__init__(parent)
        self.setIconSize(QSize(44, 12))
        for key, text in COLORMAPS.items():
            self.addItem(swatch(key), text, key)
        self.choose(name)

    def choose(self, name: str) -> None:
        if self.findData(name) < 0:  # any matplotlib name may stand in the settings file
            self.addItem(swatch(name), name, name)
        self.setCurrentIndex(self.findData(name))


class PlotBar(QWidget):
    """How the cells are drawn. Changes ``look`` and says so."""

    look_changed = Signal()  # the same cells in another way
    content_changed = Signal()  # other cells or curves

    def __init__(self, look: PlotSettings, parent=None):
        super().__init__(parent)
        self.look = look
        self._busy = False
        self.flow = flow = FlowLayout(self, gap=4)
        policy = QSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Minimum)
        policy.setHeightForWidth(True)
        self.setSizePolicy(policy)

        styles = Segment((
            ("dots", "Dots", "Every cell as a dot; crowded regions look darker"),
            ("density", "Density", "Dots coloured by how many cells are near"),
            ("contours", "Contours", "Areas of equal density; several files are shown as outlines"),
        ), self._style)  # fmt: skip
        self.styles = styles.buttons
        flow.addWidget(styles)
        self.norm_x = toggle("X-normalised", "Density relative to the peak at the same concentration, so "
                                           "sparse concentrations show as well as crowded ones")  # fmt: skip
        self.norm_x.clicked.connect(self._norm_x)
        flow.addWidget(self.norm_x)

        self.toggles: dict[str, QAbstractButton] = {}
        for key, text, tip in (
            ("lines", "Contour lines", "Lines of equal density over the cells"),
            ("kd_band", "Kd range", "Shade the curves between the ends of the 95% range of Kd"),
            ("medians", "Medians", "Median of the cells in steps of the binding curve, on the FRET plots"),
            ("log_x", "Log concentration", "On the FRET plots"),
        ):
            b = self.toggles[key] = toggle(text, tip) if key in ("kd_band", "medians") else choice(text, tip)
            b.clicked.connect(lambda on, k=key: self._toggle(k, on))
        flow.addWidget(self.toggles["kd_band"])
        flow.addWidget(self.toggles["medians"])

        self.opacity, self.size = QSlider(Qt.Orientation.Horizontal), QSlider(Qt.Orientation.Horizontal)
        self.opacity.setRange(0, 100)
        self.opacity.setFixedWidth(90)
        self.opacity.setToolTip("Opacity of one dot. Overlapping dots add up. All the way left hides them.")
        self.size.setRange(2, 20)  # half points
        self.size.setFixedWidth(80)
        self.size.setToolTip("Size of a dot")
        self.percent = QLabel()
        self.percent.setFixedWidth(self.percent.fontMetrics().horizontalAdvance("100% ") + 2)
        self.opacity.valueChanged.connect(self._opacity)
        self.size.valueChanged.connect(self._size)
        flow.addWidget(self._group("Opacity", self.opacity, self.percent))
        flow.addWidget(self._group("Dot size", self.size))
        self.colors = ColorBox(look.colormap)
        self.colors.setToolTip("Colours from sparse to crowded, for one file. Dots change to density.")
        self.colors.activated.connect(self._color)
        flow.addWidget(self._group("Colours", self.colors))
        self.more = MoreButton("More")
        self.more.setToolTip("Contour lines, axes and which plots to show")
        self.more.add(self.toggles["lines"])
        self.more.add(self.toggles["log_x"])
        self.show_look(look)

    def _group(self, title: str, *widgets) -> QWidget:
        box = QWidget()
        lay = QHBoxLayout(box)
        lay.setContentsMargins(8, 5, 4, 5)
        lay.setSpacing(6)
        label = QLabel(title)
        label.setVisible(bool(title))
        lay.addWidget(label)
        for w in widgets:
            lay.addWidget(w)
        return box

    def show_look(self, look: PlotSettings) -> None:
        """Take over settings and show them."""
        self.look, self._busy = look, True
        dots = look.style == "dots"
        self.styles.get(look.style, self.styles["dots"]).setChecked(True)
        self.norm_x.setChecked(look.norm_x)
        for key, b in self.toggles.items():
            b.setChecked(getattr(look, key))
        opacity = look.opacity if dots else look.density_opacity
        self.opacity.setValue(step_of(opacity))
        self._show_percent(opacity)
        self.size.setValue(round(look.dot_size * 2))
        self.size.setEnabled(look.style != "contours")
        self.colors.choose(look.colormap)
        self._busy = False

    def _show_percent(self, v: float) -> None:
        self.percent.setText(f"{100 * v:.0f}%" if v >= 0.0995 or v == 0 else f"{100 * v:.1f}%")

    def _changed(self) -> None:
        self.show_look(self.look)
        self.look_changed.emit()

    def _style(self, key: str) -> None:
        self.look.style = key
        if key == "dots" and not self.look.lines:
            self.look.norm_x = False  # plain dots have no density to relate
        self._changed()

    def _norm_x(self, on: bool) -> None:
        self.look.norm_x = on
        if on and self.look.style == "dots" and not self.look.lines:
            self.look.style = "density"
        self._changed()

    def _toggle(self, key: str, on: bool) -> None:
        setattr(self.look, key, on)
        if key == "lines" and not on and self.look.style == "dots":
            self.look.norm_x = False
        self.show_look(self.look)
        (self.look_changed if key == "lines" else self.content_changed).emit()

    def _opacity(self, step: int) -> None:
        if not self._busy:
            v = opacity_of(step)
            setattr(self.look, "opacity" if self.look.style == "dots" else "density_opacity", v)
            self._show_percent(v)
            self.look_changed.emit()

    def _size(self, half: int) -> None:
        if not self._busy:
            self.look.dot_size = half / 2
            self.look_changed.emit()

    def _color(self) -> None:
        """Plain dots have no density to colour, so a choice of colours shows it."""
        self.look.colormap = self.colors.currentData()
        if self.look.style == "dots":
            self.look.style = "density"
        self._changed()


class StartPage(QWidget):
    """Shown while no files are loaded: the ways to begin, and the last projects."""

    def __init__(self, load, pipeline, open_project, open_path, example, parent=None):
        super().__init__(parent)
        self.open_path = open_path
        lay = QVBoxLayout(self)
        lay.setContentsMargins(24, 20, 24, 20)
        text = QLabel("No files loaded. Files and folders can also be dropped here.")
        text.setWordWrap(True)
        lay.addWidget(text)
        row = FlowLayout(gap=6)
        for text, slot in (("Full pipeline…", pipeline), ("Load folder…", load),
                           ("Open project…", open_project), ("Open example data", example)):  # fmt: skip
            b = QPushButton(text)
            b.setObjectName("primary" if slot == pipeline else "")
            b.clicked.connect(lambda _=False, s=slot: s())
            row.addWidget(b)
        lay.addLayout(row)
        lay.addSpacing(12)
        self.recent_title = QLabel("Recent projects (double click to open)", wordWrap=True)
        lay.addWidget(self.recent_title)
        self.recent = QListWidget()
        self.recent.setMaximumSize(760, 190)
        self.recent.itemActivated.connect(lambda it: self.open_path(Path(it.toolTip())))
        lay.addWidget(self.recent)
        lay.addStretch()

    def show_recent(self, paths: list[str]) -> None:
        self.recent.clear()
        for p in [p for p in paths if Path(p).exists()][:8]:
            self.recent.addItem(f"{Path(p).stem}    {Path(p).parent}")
            self.recent.item(self.recent.count() - 1).setToolTip(p)
        for w in (self.recent, self.recent_title):
            w.setVisible(self.recent.count() > 0)
