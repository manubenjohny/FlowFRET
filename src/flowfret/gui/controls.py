"""The bar above the plots, and the page shown before any file is loaded."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtCore import QPoint, QRect, QSize, Qt, Signal
from PySide6.QtGui import QIcon, QImage, QPixmap
from PySide6.QtWidgets import (
    QButtonGroup,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QLayout,
    QPushButton,
    QSizePolicy,
    QSlider,
    QToolButton,
    QVBoxLayout,
    QWidget,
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
        x, y, line = rect.x(), rect.y(), 0
        for it in self.items:
            hint = it.sizeHint()
            if x > rect.x() and x + hint.width() > rect.right() + 1:
                x, y, line = rect.x(), y + line + 5, 0
            if not dry:
                it.setGeometry(QRect(QPoint(x, y), hint))
            x += hint.width() + self.gap
            line = max(line, hint.height())
        return y + line - rect.y()


def chip(text: str, tip: str) -> QToolButton:
    b = QToolButton(text=text, checkable=True)
    b.setObjectName("chip")
    b.setToolTip(tip)
    b.setCursor(Qt.CursorShape.PointingHandCursor)
    return b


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
        flow = FlowLayout(self)
        policy = QSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Minimum)
        policy.setHeightForWidth(True)
        self.setSizePolicy(policy)

        self.styles: dict[str, QToolButton] = {}
        group = QButtonGroup(self)
        for key, text, tip in (
            ("dots", "Dots", "Every cell as a dot; crowded regions look darker"),
            ("density", "Density", "Dots coloured by how many cells are near"),
            ("contours", "Contours", "Areas of equal density; several files are shown as outlines"),
        ):
            b = self.styles[key] = chip(text, tip)
            group.addButton(b)
            b.clicked.connect(lambda _=False, k=key: self._style(k))
        self.norm_x = chip("X-normalised", "Density relative to the peak at the same concentration, so "
                                           "sparse concentrations show as well as crowded ones")  # fmt: skip
        self.norm_x.clicked.connect(self._norm_x)
        flow.addWidget(self._group("Cells", *self.styles.values(), self.norm_x))

        self.toggles: dict[str, QToolButton] = {}
        for key, text, tip in (
            ("lines", "Contour lines", "Lines of equal density over the cells"),
            ("medians", "Medians", "Median of the cells in steps of the binding curve, on the FRET plots"),
            ("log_x", "Log concentration", "On the FRET plots"),
        ):
            b = self.toggles[key] = chip(text, tip)
            b.clicked.connect(lambda on, k=key: self._toggle(k, on))
        flow.addWidget(self._group("Overlay", self.toggles["lines"], self.toggles["medians"]))
        flow.addWidget(self._group("Axis", self.toggles["log_x"]))

        self.opacity, self.size = QSlider(Qt.Orientation.Horizontal), QSlider(Qt.Orientation.Horizontal)
        self.opacity.setRange(0, 100)
        self.opacity.setFixedWidth(110)
        self.opacity.setToolTip("Opacity of one dot. Overlapping dots add up. All the way left hides them.")
        self.size.setRange(2, 20)  # half points
        self.size.setFixedWidth(64)
        self.size.setToolTip("Size of a dot")
        self.percent = QLabel()
        self.percent.setFixedWidth(self.percent.fontMetrics().horizontalAdvance("100% ") + 2)
        self.opacity.valueChanged.connect(self._opacity)
        self.size.valueChanged.connect(self._size)
        flow.addWidget(self._group("Opacity", self.opacity, self.percent))
        flow.addWidget(self._group("Dot size", self.size))

        self.colors = ColorBox(look.colormap)
        self.colors.setToolTip("Colours from sparse to crowded, for one file")
        self.colors.activated.connect(self._color)
        self.color_group = self._group("Colours", self.colors)
        flow.addWidget(self.color_group)
        self.show_look(look)

    def _group(self, title: str, *widgets) -> QWidget:
        box = QWidget()
        box.setMinimumHeight(30)
        lay = QHBoxLayout(box)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)
        label = QLabel(title)
        label.setObjectName("muted")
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
        self.color_group.setEnabled(not dots)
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
        self.look.colormap = self.colors.currentData()
        self.look_changed.emit()


class StartPage(QWidget):
    """What to do first, and the last projects."""

    def __init__(self, load, open_project, open_path, example, parent=None):
        super().__init__(parent)
        self.open_path = open_path
        outer = QVBoxLayout(self)
        outer.addStretch(2)
        column = QWidget()
        column.setFixedWidth(460)
        lay = QVBoxLayout(column)
        lay.setSpacing(10)
        title = QLabel("Start an analysis")
        title.setObjectName("big")
        hint = QLabel("Drop a folder, FCS files or a project anywhere on this window, or choose one here.")
        hint.setObjectName("muted")
        hint.setWordWrap(True)
        lay.addWidget(title)
        lay.addWidget(hint)
        row = QHBoxLayout()
        for text, slot, name in (("Load folder…", load, "primary"), ("Open project…", open_project, "")):
            b = QPushButton(text)
            b.setObjectName(name)
            b.setMinimumHeight(36)
            b.clicked.connect(lambda _=False, s=slot: s())
            row.addWidget(b)
        lay.addLayout(row)
        try_it = QPushButton("New here? Try it with example data")
        try_it.setObjectName("link")
        try_it.setCursor(Qt.CursorShape.PointingHandCursor)
        try_it.clicked.connect(lambda: example())
        lay.addWidget(try_it)
        self.recent_title = QLabel("Recent projects")
        self.recent_title.setObjectName("heading")
        lay.addSpacing(12)
        lay.addWidget(self.recent_title)
        self.recent = QVBoxLayout()
        self.recent.setSpacing(2)
        lay.addLayout(self.recent)
        outer.addWidget(column, 0, Qt.AlignmentFlag.AlignHCenter)
        outer.addStretch(3)

    def show_recent(self, paths: list[str]) -> None:
        while self.recent.count():
            self.recent.takeAt(0).widget().deleteLater()
        paths = [p for p in paths if Path(p).exists()][:5]
        self.recent_title.setVisible(bool(paths))
        for p in paths:
            b = QPushButton(f"{Path(p).stem}   –   {Path(p).parent}")
            b.setObjectName("link")
            b.setToolTip(p)
            b.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            b.clicked.connect(lambda _=False, p=p: self.open_path(Path(p)))
            self.recent.addWidget(b)
