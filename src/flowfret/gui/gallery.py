"""A small curve for every construct, to find the ones that need a look."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PySide6.QtCore import QPointF, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPixmap, QPolygonF
from PySide6.QtWidgets import (
    QAbstractItemView,
    QButtonGroup,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QStyledItemDelegate,
    QVBoxLayout,
    QWidget,
)  # fmt: skip

from ..core import export, render
from ..core.settings import PlotSettings
from . import theme
from .controls import choice
from .plots import FIT, GRAY, ink, readable

ROLE = Qt.ItemDataRole.UserRole
SIZE = QSize(196, 150)
PLOT = QRectF(8, 38, 180, 104)
YLIM = (-0.1, 0.8)
CELLS = 20_000
BATCH = 8
FILTERS = (("all", "All"), ("good", "Good"), ("weak", "Weak or none"), ("check", "Check"),
           ("unreliable", "Unreliable"), ("open", "Not fitted"))  # fmt: skip


def kind(f) -> str:
    return f.fit.quality or "open"


def thumbnail(study, f, side: str, scale: float) -> tuple[np.ndarray, np.ndarray | None]:
    """Picture of the cells and the curve in units of the picture, 0 to 1."""
    c = study.cells(f, limit=CELLS)
    x, y = (c.dfree, c.ea) if side == "ea" else (c.afree, c.ed)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    top = max(float(np.percentile(x, 99)) * 1.05, 1.0) if x.size else 1.0
    w, h = round(PLOT.width() * scale), round(PLOT.height() * scale)
    look = PlotSettings(style="density", dot_size=2.0, colormap=study.settings.plot.colormap)
    picture = render.paint([render.count_pixels(x, y, (0, top), YLIM, w, h)], [(0, 0, 0)], look, scale)
    grid = np.linspace(0, top, 90)
    curve = export.fit_curve(f.fit, side, grid)
    if curve is None:
        return picture, None
    return picture, np.column_stack([grid / top, (curve - YLIM[0]) / (YLIM[1] - YLIM[0])])


class _Card(QStyledItemDelegate):
    def sizeHint(self, _option, _index) -> QSize:
        return SIZE + QSize(10, 10)

    def paint(self, p: QPainter, option, index) -> None:
        f, picture = index.data(ROLE), index.data(ROLE + 1)
        pal = option.palette
        p.save()
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = QRectF(option.rect).adjusted(5, 5, -5, -5)
        chosen = bool(option.state & option.state.State_Selected)
        p.setPen(QPen(pal.highlight().color() if chosen else QColor(GRAY), 2 if chosen else 1))
        p.setBrush(pal.base())
        p.drawRect(r)
        p.translate(r.topLeft())
        m = p.fontMetrics()
        p.setPen(QColor(ink()))
        name = m.elidedText(index.data(ROLE + 2), Qt.TextElideMode.ElideMiddle, SIZE.width() - 16)
        p.drawText(QPointF(8, 16), name)
        fit = f.fit
        text = "not fitted"
        if fit.kd:
            text = f"{index.data(ROLE + 3)} {'> ' if fit.undetected else ''}"
            text += readable(fit.ci[0][0] if fit.undetected else fit.kd)
        p.setPen(QColor(ink()))
        p.drawText(QPointF(8, 32), text)
        if fit.quality:
            p.setPen(theme.quality_color(fit.quality))
            mark = fit.verdict
            p.drawText(QPointF(SIZE.width() - 8 - m.horizontalAdvance(mark), 32), mark)
        if picture is not None:
            pixels, curve = picture
            p.drawPixmap(PLOT, pixels, QRectF(pixels.rect()))
            p.setPen(QPen(QColor(GRAY), 0.5))
            zero = PLOT.bottom() + YLIM[0] / (YLIM[1] - YLIM[0]) * PLOT.height()
            p.drawLine(QPointF(PLOT.left(), zero), QPointF(PLOT.right(), zero))
            if curve is not None:
                p.setPen(QPen(QColor(FIT), 2))
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.setClipRect(PLOT)
                p.drawPolyline(QPolygonF([
                    QPointF(PLOT.left() + a * PLOT.width(), PLOT.bottom() - b * PLOT.height())
                    for a, b in curve
                ]))  # fmt: skip
        p.restore()


class Gallery(QWidget):
    picked = Signal(list)  # files selected here
    opened = Signal(object)  # double click

    def __init__(self, parent=None):
        super().__init__(parent)
        self.study, self.side, self.show_kind = None, "ed", "all"
        self._made: dict[str, tuple] = {}  # uid -> (key, pixmap, curve)
        self._todo: list = []
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        row = QHBoxLayout()
        row.setSpacing(4)
        self.filters, group = {}, QButtonGroup(self)
        for key, text in FILTERS:
            b = self.filters[key] = choice(text, "", one_of=True)
            group.addButton(b)
            b.clicked.connect(lambda _=False, k=key: self._filter(k))
            row.addWidget(b)
        self.filters["all"].setChecked(True)
        row.addStretch()
        sides = QButtonGroup(self)
        self.sides = {}
        for key, text in (("ed", "ED curve"), ("ea", "EA curve")):
            b = self.sides[key] = choice(text, "", one_of=True)
            sides.addButton(b)
            b.clicked.connect(lambda _=False, k=key: self._side(k))
            row.addWidget(b)
        self.sides["ed"].setChecked(True)
        lay.addLayout(row)
        self.list = QListWidget()
        self.list.setViewMode(QListWidget.ViewMode.IconMode)
        self.list.setResizeMode(QListWidget.ResizeMode.Adjust)
        self.list.setMovement(QListWidget.Movement.Static)
        self.list.setUniformItemSizes(True)
        self.list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.list.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.list.setItemDelegate(_Card(self.list))
        self.list.itemSelectionChanged.connect(
            lambda: self.picked.emit([it.data(ROLE) for it in self.list.selectedItems()])
        )
        self.list.itemDoubleClicked.connect(lambda it: self.opened.emit(it.data(ROLE)))
        lay.addWidget(self.list, 1)
        self.empty = QLabel()
        self.empty.setObjectName("muted")
        self.empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.addWidget(self.empty)
        self._timer = QTimer(self, singleShot=True, interval=0)
        self._timer.timeout.connect(self._draw_some)

    def _filter(self, key: str) -> None:
        self.show_kind = key
        self.fill(self.study)

    def _side(self, key: str) -> None:
        self.side = key
        self.fill(self.study)

    def _key(self, f) -> tuple:
        r = f.fit
        return (
            self.study.signature(f),
            r.kd,
            r.ea_max,
            r.ed_max,
            r.n,
            self.side,
            self.study.settings.plot.colormap,
        )

    def fill(self, study, selected=()) -> None:
        self.study = study
        files = [f for f in study.constructs if f.events and study.ready(f)]
        counts = {k: sum(kind(f) == k for f in files) for k, _ in FILTERS} | {"all": len(files)}
        for k, text in FILTERS:
            self.filters[k].setText(f"{text} {counts[k]}")
            self.filters[k].setVisible(k == "all" or counts[k] > 0 or k == self.show_kind)
        shown = [f for f in files if self.show_kind in ("all", kind(f))]
        chosen = {f.uid for f in selected} or {it.data(ROLE).uid for it in self.list.selectedItems()}
        at = self.list.verticalScrollBar().value()
        self.list.blockSignals(True)
        self.list.clear()
        self._todo = []
        skip = export.shared_start([study.label(f) for f in shown])
        for f in shown:
            it = QListWidgetItem(self.list)
            it.setData(ROLE, f)
            it.setData(ROLE + 2, study.label(f)[skip:])
            it.setData(ROLE + 3, "Kd")
            it.setData(
                Qt.ItemDataRole.AccessibleTextRole, f"{study.label(f)}, {f.fit.verdict or 'not fitted'}"
            )
            it.setToolTip(f"{study.label(f)}\n{f.fit.note}".strip())
            it.setSelected(f.uid in chosen)
            made = self._made.get(f.uid)
            if made:
                it.setData(ROLE + 1, made[1:])  # an older picture until the new one is there
            if not made or made[0] != self._key(f):
                self._todo.append((it, f))
        self.list.blockSignals(False)
        self.list.verticalScrollBar().setValue(at)
        self.empty.setVisible(not shown)
        self.empty.setText("Calibrate first: the curves need it." if not files else "None of this kind.")
        self._timer.start()

    def _draw_some(self) -> None:
        """A few at a time, so that the window stays usable."""
        if not self._todo or not self.isVisible():
            return
        part, self._todo = self._todo[:BATCH], self._todo[BATCH:]
        scale = self.devicePixelRatioF()
        with ThreadPoolExecutor(4) as pool:
            made = list(pool.map(lambda t: thumbnail(self.study, t[1], self.side, scale), part))
        for (it, f), (rgba, curve) in zip(part, made, strict=True):
            img = np.ascontiguousarray(rgba[::-1])
            h, w = img.shape[:2]
            pix = QPixmap.fromImage(QImage(img.data, w, h, w * 4, QImage.Format.Format_RGBA8888).copy())
            self._made[f.uid] = (self._key(f), pix, curve)
            it.setData(ROLE + 1, (pix, curve))
        self._timer.start()

    def showEvent(self, ev) -> None:
        super().showEvent(ev)
        self._timer.start()

    def choose(self, files) -> None:
        """Select the files that are selected in the list on the left."""
        self.list.blockSignals(True)
        for i in range(self.list.count()):
            it = self.list.item(i)
            it.setSelected(it.data(ROLE) in files)
        self.list.blockSignals(False)
        self.list.viewport().update()
