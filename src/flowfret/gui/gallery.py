"""A small curve for every construct, to find the ones that need a look."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PySide6.QtCore import QPointF, QRect, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPixmap, QPolygonF
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QStyledItemDelegate,
    QVBoxLayout,
    QWidget,
)  # fmt: skip

from ..core import export, overview, render
from ..core.fitting import NO_KD
from ..core.settings import PlotSettings
from .arrange import Carry, Load, Place, menu_button
from .controls import FlowLayout, Segment
from .plots import ACCENT, FIT, GRAY, ink, range_text, readable
from .theme import color

ROLE = Qt.ItemDataRole.UserRole
SIZE = QSize(196, 150)
PLOT = QRectF(8, 38, 180, 104)
YLIM = (-0.1, 0.8)
CELLS = 20_000
BATCH = 8
OLD = "outdated"
HEAD = 30  # height of the heading of a group
FILTERS = (("all", "All"), ("fitted", "Fitted"), ("open", "Not fitted"))


def kind(f) -> str:
    return "fitted" if f.fit.kd else "open"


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
    def sizeHint(self, _option, index) -> QSize:
        if index.data(ROLE) is None:  # a heading takes the whole line
            return QSize(max(self.parent().viewport().width() - 4, 100), HEAD)
        return SIZE + QSize(10, 10)

    def paint(self, p: QPainter, option, index) -> None:
        f, picture = index.data(ROLE), index.data(ROLE + 1)
        pal = option.palette
        p.save()
        if f is None:
            font = p.font()
            font.setBold(True)
            p.setFont(font)
            p.setPen(QColor(ink()))
            r = QRectF(option.rect).adjusted(6, 0, -6, -3)
            p.drawText(r, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignBottom, index.data(ROLE + 2))
            p.restore()
            return
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = QRectF(option.rect).adjusted(5, 5, -5, -5)
        chosen = bool(option.state & option.state.State_Selected)
        p.setPen(QPen(QColor(ACCENT if chosen else color("line")), 2 if chosen else 1))
        p.setBrush(pal.base())
        p.drawRect(r)
        p.translate(r.topLeft())
        m = p.fontMetrics()
        p.setPen(QColor(ink()))
        room = SIZE.width() - 16
        if index.data(ROLE + 6):
            wide = m.horizontalAdvance(OLD)
            p.setPen(QColor(color("muted")))
            p.drawText(QPointF(8 + room - wide, 16), OLD)
            p.setPen(QColor(ink()))
            room -= wide + 6
        name = m.elidedText(index.data(ROLE + 2), Qt.TextElideMode.ElideMiddle, room)
        p.drawText(QPointF(8, 16), name)
        fit = f.fit
        text = "not fitted"
        if fit.kd:
            text = fit.kd_text(readable)
            text = text if text == NO_KD else f"{index.data(ROLE + 3)} {text}"
        p.setPen(QColor(ink()))
        p.drawText(QPointF(8, 32), text)
        if mark := range_text(fit):
            p.drawText(QPointF(SIZE.width() - 8 - m.horizontalAdvance(mark), 32), mark)
        plot = PLOT
        if folder := index.data(ROLE + 4):
            plot = PLOT.adjusted(0, 16, 0, 0)  # below the folder
            p.setPen(QColor(color("muted")))
            p.drawText(QPointF(8, 48), m.elidedText(folder, Qt.TextElideMode.ElideMiddle, SIZE.width() - 16))
        if picture is not None:
            pixels, curve = picture
            p.drawPixmap(plot, pixels, QRectF(pixels.rect()))
            p.setPen(QPen(QColor(GRAY), 0.5))
            zero = plot.bottom() + YLIM[0] / (YLIM[1] - YLIM[0]) * plot.height()
            p.drawLine(QPointF(plot.left(), zero), QPointF(plot.right(), zero))
            if curve is not None:
                p.setPen(QPen(QColor(FIT), 2))
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.setClipRect(plot)
                p.drawPolyline(QPolygonF([
                    QPointF(plot.left() + a * plot.width(), plot.bottom() - b * plot.height())
                    for a, b in curve
                ]))  # fmt: skip
        p.restore()


class Gallery(QWidget):
    picked = Signal(list)  # files selected here
    opened = Signal(object)  # double click
    arranged = Signal(list, object, bool, bool)  # files, where: beside this file, after it, join it

    def __init__(self, parent=None):
        super().__init__(parent)
        self.study, self.side, self.show_kind = None, "ed", "all"
        self._made: dict[str, tuple] = {}  # uid -> (key, pixmap, curve)
        self._todo: list = []
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        row = FlowLayout(gap=10)
        kinds = Segment([(k, t, "") for k, t in FILTERS], self._filter)
        self.kinds, self.filters = kinds, kinds.buttons
        self.filters["all"].setChecked(True)
        sides = Segment((("ed", "ED curve", ""), ("ea", "EA curve", "")), self._side)
        self.sides = sides.buttons
        row.addWidget(sides)
        row.addWidget(kinds)
        self.group_button = menu_button("Group by", "What stands together, here and in the file list")
        self.sort_button = menu_button("Sort", "Order of groups and files. They can also be dragged")
        row.addWidget(self.group_button)
        row.addWidget(self.sort_button)
        self.sides["ed"].setChecked(True)
        lay.addLayout(row)
        self.list = QListWidget()
        self.list.setViewMode(QListWidget.ViewMode.IconMode)
        self.list.setResizeMode(QListWidget.ResizeMode.Adjust)
        self.list.setMovement(QListWidget.Movement.Static)
        self.list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.list.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.list.setItemDelegate(_Card(self.list))
        self.list.itemSelectionChanged.connect(
            lambda: self.picked.emit([it.data(ROLE) for it in self.list.selectedItems()])
        )
        self.list.itemDoubleClicked.connect(lambda it: it.data(ROLE) and self.opened.emit(it.data(ROLE)))
        self.list.itemClicked.connect(self._clicked)
        self.carry = Carry(self.list.viewport(), self.list, self._take, self._find, self._drop)
        lay.addWidget(self.list, 1)
        self.empty = QLabel()
        self.empty.setObjectName("muted")
        self.empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.addWidget(self.empty)
        self._timer = QTimer(self, singleShot=True, interval=0)
        self._timer.timeout.connect(self._draw_some)

    def _group(self, name: str) -> list[QListWidgetItem]:
        cards = (self.list.item(i) for i in range(self.list.count()))
        return [it for it in cards if it.data(ROLE) is not None and it.data(ROLE + 5) == name]

    def _clicked(self, it) -> None:
        """A click on a heading selects its group."""
        if it.data(ROLE) is None:
            self.list.blockSignals(True)
            if not QApplication.keyboardModifiers() & Qt.KeyboardModifier.ControlModifier:
                self.list.clearSelection()
            for card in self._group(it.data(ROLE + 5)):
                card.setSelected(True)
            self.list.blockSignals(False)
            self.list.itemSelectionChanged.emit()

    def _take(self, pos) -> Load | None:
        it = self.list.itemAt(pos)
        if it is None:
            return None
        if it.data(ROLE) is None:
            whole = [c.data(ROLE) for c in self._group(it.data(ROLE + 5))]
            return Load(whole, True) if self.study.together else None
        chosen = [c.data(ROLE) for c in self._cards() if c.isSelected()]
        return Load(chosen if it.isSelected() else [it.data(ROLE)])

    def _cards(self) -> list[QListWidgetItem]:
        cards = (self.list.item(i) for i in range(self.list.count()))
        return [it for it in cards if it.data(ROLE) is not None]

    def _drop(self, load: Load, place: Place) -> None:
        self.arranged.emit(load.files, place.beside, place.after, not load.whole)

    def _find(self, pos, load: Load) -> Place | None:
        it = self.list.itemAt(pos)
        if it is None:  # beside the last card of a line, or below everything
            left = [c for c in self._cards() if self.list.visualItemRect(c).top() <= pos.y()]
            it = left[-1] if left else None
        if it is None:
            return None
        r, wide = self.list.visualItemRect(it), self.list.viewport().width()
        part = self._group(it.data(ROLE + 5))
        if load.whole:
            if part[0].data(ROLE) in load.files:
                return None
            first, last = self.list.visualItemRect(part[0]), self.list.visualItemRect(part[-1])
            top = first.top() - HEAD
            after = pos.y() > (top + last.bottom()) / 2
            y = last.bottom() if after else top
            return Place(part[-1 if after else 0].data(ROLE), after, QRect(4, y, wide - 8, 3))
        if it.data(ROLE) is None:
            it, after = part[0], False
            r = self.list.visualItemRect(it)
        else:
            after = pos.x() > r.center().x()
        beside = it.data(ROLE)
        if not self.study.together and any(
            self.study.owner(f) is not self.study.owner(beside) for f in load.files
        ):
            return None  # another day has another calibration
        return Place(
            beside, after, QRect(r.right() - 1 if after else r.left(), r.top() + 5, 3, r.height() - 10)
        )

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
        self.kinds.setVisible(0 < counts["open"] < len(files) or self.show_kind != "all")
        shown = [f for f in files if self.show_kind in ("all", kind(f))]
        chosen = {f.uid for f in selected} or {it.data(ROLE).uid for it in self.list.selectedItems()}
        at = self.list.verticalScrollBar().value()
        self.list.blockSignals(True)
        self.list.clear()
        self._todo = []
        skip, before = export.shared_start([f.name for f in shown]), ""
        sets, names = study.short_sets(), [overview.heading(study, f) for f in shown]
        for f, group in zip(shown, names, strict=True):
            if group != before:
                h = QListWidgetItem(self.list)
                h.setFlags(Qt.ItemFlag.ItemIsEnabled)
                h.setData(ROLE + 2, f"{group} ({names.count(group)})")
                h.setData(ROLE + 5, group)
                before = group
            it = QListWidgetItem(self.list)
            it.setData(ROLE, f)
            it.setData(ROLE + 5, group)
            it.setData(ROLE + 2, f.name[skip:])
            it.setData(ROLE + 4, sets[study.set_name(f)] if study.many and study.together else "")
            it.setData(ROLE + 3, "Kd")
            it.setData(ROLE + 6, study.fit_outdated(f))
            value = f"Kd {readable(f.fit.kd)}" if f.fit.kd else "not fitted"
            it.setData(Qt.ItemDataRole.AccessibleTextRole, f"{study.label(f)}, {value}")
            old = "\nOutdated: fit again" if study.fit_outdated(f) else ""
            it.setToolTip(study.label(f) + old)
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
            it.setSelected(it.data(ROLE) is not None and it.data(ROLE) in files)
        self.list.blockSignals(False)
        self.list.viewport().update()
