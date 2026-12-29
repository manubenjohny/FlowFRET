"""Kd or Ka of every construct on one plot, as dots with their ranges or as bars."""

from __future__ import annotations

from html import escape

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QEvent, QPointF, QRect, Qt, Signal
from PySide6.QtWidgets import QLabel, QMenu, QPushButton, QScrollArea, QToolTip, QVBoxLayout, QWidget

from ..core import overview
from ..core.export import short
from .arrange import Carry, Load, Place, menu_button
from .controls import FlowLayout, Segment, toggle
from .plots import ACCENT, GRAY, ink, pretty, surface
from .theme import color

ROW, LEAST = 26, 15  # height of a construct; the plot scrolls when there is less room
LONG = 25  # with more lines there are numbers above the plot, too


COPIES = (("With column names", True), ("Values only", False))


class Overview(QWidget):
    picked = Signal(list)  # a click on a construct
    opened = Signal(object)  # double click
    save_asked = Signal()
    send_asked = Signal()
    copy_asked = Signal(bool)  # with names
    arranged = Signal(list, object, bool, bool)  # files, where: beside this file, after it, join it

    def __init__(self, parent=None):
        super().__init__(parent)
        self.study, self.rows, self.chosen = None, [], set()
        self.what, self.bars, self.layout_key = "kd", False, overview.APART
        self.x = np.empty(0)  # where the rows are on the value axis
        self.y, self.heads, self.lines = np.empty(0), [], 0
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        bar = FlowLayout(gap=8)
        values = Segment((("kd", "Kd", ""), ("ka", "Ka", "Association constant, 1/Kd")), self._what)
        shapes = Segment((("dots", "Dots", ""), ("bars", "Bars", "")), self._shape)
        self.values, self.shapes = values.buttons, shapes.buttons
        self.values["kd"].setChecked(True)
        self.shapes["dots"].setChecked(True)
        self.log = toggle(
            "Log scale",
            "For dots, also with bars behind them. Other bars start at zero, which a log scale does not have",
        )
        self.log.setChecked(True)
        self.log.clicked.connect(lambda: self._draw())
        self.save = QPushButton("Save figure…")
        self.save.clicked.connect(self.save_asked)
        self.send = QPushButton("To Panelwise…")
        self.send.setToolTip("Opens a small window with the plot, and with its values as a bar graph "
                             "that Panelwise draws itself, to drag into Panelwise")  # fmt: skip
        self.send.clicked.connect(self.send_asked)
        self.copy_button = menu_button("Copy data", "A column for every group, to paste into Excel or Prism")
        copies = QMenu(self.copy_button)
        for text, named in COPIES:
            copies.addAction(text, lambda n=named: self.copy_asked.emit(n))
        self.copy_button.setMenu(copies)
        ways = (
            (overview.APART, "Rows", "A row with its name for every file"),
            (overview.COMPACT, "Compact", "One label per group, with its files close together"),
            (overview.LINE, "One line", "All files of a group on the same line. Bars end at their median"),
        )
        layouts = Segment(ways, self._arrange)
        self.layouts = layouts.buttons
        self.layouts[overview.APART].setChecked(True)
        self.group_button = menu_button("Group by", "What stands together, here and in the file list")
        self.sort_button = menu_button("Sort", "Order of groups and files. They can also be dragged")
        for w in (values, shapes, self.log, layouts, self.group_button, self.sort_button, self.save,
                  self.send, self.copy_button):  # fmt: skip
            bar.addWidget(w)
        lay.addLayout(bar)
        self.plot = pg.PlotWidget()
        self.plot.setMenuEnabled(False)
        self.plot.setMouseEnabled(False, False)
        self.plot.hideButtons()
        self.plot.plotItem.layout.setContentsMargins(4, 1, 30, 1)  # room for the last number
        self.plot.viewport().installEventFilter(self)
        self.plot.setMouseTracking(True)
        self.scroll = QScrollArea(widgetResizable=True)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.scroll.setWidget(self.plot)
        lay.addWidget(self.scroll, 1)
        self.carry = Carry(self.plot.viewport(), self.scroll, self._take, self._find, self._drop)
        self.old_note = QLabel("Grey: outdated, fit again", objectName="muted")
        lay.addWidget(self.old_note)
        self.empty = QLabel("Fit first: there is no Kd yet.", objectName="muted")
        self.empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.addWidget(self.empty, 1)

    @property
    def _log_fits(self) -> bool:
        """Bars of files start at zero. Those behind dots only show the median, which the dots do, too."""
        return self.line or not self.bars

    @property
    def log_on(self) -> bool:
        return self.log.isChecked() and self._log_fits

    @property
    def packed(self) -> str:
        """How the files of a group stand together; empty without groups."""
        return self.layout_key if any(r.group for r in self.rows) else overview.APART

    @property
    def line(self) -> bool:
        return self.packed == overview.LINE

    def _arrange(self, key: str) -> None:
        self.layout_key = key
        self._draw()

    def _what(self, key: str) -> None:
        self.what = key
        self.fill(self.study)

    def _shape(self, key: str) -> None:
        self.bars = key == "bars"
        self._draw()

    def fill(self, study) -> None:
        self.study = study
        self.rows = overview.values(study, study.constructs, self.what)
        if not any(r.file.fit.kd for r in self.rows):
            self.rows = []
        for key in (overview.COMPACT, overview.LINE):
            self.layouts[key].setEnabled(any(r.group for r in self.rows))
        self._draw()

    def choose(self, files) -> None:
        self.chosen = {f.uid for f in files}
        self._draw()

    def figure(self, font: str = ""):
        return overview.figure(self.rows, self.what, self.bars, self.log_on, self.packed, font)

    def _draw(self) -> None:
        rows, log = self.rows, self.log_on
        self.scroll.setVisible(bool(rows))
        self.save.setEnabled(bool(rows))
        self.send.setEnabled(bool(rows))
        self.copy_button.setEnabled(bool(rows))
        self.empty.setVisible(not rows)
        old = np.array([self.study.fit_outdated(r.file) for r in rows], bool)
        self.old_note.setVisible(bool(old.any()))
        self.log.setEnabled(self._log_fits)
        item = self.plot.plotItem
        item.clear()
        self.plot.setBackground(surface())
        if not rows:
            return
        scaled = np.log10 if log else np.asarray
        x0, x1 = overview.limits(rows, log)
        y, heads, lines = self.y, self.heads, self.lines = overview.places(rows, self.packed)
        half = overview.CLOSE / 2 if self.packed else 0.5
        chosen = np.array([r.file.uid in self.chosen for r in rows], bool)
        v, lo, hi = (np.array([getattr(r, k) for r in rows], float) for k in ("value", "lo", "hi"))
        limit = np.array([r.limit for r in rows], bool)
        for g in {r.group for r in rows}:  # on one line the group is marked when all of it is selected
            part = [i for i, r in enumerate(rows) if r.group == g]
            for k in {y[i] for i in part if chosen[i]} if not self.line or chosen[part].all() else ():
                item.addItem(pg.LinearRegionItem([k - half, k + half], "horizontal", movable=False,
                                                 brush=color("chosen"), pen=pg.mkPen(None)))  # fmt: skip
        v = np.where(limit, np.minimum(v, x1 if log else 0.985 * x1), v)
        self.x = np.where(np.isfinite(v), scaled(np.where(np.isfinite(v), v, 1)), scaled(x0))
        tint = np.where(old, GRAY, ACCENT)
        pale = pg.mkColor(ACCENT)
        pale.setAlpha(80)
        if self.bars and self.line:
            for at, middle, _ in overview.medians(rows, y).values():
                ends = {"x0": [float(scaled(x0))], "x1": [float(scaled(middle))]}
                item.addItem(pg.BarGraphItem(**ends, y=[at], height=0.62, pen=pg.mkPen(None), brush=pale))
        elif self.bars:
            fill = [pale if m else c for m, c in zip(limit, tint, strict=True)]
            item.addItem(pg.BarGraphItem(x0=np.zeros(len(v)), y=y, height=0.36 if self.packed else 0.66,
                                         width=np.nan_to_num(v), pen=pg.mkPen(None),
                                         brushes=fill))  # fmt: skip
        ranged = np.isfinite(lo)
        line_color = ink() if self.bars and not self.line else ACCENT
        ends = np.column_stack([scaled(np.maximum(lo[ranged], x0)), scaled(hi[ranged])]).ravel()
        item.addItem(pg.PlotCurveItem(ends, np.repeat(y[ranged], 2), connect="pairs",
                                      pen=pg.mkPen(line_color, width=2)))  # fmt: skip
        if self.line or not self.bars:
            dots = ~limit & np.isfinite(v)
            if self.line:  # dots may lie on each other; the selected ones have a dark edge
                pens = [pg.mkPen(ink(), width=2) if c else pg.mkPen(surface()) for c in chosen[dots]]
            else:
                pens = None
            item.addItem(pg.ScatterPlotItem(
                scaled(v[dots]), y[dots], size=10 if self.line else 7 if self.packed else 9,
                brush=[pg.mkBrush(c) for c in tint[dots]], pen=pens,
            ))  # fmt: skip
        away = "t2" if self.what == "kd" else "t3"  # a triangle to the open side
        item.addItem(
            pg.ScatterPlotItem(
                scaled(v[limit]),
                y[limit],
                symbol=away,
                size=8 if self.packed == overview.COMPACT else 11,
                brush=surface(),
                pen=[pg.mkPen(c, width=1.5) for c in tint[limit]],
            )
        )
        for k, text in () if self.line else overview.missing(rows, y, self.what, self.packed):
            t = pg.TextItem(text, color("muted"), anchor=(0, 0.5))
            t.setPos(float(scaled(x0)), k)
            item.addItem(t)
        for k, text in () if self.packed else heads:
            t = pg.TextItem(html=f"<b>{escape(short(text, 60))}</b>", color=ink(), anchor=(0, 0.5))
            t.setPos(float(scaled(x0)), k)
            item.addItem(t)
        for k in overview.label_limits(rows, self.packed):
            t = pg.TextItem(overview.limit_text(rows[k], self.what), ink(), anchor=(self.what == "kd", 0.5))
            t.setPos(float(scaled(v[k])), y[k])
            t.textItem.document().setDocumentMargin(9)  # clear of the triangle
            t.updateTextPos()
            item.addItem(t)
        bottom = item.getAxis("bottom")
        top = item.getAxis("top")  # the bottom of a long list is out of sight
        item.showAxis("top", lines > LONG)
        for axis in (bottom, top):
            axis.setLogMode(log)  # before the range, which it restricts
        item.vb.invertY(True)
        item.vb.setRange(xRange=(float(scaled(x0)), float(scaled(x1))), yRange=(-0.6, lines - 0.4), padding=0)
        names = [short(t, 44) for t in overview.labels(rows, y, heads, self.what, self.packed)]
        at = [k for k, _ in heads] if self.packed else y
        left = item.getAxis("left")
        left.setTicks([list(zip(at, names, strict=True))])
        left.setWidth(max(self.fontMetrics().horizontalAdvance(n) for n in names) + 16)
        left.setStyle(tickLength=0)
        left.setPen(color("line"))
        left.setTextPen(ink())
        for axis in (bottom, top):
            axis.enableAutoSIPrefix(False)
            axis.setStyle(hideOverlappingLabels=False)
            axis.setPen(color("edge"))
            axis.setTextPen(ink())
            axis.setTicks([self._ticks(x0, x1, log)])
        unit = "a.u." if self.what == "kd" else "1/a.u."
        bottom.setLabel(f"{pretty('Kd' if self.what == 'kd' else 'Ka')} ({unit}) with 95% range",
                        siPrefixEnableRanges=())  # fmt: skip
        self.plot.setMinimumHeight(int(lines * (LEAST + 3 * bool(self.packed)) + 60))
        self.plot.setMaximumHeight(int(max(lines, 3) * (ROW + 6 * bool(self.packed)) + 60))

    def _text(self, v: float) -> str:
        return overview.number(v, self.what)

    def _ticks(self, x0: float, x1: float, log: bool):
        if not log:
            step = 10 ** np.floor(np.log10(x1 / 3))
            step *= next(k for k in (1, 2, 5, 10) if x1 / (k * step) <= 7)
            return [(float(t), self._text(t) if t else "0") for t in np.arange(0, x1, step)]
        wide = np.log10(x1 / x0) > 2.2
        powers = range(int(np.floor(np.log10(x0))), int(np.ceil(np.log10(x1))) + 1)
        at = [m * 10.0**p for p in powers for m in ((1, 3) if wide else (1, 2, 5))]
        return [(float(np.log10(t)), self._text(t)) for t in at if x0 <= t <= x1]

    def _row(self, pos) -> overview.Value | None:
        k = self._nearest(pos)
        if self.line:  # the dot under the mouse
            if k is None or abs(self.y[k] - self._height(pos)) > 0.5:
                return None
            part = np.array(self._group(self.rows[k].group))
            away = np.abs([self._across(x, self.y[k]) - pos.x() for x in self.x[part]])
            return self.rows[part[np.argmin(away)]] if away.min() <= 9 else None
        half = overview.CLOSE / 2 if self.packed else 0.5
        return self.rows[k] if k is not None and abs(self.y[k] - self._height(pos)) <= half else None

    def _height(self, pos) -> float:
        return float(self.plot.plotItem.vb.mapSceneToView(self.plot.mapToScene(pos)).y())

    def _across(self, x: float, y: float) -> int:
        """Pixels from the left edge."""
        return self.plot.mapFromScene(self.plot.plotItem.vb.mapViewToScene(QPointF(x, y))).x()

    def _nearest(self, pos) -> int | None:
        return int(np.argmin(np.abs(self.y - self._height(pos)))) if self.rows else None

    def _group(self, name: str) -> list[int]:
        return [i for i, r in enumerate(self.rows) if r.group == name]

    def _head(self, pos) -> str | None:
        """Name of the group whose heading is at a position."""
        near = [t for k, t in self.heads if abs(k - self._height(pos)) <= 0.5]
        close = self.packed == overview.COMPACT
        return near[0] if near and not close and self._row(pos) is None else None

    def _take(self, pos) -> Load | None:
        """A heading moves its group, and so does any row of the compact plot."""
        r, head = self._row(pos), self._head(pos)
        if head is None and r is None:
            return None
        if head is not None or self.packed:
            whole = [self.rows[i].file for i in self._group(r.group if head is None else head)]
            return Load(whole, True) if self.study.together else None
        many = r.file.uid in self.chosen
        return Load([q.file for q in self.rows if q.file.uid in self.chosen] if many else [r.file])

    def _drop(self, load: Load, place: Place) -> None:
        self.arranged.emit(load.files, place.beside, place.after, not load.whole)

    def _find(self, pos, load: Load) -> Place | None:
        k = self._nearest(pos)
        if k is None:
            return None
        y, moving = self._height(pos), {f.uid for f in load.files}
        if load.whole:
            part = self._group(self.rows[k].group)
            if self.rows[k].file.uid in moving:
                return None
            after = bool(y > (self.y[part[0]] + self.y[part[-1]]) / 2)
            beside = part[-1] if after else part[0]
            edge = self.y[beside] + (0.5 if after else -0.5 if self.packed else -1.5)
        else:
            beside, after = k, bool(y > self.y[k])  # a NumPy bool in a signal ends the program
            if not self.study.together and any(
                self.study.owner(f) is not self.study.owner(self.rows[k].file) for f in load.files
            ):
                return None  # another day has another calibration
            edge = self.y[k] + (0.5 if after else -0.5)
        at = self.plot.mapFromScene(self.plot.plotItem.vb.mapViewToScene(QPointF(0, edge)))
        return Place(self.rows[beside].file, after, QRect(8, at.y() - 1, self.plot.width() - 16, 3))

    def describe_group(self, name: str) -> str:
        _, middle, n = overview.medians(self.rows, self.y).get(name, (0, 0, 0))
        what = "Kd" if self.what == "kd" else "Ka"
        return f"{name}\nMedian {what} of {n} file{'s' * (n != 1)}: {self._text(middle)}" if n else name

    def describe(self, r: overview.Value) -> str:
        name = "Kd" if self.what == "kd" else "Ka"
        file = self.study.label(r.file)
        if self.study.fit_outdated(r.file):
            file += "\nOutdated: fit again"
        if none := r.missing(self.what):
            return f"{file}\n{none[0].upper()}{none[1:]}"
        if r.limit:
            return f"{file}\n{name} {overview.limit_text(r, self.what)}"
        wide = f" ({self._text(r.lo) or 0} to {self._text(r.hi)})" if np.isfinite(r.lo) else ""
        return f"{file}\n{name} = {self._text(r.value)}{wide}"

    def eventFilter(self, _obj, ev) -> bool:
        kind = ev.type()
        left = (
            kind == QEvent.Type.MouseMove or getattr(ev, "button", lambda: 0)() == Qt.MouseButton.LeftButton
        )
        if left and kind in (QEvent.Type.MouseMove, QEvent.Type.MouseButtonRelease,
                             QEvent.Type.MouseButtonDblClick):  # fmt: skip
            pos = ev.position().toPoint()
            r = self._row(pos) if self.rows else None
            if kind == QEvent.Type.MouseMove:
                head = self._head(pos) if self.line and not r and self.rows else None
                text = self.describe(r) if r else self.describe_group(head) if head is not None else ""
                QToolTip.showText(ev.globalPosition().toPoint(), text, self.plot)
            elif kind == QEvent.Type.MouseButtonDblClick:
                if r:
                    self.opened.emit(r.file)
            elif r or self._head(pos) is not None:
                files = [r.file] if r else [self.rows[i].file for i in self._group(self._head(pos))]
                if ev.modifiers() & Qt.KeyboardModifier.ControlModifier:  # adds, or takes away again
                    now = {f.uid for f in files}
                    add = not now <= self.chosen
                    files = [
                        q.file for q in self.rows if (add if q.file.uid in now else q.file.uid in self.chosen)
                    ]
                self.picked.emit(files)
            return kind != QEvent.Type.MouseMove
        return kind == QEvent.Type.MouseButtonPress
