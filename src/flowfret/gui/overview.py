"""Kd or Ka of every construct on one plot, as dots with their ranges or as bars."""

from __future__ import annotations

from html import escape

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QEvent, Qt, Signal
from PySide6.QtWidgets import QLabel, QPushButton, QScrollArea, QToolTip, QVBoxLayout, QWidget

from ..core import overview
from ..core.export import short
from .controls import FlowLayout, Segment, toggle
from .plots import ACCENT, ink, pretty, surface
from .theme import color

ROW, LEAST = 26, 15  # height of a construct; the plot scrolls when there is less room


class Overview(QWidget):
    picked = Signal(list)  # a click on a construct
    opened = Signal(object)  # double click
    save_asked = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.study, self.rows, self.chosen = None, [], set()
        self.what, self.bars = "kd", False
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        bar = FlowLayout(gap=8)
        values = Segment((("kd", "Kd", ""), ("ka", "Ka", "Association constant, 1/Kd")), self._what)
        shapes = Segment((("dots", "Dots", ""), ("bars", "Bars", "")), self._shape)
        self.values, self.shapes = values.buttons, shapes.buttons
        self.values["kd"].setChecked(True)
        self.shapes["dots"].setChecked(True)
        self.log = toggle("Log scale", "For dots. Bars start at zero, which a log scale does not have")
        self.log.setChecked(True)
        self.log.clicked.connect(lambda: self._draw())
        self.save = QPushButton("Save figure…")
        self.save.clicked.connect(self.save_asked)
        for w in (values, shapes, self.log, self.save):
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
        self.empty = QLabel("Fit first: there is no Kd yet.", objectName="muted")
        self.empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.addWidget(self.empty, 1)

    @property
    def log_on(self) -> bool:
        return self.log.isChecked() and not self.bars

    def _what(self, key: str) -> None:
        self.what = key
        self.fill(self.study)

    def _shape(self, key: str) -> None:
        self.bars = key == "bars"
        self._draw()

    def fill(self, study) -> None:
        self.study = study
        self.rows = overview.values(study, study.constructs, self.what)
        self._draw()

    def choose(self, files) -> None:
        self.chosen = {f.uid for f in files}
        self._draw()

    def figure(self):
        return overview.figure(self.rows, self.what, self.bars, self.log_on)

    def _draw(self) -> None:
        rows, log = self.rows, self.log_on
        self.scroll.setVisible(bool(rows))
        self.save.setEnabled(bool(rows))
        self.empty.setVisible(not rows)
        self.log.setEnabled(not self.bars)
        item = self.plot.plotItem
        item.clear()
        self.plot.setBackground(surface())
        if not rows:
            return
        scaled = np.log10 if log else np.asarray
        x0, x1 = overview.limits(rows, log)
        y, heads, lines = overview.places(rows)
        v, lo, hi = (np.array([getattr(r, k) for r in rows], float) for k in ("value", "lo", "hi"))
        limit = np.array([r.limit for r in rows], bool)
        for k, r in zip(y, rows, strict=True):
            if r.file.uid in self.chosen:
                item.addItem(pg.LinearRegionItem([k - 0.5, k + 0.5], "horizontal", movable=False,
                                                 brush=color("chosen"), pen=pg.mkPen(None)))  # fmt: skip
        v = np.where(limit, np.minimum(v, x1 if log else 0.985 * x1), v)
        if self.bars:
            pale = pg.mkColor(ACCENT)
            pale.setAlpha(80)
            item.addItem(pg.BarGraphItem(x0=np.zeros(len(v)), y=y, height=0.66, width=v, pen=pg.mkPen(None),
                                         brushes=[pale if m else ACCENT for m in limit]))  # fmt: skip
        ranged = np.isfinite(lo)
        ends = np.column_stack([scaled(np.maximum(lo[ranged], x0)), scaled(hi[ranged])]).ravel()
        item.addItem(pg.PlotCurveItem(ends, np.repeat(y[ranged], 2), connect="pairs",
                                      pen=pg.mkPen(ink() if self.bars else ACCENT, width=2)))  # fmt: skip
        if not self.bars:
            item.addItem(pg.ScatterPlotItem(scaled(v[~limit]), y[~limit], size=9, brush=ACCENT, pen=None))
        away = "t2" if self.what == "kd" else "t3"  # a triangle to the open side
        item.addItem(
            pg.ScatterPlotItem(
                scaled(v[limit]),
                y[limit],
                symbol=away,
                size=11,
                brush=surface(),
                pen=pg.mkPen(ACCENT, width=1.5),
            )
        )
        for k, text in heads:
            t = pg.TextItem(html=f"<b>{escape(short(text, 60))}</b>", color=ink(), anchor=(0, 0.5))
            t.setPos(float(scaled(x0)), k)
            item.addItem(t)
        for k in np.flatnonzero(limit):
            t = pg.TextItem(overview.limit_text(rows[k], self.what), ink(), anchor=(self.what == "kd", 0.5))
            t.setPos(float(scaled(v[k])), y[k])
            t.textItem.document().setDocumentMargin(9)  # clear of the triangle
            t.updateTextPos()
            item.addItem(t)
        bottom = item.getAxis("bottom")
        bottom.setLogMode(log)  # before the range, which it restricts
        item.vb.invertY(True)
        item.vb.setRange(xRange=(float(scaled(x0)), float(scaled(x1))), yRange=(-0.6, lines - 0.4), padding=0)
        names = [short(r.name, 40) for r in rows]
        left = item.getAxis("left")
        left.setTicks([list(zip(y, names, strict=True))])
        left.setWidth(max(self.fontMetrics().horizontalAdvance(n) for n in names) + 16)
        left.setStyle(tickLength=0)
        left.setPen(color("line"))
        left.setTextPen(ink())
        bottom.enableAutoSIPrefix(False)
        bottom.setStyle(hideOverlappingLabels=False)
        bottom.setPen(color("edge"))
        bottom.setTextPen(ink())
        bottom.setTicks([self._ticks(x0, x1, log)])
        unit = "a.u." if self.what == "kd" else "1/a.u."
        bottom.setLabel(f"{pretty('Kd' if self.what == 'kd' else 'Ka')} ({unit}) with 95% range",
                        siPrefixEnableRanges=())  # fmt: skip
        self.plot.setMinimumHeight(lines * LEAST + 60)
        self.plot.setMaximumHeight(max(lines, 3) * ROW + 60)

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
        at = round(self.plot.plotItem.vb.mapSceneToView(self.plot.mapToScene(pos)).y())
        found = np.flatnonzero(overview.places(self.rows)[0] == at)
        return self.rows[found[0]] if found.size else None

    def describe(self, r: overview.Value) -> str:
        name = "Kd" if self.what == "kd" else "Ka"
        file = self.study.label(r.file)
        if r.limit:
            return f"{file}\n{name} {overview.limit_text(r, self.what)}"
        wide = f" ({self._text(r.lo) or 0} to {self._text(r.hi)})" if np.isfinite(r.lo) else ""
        return f"{file}\n{name} = {self._text(r.value)}{wide}"

    def eventFilter(self, _obj, ev) -> bool:
        kind = ev.type()
        if kind in (QEvent.Type.MouseMove, QEvent.Type.MouseButtonPress, QEvent.Type.MouseButtonDblClick):
            r = self._row(ev.position().toPoint()) if self.rows else None
            if kind == QEvent.Type.MouseMove:
                QToolTip.showText(ev.globalPosition().toPoint(), self.describe(r) if r else "", self.plot)
            elif r and kind == QEvent.Type.MouseButtonPress:
                self.picked.emit([r.file])
            elif r:
                self.opened.emit(r.file)
            return kind != QEvent.Type.MouseMove
        return False
