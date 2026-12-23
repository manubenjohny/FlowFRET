"""Plots of large event clouds.

Events are counted per pixel and drawn as one picture (core.render), again after
each zoom. Drawing time therefore stays about the same for a thousand cells or
for many millions.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from html import escape

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QPalette, QTextDocument
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QHeaderView,
    QLineEdit,
    QMessageBox,
    QToolButton,
    QWidget,
)  # fmt: skip

from ..core import render
from ..core.export import short
from ..core.settings import PlotSettings
from .theme import color

SERIES = {
    False: ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"),
    True: ("#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"),
}
FIT = "#dc3c3d"
GATE = "#f47230"
GRAY = "#9c9c9c"
ACCENT = "#1f6cb8"


def dark() -> bool:
    return QApplication.palette().color(QPalette.ColorRole.Base).lightness() < 128


def ink() -> str:
    return color("text")


def surface() -> str:
    return color("surface")


def series(n: int) -> list[str]:
    """Colours for n files: one file is plain ink; beyond eight the hues repeat."""
    if n == 1:
        return [ink()]
    hues = SERIES[dark()]
    return [hues[i % len(hues)] for i in range(n)]


def ramp(n: int) -> list[str]:
    """One hue from light to dark for values with an order, such as times."""
    hues = render.BLUES[::-1] if dark() else render.BLUES
    return [hues[round(i * (len(hues) - 1) / max(n - 1, 1))] for i in range(n)]


@dataclass
class Cloud:
    x: np.ndarray
    y: np.ndarray
    color: str
    name: str = ""
    top: bool = False  # picked cells: drawn above the others instead of mixed with them


class CloudPlot(pg.PlotWidget):
    """Scatter plot for event clouds with polygon picking and fixed limits."""

    hovered = Signal(str)
    limits_changed = Signal()

    def __init__(self, xlabel: str, ylabel: str, parent=None):
        super().__init__(parent, axisItems={k: Axis(k) for k in ("bottom", "left")})
        self.clouds: list[Cloud] = []
        self.look = PlotSettings()
        self._counted: tuple | None = None  # events per pixel of the present view
        self._outlines: list = []
        self.log_x = False
        self.locked: list = [None, None]  # x and y limits set by the user
        self.home = ((0.0, 1.0), (0.0, 1.0))
        self._extras: list = []
        self._pick: list[tuple[float, float]] | None = None
        self._picked: Callable | None = None
        self.image = pg.ImageItem(axisOrder="row-major")
        self.image.setZValue(-10)
        self.plotItem.addItem(self.image, ignoreBounds=True)
        self._trace = pg.PlotDataItem(pen=pg.mkPen(GATE, width=2), symbol="o", symbolSize=7,
                                      symbolBrush=GATE, symbolPen=None)  # fmt: skip
        self._trace.setZValue(50)
        self.plotItem.addItem(self._trace, ignoreBounds=True)
        self.names = (xlabel, ylabel)
        self.setMinimumSize(160, 105)
        self.setMouseTracking(True)
        self.plotItem.hideButtons()
        self.plotItem.layout.setContentsMargins(2, 8, 10, 2)  # room for the last tick label
        self.plotItem.setMenuEnabled(False)
        self.legend = self.plotItem.addLegend(offset=(-8, 8), labelTextSize="8pt")
        self._timer = QTimer(self, singleShot=True, interval=25)
        self._timer.timeout.connect(self.render_clouds)
        self.plotItem.vb.sigRangeChanged.connect(lambda *_: self._timer.start())
        self.plotItem.vb.sigResized.connect(lambda *_: self._timer.start())
        self.plotItem.getAxis("left").setWidth(62)
        self._limit_edits = [LimitEdit(self, side, end) for side in (0, 1) for end in (0, 1)]
        self.auto_button = QToolButton(self, text="Auto")
        self.auto_button.setToolTip("Back to automatic limits")
        self.auto_button.clicked.connect(lambda: self.lock(None, None))
        self.keep_button = QToolButton(self, text="Keep")
        self.keep_button.setToolTip("Use this view for the other files too")
        self.keep_button.clicked.connect(lambda: self.lock(*self.view()))
        for b in (self.auto_button, self.keep_button):
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            b.hide()
        self.plotItem.vb.sigRangeChanged.connect(lambda *_: self._place_limits())
        self.plotItem.vb.sigResized.connect(lambda *_: self._place_limits())
        self.theme()

    def theme(self) -> None:
        self.setBackground(surface())
        for w in (*self._limit_edits, self.auto_button, self.keep_button):
            w.setStyleSheet(
                f"QLineEdit {{ background: {surface()}; color: {ink()}; border: 1px solid transparent;"
                " padding: 0 1px; }"
                f"QToolButton {{ background: {surface()}; color: {ink()}; border: 1px solid {color('edge')};"
                " padding: 1px 6px; }"
                f"QLineEdit:hover, QLineEdit:focus, QToolButton:hover {{ border-color: {ACCENT}; }}"
            )
        for side, text in zip(("bottom", "left"), self.names, strict=True):
            ax = self.plotItem.getAxis(side)
            ax.setPen(GRAY)
            ax.setTextPen(ink())
            ax.enableAutoSIPrefix(False)
            ax.setLabel(axis_title(text), siPrefixEnableRanges=())  # never rescale the tick labels
        self.legend.setLabelTextColor(ink())

    # --- content -----------------------------------------------------------
    def set_look(self, look: PlotSettings) -> None:
        """Draw the same cells in another way."""
        self.look = look
        self._timer.start()

    def set_clouds(self, clouds: Sequence[Cloud], look: PlotSettings | None = None):
        self.clouds, self.look, self._counted = list(clouds), look or PlotSettings(), None
        self.clear_extras()
        named = [c for c in self.clouds if c.name]
        if 1 < len(named) <= 8:  # more would cover the plot, and hues repeat
            for c in named:
                swatch = pg.ScatterPlotItem(size=9, brush=c.color, pen=None)
                self.legend.addItem(swatch, escape(short(c.name, 48)))
        self._timer.start()

    def clear_extras(self) -> None:
        for item in self._extras:
            self.plotItem.removeItem(item)
        self._extras.clear()
        self.legend.clear()

    def _x(self, x):
        with np.errstate(all="ignore"):
            return np.log10(x) if self.log_x else x

    def add_line(self, x, y, color=FIT, width=2, dash=False):
        style = Qt.PenStyle.DashLine if dash else Qt.PenStyle.SolidLine
        x, y = self._x(np.asarray(x, float)), np.asarray(y, float)
        ok = np.isfinite(x) & np.isfinite(y)
        item = pg.PlotCurveItem(x[ok], y[ok], pen=pg.mkPen(color, width=width, style=style),
                                antialias=True)  # fmt: skip
        return self.add_item(item)

    def add_band(self, x, low, high, color=FIT):
        """The area between two curves."""
        x = self._x(np.asarray(x, float))
        ok = np.isfinite(x) & np.isfinite(low) & np.isfinite(high)
        edges = [pg.PlotCurveItem(x[ok], np.asarray(y, float)[ok]) for y in (low, high)]
        shade = QColor(color)
        shade.setAlpha(80)
        return self.add_item(pg.FillBetweenItem(*edges, brush=shade))

    def add_points(self, x, y, color="#ffffff", size=10):
        item = pg.ScatterPlotItem(
            self._x(np.atleast_1d(np.asarray(x, float))), np.atleast_1d(y),
            size=size, brush=color, pen=pg.mkPen(ink(), width=1.5),
        )  # fmt: skip
        return self.add_item(item)

    def add_polygon(self, poly, color=GATE, width=2):
        if poly is not None:
            p = np.vstack([poly, poly[:1]])
            self.add_line(p[:, 0], p[:, 1], color, width)

    def add_item(self, item):
        self.plotItem.addItem(item, ignoreBounds=True)
        self._extras.append(item)
        return item

    # --- axes --------------------------------------------------------------
    def set_home(self, xlim, ylim) -> None:
        """Default view, used unless the user fixed the limits."""
        if all(np.isfinite([*xlim, *ylim])) and xlim[1] > xlim[0] and ylim[1] > ylim[0]:
            self.home = (tuple(xlim), tuple(ylim))
        self.reset_view()

    def reset_view(self) -> None:
        xlim, ylim = (fixed or auto for fixed, auto in zip(self.locked, self.home, strict=True))
        if self.log_x:
            top = np.log10(max(xlim[1], 1e-6))
            xlim = (np.log10(xlim[0]) if xlim[0] > 0 else top - 4, top)
        self.plotItem.vb.setRange(xRange=xlim, yRange=ylim, padding=0)
        self._place_limits()

    def set_log_x(self, on: bool) -> None:
        if on != self.log_x:
            self.log_x = on
            self.plotItem.getAxis("bottom").setLogMode(on)
            self.reset_view()

    def view(self) -> tuple[tuple[float, float], tuple[float, float]]:
        (x0, x1), (y0, y1) = self.plotItem.vb.viewRange()
        if self.log_x:
            x0, x1 = 10**x0, 10**x1
        return (x0, x1), (y0, y1)

    def lock(self, xlim, ylim) -> None:
        """Keep limits for every file shown from now on; None is automatic."""
        self.locked = [None if v is None else tuple(v) for v in (xlim, ylim)]
        self.reset_view()
        self.limits_changed.emit()

    def ask_limits(self) -> None:
        d = QDialog(self)
        d.setWindowTitle("Axis limits")
        form = QFormLayout(d)
        edits = [QLineEdit(f"{v:.6g}") for lim in self.view() for v in lim]
        for name, e in zip(("X from", "X to", "Y from", "Y to"), edits, strict=True):
            form.addRow(name, e)
        box = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        box.accepted.connect(d.accept)
        box.rejected.connect(d.reject)
        form.addRow(box)
        if d.exec():
            try:
                x0, x1, y0, y1 = (float(e.text()) for e in edits)
            except ValueError:
                x0 = x1 = y0 = y1 = 0.0
            if x1 > x0 and y1 > y0:
                self.lock((x0, x1), (y0, y1))
            else:
                QMessageBox.warning(self, "Axis limits", "Enter numbers, the smaller one first.")

    def contextMenuEvent(self, ev) -> None:
        if self._pick is not None:
            return
        from PySide6.QtWidgets import QMenu

        m = QMenu(self)
        m.addAction("Reset view", self.reset_view)
        m.addAction("Set limits…", self.ask_limits)
        m.addAction("Keep the current limits", lambda: self.lock(*self.view()))
        if any(self.locked):
            m.addAction("Automatic limits", lambda: self.lock(None, None))
        m.addSeparator()
        m.addAction("Copy picture", self._copy)
        m.exec(ev.globalPos())

    def _copy(self) -> None:
        for b in (self.auto_button, self.keep_button):
            b.hide()
        QApplication.clipboard().setPixmap(self.grab())
        self._place_limits()

    # --- limits typed on the plot --------------------------------------------
    def set_limit(self, side: int, end: int, value: float) -> bool:
        """Set one end of the x (0) or y (1) axis; False if it does not fit the other end."""
        now = list(self.view()[side])
        now[end] = value
        if not now[0] < now[1] or (side == 0 and self.log_x and not now[0] > 0):
            return False
        self.locked[side] = tuple(now)
        other = 1 - side
        if self.locked[other] is None and self._moved()[other]:
            self.locked[other] = self.view()[other]  # a zoom of the other axis stays as it is
        self.reset_view()
        self.limits_changed.emit()
        return True

    def _moved(self) -> list[bool]:
        """Whether x and y differ from the automatic limits."""
        out = []
        for side, (now, auto) in enumerate(zip(self.view(), self.home, strict=True)):
            if side == 0 and self.log_x:
                now = np.log10(now)
                top = np.log10(max(auto[1], 1e-6))
                auto = (np.log10(auto[0]) if auto[0] > 0 else top - 4, top)
            out.append(not np.allclose(now, auto, rtol=0, atol=2e-3 * abs(auto[1] - auto[0])))
        return out

    def _place_limits(self) -> None:
        """Put the four limits at the ends of the axes, and the buttons in the corner."""
        r = self.mapFromScene(self.plotItem.vb.sceneBoundingRect()).boundingRect()
        for e, v in zip(self._limit_edits, (v for lim in self.view() for v in lim), strict=True):
            e.show_value(v)
            w, h = e.sizeHint_()
            if e.side == 0:
                e.setGeometry(r.right() - w + 8 if e.end else r.left() - w // 2, r.bottom() + 2, w, h)
            else:
                e.setGeometry(r.left() - w - 5, r.top() - h // 2 if e.end else r.bottom() - h // 2, w, h)
        fixed, moved = any(self.locked), any(self._moved())
        self.auto_button.setVisible((fixed or moved) and bool(self.clouds))
        self.keep_button.setVisible(moved and not fixed and bool(self.clouds))
        x = r.left() + 6
        for b in (self.auto_button, self.keep_button):
            if not b.isHidden():
                b.adjustSize()
                b.move(x, r.top() + 4)
                x += b.width() + 4

    # --- drawing -----------------------------------------------------------
    def render_clouds(self) -> None:
        vb = self.plotItem.vb
        xlim, ylim = vb.viewRange()
        scale = self.devicePixelRatioF()
        w, h = int(vb.width() * scale), int(vb.height() * scale)
        if w < 4 or h < 4 or not self.clouds:
            self.image.clear()
            self._draw_contours([], xlim, ylim)
            return
        view = (*xlim, *ylim, w, h, self.log_x)
        if self._counted is None or self._counted[0] != view:
            counts = [render.count_pixels(self._x(c.x), c.y, xlim, ylim, w, h) for c in self.clouds]
            self._counted = (view, counts)
        counts = self._counted[1]
        colors = [QColor(c.color).getRgb()[:3] for c in self.clouds]
        picture = None
        for top in (False, True):
            layer = [i for i, c in enumerate(self.clouds) if c.top == top]
            if layer:
                look = replace(self.look, opacity=max(self.look.opacity, 0.6)) if top else self.look
                new = render.paint([counts[i] for i in layer], [colors[i] for i in layer], look, scale)
                picture = new if picture is None else render.over(new, picture)
        self.image.setImage(picture, autoLevels=False, levels=None)
        self.image.setRect(QRectF(xlim[0], ylim[0], xlim[1] - xlim[0], ylim[1] - ylim[0]))
        self._draw_contours(counts, xlim, ylim)

    def _draw_contours(self, counts, xlim, ylim) -> None:
        for item in self._outlines:
            self.plotItem.removeItem(item)
        self._outlines.clear()
        several = len(counts) > 1
        if not (self.look.lines or (several and self.look.style == "contours")):
            return
        for c, cloud in zip(counts, self.clouds, strict=True):
            lines = render.contour_lines(c, xlim, ylim, self.look.norm_x)
            if not lines:
                continue
            xy = np.concatenate(lines)
            joined = np.ones(len(xy), bool)
            joined[np.cumsum([len(a) for a in lines]) - 1] = False  # lift the pen between lines
            pen = pg.mkPen(cloud.color if several else ink(), width=1.3)
            item = pg.PlotCurveItem(xy[:, 0], xy[:, 1], connect=joined, pen=pen, antialias=True)
            item.setZValue(-5)
            self.plotItem.addItem(item, ignoreBounds=True)
            self._outlines.append(item)

    # --- picking a polygon ---------------------------------------------------
    def pick_polygon(self, done: Callable[[np.ndarray | None], None]) -> None:
        """Click corners; double click or Enter closes, Esc cancels, Backspace undoes."""
        self._pick, self._picked = [], done
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.setFocus()

    @property
    def picking(self) -> bool:
        return self._pick is not None

    def cancel_pick(self) -> None:
        if self._pick is not None:
            self._finish(None)

    def _finish(self, poly) -> None:
        done, self._pick, self._picked = self._picked, None, None
        self._trace.setData([], [])
        self.unsetCursor()
        if poly is not None and len(poly) < 3:
            poly = None
        done(None if poly is None else np.array(poly, float))

    def _position(self, ev) -> tuple[float, float]:
        p = self.plotItem.vb.mapSceneToView(self.mapToScene(ev.position().toPoint()))
        return p.x(), p.y()

    def _data(self, p):
        return (10 ** p[0], p[1]) if self.log_x else p

    def mousePressEvent(self, ev) -> None:
        if self._pick is None:
            super().mousePressEvent(ev)
        elif ev.button() == Qt.MouseButton.LeftButton:
            self._pick.append(self._position(ev))
            self._draw_trace()
        elif ev.button() == Qt.MouseButton.RightButton:
            self._finish([self._data(p) for p in self._pick])

    def mouseReleaseEvent(self, ev) -> None:
        if self._pick is None:
            super().mouseReleaseEvent(ev)

    def mouseDoubleClickEvent(self, ev) -> None:
        if self._pick is not None:
            self._finish([self._data(p) for p in self._pick])
        else:
            self.reset_view()

    def mouseMoveEvent(self, ev) -> None:
        pos = self._position(ev)
        x, y = self._data(pos)
        a, b = map(pretty, self.names)
        self.hovered.emit(f"{a} = {readable(x)} &nbsp; {b} = {readable(y)}")
        if self._pick is None:
            super().mouseMoveEvent(ev)
        elif self._pick:
            self._draw_trace(pos)

    def leaveEvent(self, ev) -> None:
        self.hovered.emit("")
        super().leaveEvent(ev)

    def keyPressEvent(self, ev) -> None:
        if self._pick is None:
            super().keyPressEvent(ev)
        elif ev.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self._finish([self._data(p) for p in self._pick])
        elif ev.key() == Qt.Key.Key_Escape:
            self._finish(None)
        elif ev.key() == Qt.Key.Key_Backspace and self._pick:
            self._pick.pop()
            self._draw_trace()

    def _draw_trace(self, cursor=None) -> None:
        pts = [*self._pick, *([cursor] if cursor else [])]
        self._trace.setData(*np.array([*pts, pts[0]]).T if pts else ([], []))


SYMBOLS = {
    "E_A": ("E", "A"), "E_D": ("E", "D"), "EAmax": ("E", "A,max"), "EDmax": ("E", "D,max"),
    "Dfree": ("D", "free"), "Afree": ("A", "free"), "ND": ("N", "D"), "NA": ("N", "A"),
    "Kd": ("K", "d"), "Ka": ("K", "a"), "RA1": ("R", "A1"), "RD1": ("R", "D1"), "RD2": ("R", "D2"),
    "nD": ("n", "D"), "nA": ("n", "A"),
}  # fmt: skip


def pretty(text: str) -> str:
    """Text with proper symbols, as HTML: E_A and Dfree get their subscripts."""
    text = text.replace("nD_nA", "nD/nA")
    words = "|".join(sorted(SYMBOLS, key=len, reverse=True))
    return re.sub(
        rf"(?<![A-Za-z0-9])({words})(?![A-Za-z0-9])",
        lambda m: "<i>{}</i><sub>{}</sub>".format(*SYMBOLS[m[1]]),
        text,
    )


def axis_title(name: str) -> str:
    """Intensities are in arbitrary units; efficiencies and ratios have none."""
    return pretty(name) + ("" if name.startswith("E_") or "/" in name else " (a.u.)")


def parse_number(text: str) -> float:
    """Numbers as people type them: 120k, 1.5M, 120,000, 0,5 or 1.2e5."""
    t = text.strip().replace(" ", "").replace("\u2212", "-")
    factor = {"k": 1e3, "m": 1e6}.get(t[-1:].lower(), 1.0)
    t = t[:-1] if factor > 1 else t
    if re.fullmatch(r"-?[1-9]\d{0,2}(,\d{3})+(\.\d*)?", t):
        t = t.replace(",", "")
    v = float(t.replace(",", ".")) * factor
    if not np.isfinite(v):
        raise ValueError(text)
    return v


def compact(v: float) -> str:
    """A limit in few characters: 120k, 0.8."""
    if abs(v) >= 1e6:
        return f"{v / 1e6:.4g}M"
    if abs(v) >= 1e4:
        return f"{v / 1e3:.4g}k"
    return f"{v:.0f}" if abs(v) >= 1e3 else f"{0 if abs(v) < 1e-9 else v:.3g}"


class LimitEdit(QLineEdit):
    """The number at one end of an axis. Click it, type another and press Enter."""

    def __init__(self, plot: CloudPlot, side: int, end: int):
        super().__init__(plot)
        self.plot, self.side, self.end = plot, side, end
        self.setAlignment(
            Qt.AlignmentFlag.AlignRight if side else
            Qt.AlignmentFlag.AlignRight if end else Qt.AlignmentFlag.AlignHCenter
        )  # fmt: skip
        self.setToolTip("Click to type a limit, for example 50k. Enter applies it, Esc cancels.")
        self.setAccessibleName(f"{'Highest' if end else 'Lowest'} {'Y' if side else 'X'}")
        self.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self.editingFinished.connect(self._apply)

    def show_value(self, v: float) -> None:
        if not self.isModified() and self.text() != compact(v):
            self.setText(compact(v))

    def sizeHint_(self) -> tuple[int, int]:
        m = self.fontMetrics()
        return max(m.horizontalAdvance(self.text()) + 12, 34), m.height() + 3

    def mousePressEvent(self, ev) -> None:
        fresh = not self.hasFocus()
        super().mousePressEvent(ev)
        if fresh:
            self.selectAll()

    def keyPressEvent(self, ev) -> None:
        if ev.key() == Qt.Key.Key_Escape:
            self.setModified(False)
            self.plot._place_limits()
            self.clearFocus()
            return
        super().keyPressEvent(ev)
        if ev.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.clearFocus()
            ev.accept()  # a dialog must not close

    def _apply(self) -> None:
        if not self.isModified():
            return
        self.setModified(False)
        try:
            ok = self.plot.set_limit(self.side, self.end, parse_number(self.text()))
        except ValueError:
            ok = False
        if not ok:
            self.plot.hovered.emit("That limit does not fit the other end of the axis.")
            self.plot._place_limits()


def readable(v: float) -> str:
    """A number as people write it: 7,997 rather than 8e+03."""
    return f"{v:,.0f}" if 1000 <= abs(v) < 1e7 else f"{v:.4g}"


def range_text(fit) -> str:
    """The 95% range of Kd as 3,762–4,202; empty if there is none."""
    lo, hi = fit.kd_range
    return f"{readable(lo)}–{readable(hi)}" if hi == hi else ""


class Axis(pg.AxisItem):
    """Tick labels such as 20k. Those next to a limit are left out: it has a number of its own."""

    def __init__(self, orientation: str):
        super().__init__(orientation)
        self.setStyle(maxTextLevel=0)  # numbers at the main ticks only

    def tickSpacing(self, lo, hi, size):
        if self.logMode or not hi > lo:
            return super().tickSpacing(lo, hi, size)
        least = (hi - lo) * (62 if self.orientation == "bottom" else 34) / max(size, 1)
        unit = 10.0 ** np.floor(np.log10(least))
        lead = next(k for k in (1, 2, 5, 10) if k * unit >= least * 0.999)
        return [(lead * unit, 0), (lead * unit / (4 if lead == 2 else 5), 0)]

    def tickStrings(self, values, scale, spacing):
        if self.logMode or not values or max(abs(v) for v in values) < 10_000:
            texts = super().tickStrings(values, scale, spacing)
        else:
            texts = [f"{v / 1000:g}k" if v else "0" for v in values]
        across = self.orientation == "bottom"
        length = self.width() if across else self.height()
        lo, hi = self.range
        near = (52 if across else 17) / max(length, 1) * (hi - lo)
        return [t if lo + near < v < hi - near else "" for t, v in zip(texts, values, strict=True)]


def robust_limits(arrays: Sequence[np.ndarray], start: float = 0.0) -> tuple[float, float]:
    """Axis range from the data: down to the lowest event, up to the 99.9th percentile."""
    lo, hi = start, start
    for a in arrays:
        a = a[:: max(1, a.size // 200_000)]
        a = a[np.isfinite(a)]
        if a.size:
            lo, hi = min(lo, float(a.min())), max(hi, float(np.percentile(a, 99.9)))
    return round_limits(lo, hi)


def round_limits(lo: float, hi: float) -> tuple[float, float]:
    return -_round_up(-lo), _round_up(hi)


def _round_up(v: float) -> float:
    """To the next number with two digits, such as 160,000."""
    if not v > 0:
        return v
    unit = 10.0 ** (np.floor(np.log10(v)) - 1)
    return float(np.ceil(v / unit) * unit)


class SymbolHeader(QHeaderView):
    """Table header that can show subscripts."""

    def __init__(self, parent=None, right: bool = False):
        """``right``: titles after the first stand above right-aligned numbers."""
        super().__init__(Qt.Orientation.Horizontal, parent)
        self.right = right
        self.setSectionsClickable(True)
        self.setDefaultAlignment(Qt.AlignmentFlag.AlignCenter)

    def _document(self, i: int) -> QTextDocument:
        doc = QTextDocument()
        doc.setDefaultFont(self.font())
        doc.setDocumentMargin(0)
        name = str(self.model().headerData(i, self.orientation()) or "")
        name = name.replace("_lo", " low").replace("_hi", " high").replace("Data_set", "Data set")
        doc.setHtml(f'<span style="color:{color("muted")}">{pretty(name)}</span>')
        return doc

    def paintSection(self, painter, rect, i: int) -> None:
        painter.fillRect(rect, QColor(surface()))
        painter.setPen(QColor(color("line")))
        painter.drawLine(rect.bottomLeft(), rect.bottomRight())
        doc = self._document(i)
        painter.save()
        room = rect.width() - doc.idealWidth()
        painter.translate(rect.x() + (8 if not i else room - 3 if self.right else room / 2),
                          rect.y() + (rect.height() - doc.size().height()) / 2)  # fmt: skip
        doc.drawContents(painter)
        painter.restore()

    def sectionSizeFromContents(self, i: int) -> QSize:
        doc = self._document(i)
        return QSize(int(doc.idealWidth()) + 18, int(doc.size().height()) + 10)


class PlotGroup(QWidget):
    """Plots of equal size in a row or a column, kept within readable proportions."""

    GAP = 8

    def __init__(self, plots: Sequence[CloudPlot], tallest: float, widest: float, parent=None):
        super().__init__(parent)
        self.plots, self.tallest, self.widest = list(plots), tallest, widest  # limits of height / width
        self.vertical = False
        for p in self.plots:
            p.setParent(self)
        self.set_vertical(False)

    def set_vertical(self, on: bool) -> None:
        self.vertical = on
        n, small = len(self.plots), self.plots[0].minimumSize()
        across = (small.width() + self.GAP) * n - self.GAP
        down = (small.height() + self.GAP) * n - self.GAP
        self.setMinimumSize(small.width() if on else across, down if on else small.height())
        self._place()

    def resizeEvent(self, ev) -> None:
        super().resizeEvent(ev)
        self._place()

    def _place(self) -> None:
        n = len(self.plots)
        w, h = self.width(), self.height()
        if self.vertical:
            h = (h - self.GAP * (n - 1)) / n
        else:
            w = (w - self.GAP * (n - 1)) / n
        w, h = min(w, h / self.widest), min(h, w * self.tallest)
        for i, p in enumerate(self.plots):
            x, y = (0, i * (h + self.GAP)) if self.vertical else (i * (w + self.GAP), 0)
            p.setGeometry(int(x), int(y), int(w), int(h))
