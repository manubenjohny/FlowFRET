"""Two windows: the calibration over time, and the planner of an experiment."""

from __future__ import annotations

from datetime import datetime

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QTableWidget,
    QVBoxLayout,
)  # fmt: skip

from ..core import planner
from ..core.experiment import Cancelled
from ..core.fitting import FitError
from . import theme
from .forms import NumberEdit, read_only
from .jobs import run_job
from .plots import ACCENT, GRAY, dark, ink, pretty, readable, surface

VALUES = (("g", "G"), ("f", "F"), ("rd1", "RD1"), ("ra1", "RA1"))
UNUSUAL = 0.15
DATES = ("%d-%b-%Y", "%d-%b-%y", "%Y-%m-%d", "%Y-%b-%d", "%d/%m/%Y")
COUNTS, BRIGHTER = (100, 300, 1000, 3000), (0.5, 1.0, 2.0)


def acquired(e) -> datetime | None:
    """First day on which the files of a data set were measured."""
    days = []
    for text in {f.events.info.get("date", "") for f in e.all_files() if f.events}:
        for form in DATES:
            try:
                days.append(datetime.strptime(text.strip().title(), form))
                break
            except ValueError:
                continue
    return min(days, default=None)


def history(study) -> list[tuple[str, dict[str, float]]]:
    """(name of the day, values) of the calibrated data sets, in the order of their dates."""
    ready = [(acquired(e), i, e) for i, e in enumerate(study.sets) if e.cal.ready()]
    ready.sort(key=lambda t: (t[0] is None, t[0] or datetime.min, t[1]))
    return [
        (f"{e.name}\n{d:%d %b %Y}" if d else e.name, {k: getattr(e.cal, k) for k, _ in VALUES})
        for d, _, e in ready
    ]


def unusual(days) -> list[str]:
    """Values more than 15% from the median of the days."""
    out = []
    for k, name in VALUES:
        v = np.array([values[k] for _, values in days])
        middle = float(np.median(v))
        for (day, _), x in zip(days, v, strict=True):
            if len(days) > 2 and middle and abs(x / middle - 1) > UNUSUAL:
                title = day.split("\n")[0]
                out.append(f"{title}: {name} is {100 * (x / middle - 1):+.0f}% from the median")
    return out


class CalibrationHistory(QDialog):
    """One small plot for each value; one point for each day."""

    def __init__(self, study, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Calibration over time")
        self.resize(900, 620)
        lay = QVBoxLayout(self)
        note = QLabel(pretty(
            "One point per data set, by date. Shaded: 15% around the median. To compare more days, "
            "use File > Add the data sets of a project."
        ))  # fmt: skip
        note.setWordWrap(True)
        note.setObjectName("muted")
        lay.addWidget(note)
        self.days = history(study)
        grid = QGridLayout()
        lay.addLayout(grid, 1)
        for i, (k, name) in enumerate(VALUES):
            grid.addWidget(self._plot(name, [v[k] for _, v in self.days]), i // 2, i % 2)
        odd = unusual(self.days)
        text = (
            "; ".join(odd)
            if odd
            else (
                "No value stands out." if len(self.days) > 2 else "At least three days are needed to judge."
            )
        )
        self.verdict = QLabel(pretty(text))
        self.verdict.setWordWrap(True)
        lay.addWidget(self.verdict)
        box = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        box.rejected.connect(self.reject)
        lay.addWidget(box)

    def _plot(self, name: str, values) -> pg.PlotWidget:
        p = pg.PlotWidget()
        p.setBackground(surface())
        p.plotItem.setMenuEnabled(False)
        p.plotItem.hideButtons()
        p.setMouseEnabled(x=False, y=False)
        p.plotItem.setTitle(f'<span style="color:{ink()}">{pretty(name)}</span>')
        for side in ("left", "bottom"):
            p.getAxis(side).setPen(GRAY)
            p.getAxis(side).setTextPen(ink())
            p.getAxis(side).enableAutoSIPrefix(False)
        x, v = np.arange(len(values)), np.array(values, float)
        if len(v):
            m = float(np.median(v))
            band = pg.LinearRegionItem([m * (1 - UNUSUAL), m * (1 + UNUSUAL)], "horizontal", movable=False,
                                       brush=pg.mkBrush(*((255,) * 3 if dark() else (0,) * 3), 18),
                                       pen=pg.mkPen(None))  # fmt: skip
            p.addItem(band)
            p.plot(x, v, pen=pg.mkPen(ACCENT, width=2))
            off = np.abs(v / m - 1) > UNUSUAL if m and len(v) > 2 else np.zeros(len(v), bool)
            for on, symbol, color in ((~off, "o", ACCENT), (off, "t", theme.quality_color("check").name())):
                dots = pg.ScatterPlotItem(
                    x[on],
                    v[on],
                    symbol=symbol,
                    size=11,
                    brush=color,
                    pen=pg.mkPen(surface(), width=2),
                    hoverable=True,
                    tip=lambda x, y, data: f"{self.days[int(x)][0]}\n{name} = {y:.4g}",
                )
                p.addItem(dots)
            p.setXRange(-0.5, max(len(v) - 0.5, 0.5))
            top = max(v.max(), m * (1 + UNUSUAL)) * 1.08
            p.setYRange(min(0.0, v.min()), top)
            step = max(1, len(v) // 6 + (len(v) % 6 > 0))
            p.getAxis("bottom").setTicks([[(int(i), self.days[i][0].split("\n")[-1]) for i in x[::step]]])
        return p


class PlannerDialog(QDialog):
    """How precisely Kd can be known, by the number and the brightness of the cells."""

    def __init__(self, study, file=None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Plan an experiment")
        self.resize(760, 560)
        self.study, self.results = study, []
        lay = QVBoxLayout(self)
        note = QLabel(pretty(
            "Typical error of Kd as a factor, from simulated experiments: with ×1.3, two of three end within "
            "1.3-fold of the true Kd. Differences between replicates are not included."
        ))  # fmt: skip
        note.setWordWrap(True)
        note.setObjectName("muted")
        lay.addWidget(note)
        fit = file.fit if file else None
        row = QHBoxLayout()
        self.kd, self.emax = NumberEdit(), NumberEdit()
        known = fit and fit.kd and not fit.undetected
        self.kd.show_value(fit.kd if known else 10_000)
        self.emax.show_value(round(fit.ed_max, 3) if known and 0 < fit.ed_max <= 1 else 0.4)
        for text, e in (("Expected Kd", self.kd), ("Emax", self.emax)):
            row.addWidget(QLabel(pretty(text)))
            e.setMaximumWidth(110)
            row.addWidget(e)
        row.addWidget(QLabel("Cells like those of"))
        self.source = QComboBox()
        self.source.addItem("typical values", None)
        for f in study.constructs:
            if f.events and f.fit.kd and study.ready(f):
                self.source.addItem(study.label(f), f)
        self.source.setCurrentIndex(max(self.source.findData(file), 0) if file else 0)
        self.source.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        row.addWidget(self.source, 1)
        self.go = QPushButton("Calculate")
        self.go.clicked.connect(self.calculate)
        row.addWidget(self.go)
        lay.addLayout(row)
        self.tables = {}
        for key, text in (("held", "Plateaus held at the right values, for example a shared plateau"),
                          ("free", "Kd and plateaus fitted together")):  # fmt: skip
            head = QLabel(text)
            head.setObjectName("heading")
            lay.addWidget(head)
            t = self.tables[key] = QTableWidget(len(BRIGHTER), len(COUNTS) + 1)
            t.setHorizontalHeaderLabels(["Expression", *(f"{n:,} cells" for n in COUNTS)])
            t.verticalHeader().hide()
            t.setSelectionMode(QTableWidget.SelectionMode.NoSelection)
            t.setColumnWidth(0, 140)
            lay.addWidget(t, 1)
        self.verdict = QLabel()
        self.verdict.setWordWrap(True)
        lay.addWidget(self.verdict)
        box = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        box.rejected.connect(self.reject)
        lay.addWidget(box)

    def calculate(self) -> None:
        kd, emax, f = self.kd.value(), self.emax.value(), self.source.currentData()
        if not (kd > 0 and 0 < emax <= 1):
            self.verdict.setText(pretty("Kd must be above 0, and Emax above 0 and at most 1."))
            return
        o = self.study.settings.fit

        def work(progress):
            noise = planner.typical_noise()
            if f is not None:
                noise = planner.noise_of(self.study.cells(f, limit=o.max_cells), f.fit, f.name)
            return planner.plan(noise, kd, emax, COUNTS, BRIGHTER, o, progress=progress)

        try:
            self.results = run_job(self, "Simulating experiments", work)
        except Cancelled:
            return
        except FitError as e:
            self.verdict.setText(f"{str(e)[0].upper()}{str(e)[1:]}.")
            return
        self._show(kd)

    def _show(self, kd: float) -> None:
        for key, t in self.tables.items():
            for r, b in enumerate(BRIGHTER):
                t.setItem(r, 0, read_only("as now" if b == 1 else f"{b:g} times as bright"))
                for c in range(len(COUNTS)):
                    v = getattr(self.results[r * len(COUNTS) + c], key)
                    grade = "good" if v < 1.3 else "check" if v < 2 else "unreliable"
                    it = read_only(f"×{v:.2f}" if v < 10 else "no Kd")
                    it.setForeground(QColor(theme.quality_color(grade)))
                    it.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                    t.setItem(r, c + 1, it)
        now = [p for p in self.results if p.brighter == 1]
        enough = next((p for p in now if p.held < 1.3), None)
        reach = now[0].reached
        text = f"The brightest cells would have about {100 * reach:.0f}% of the partner bound. "
        text += (f"With the expression as now, {enough.cells:,} cells with both proteins give 1.3-fold "
                 "with held plateaus. " if enough
                 else "With the expression as now, more cells alone do not give 1.3-fold. ")  # fmt: skip
        if min(p.free for p in now) > 1.3:
            text += (f"Fitting the plateau as well needs brighter cells, beyond Kd ({readable(kd)}), "
                     "rather than more of them; otherwise use a shared plateau.")  # fmt: skip
        self.verdict.setText(pretty(text))
