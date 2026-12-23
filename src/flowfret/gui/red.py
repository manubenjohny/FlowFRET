"""The red channel: which detector, its leaks, the red gate and red levels."""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
)  # fmt: skip

from ..core import pipeline
from ..core.naming import BACKGROUND, CONSTRUCTS, DIMERS, SPURIOUS
from .forms import NumberEdit, button_box
from .plots import ink, readable

KEEP = (("", "All cells"), ("positive", "Red-positive cells only"), ("negative", "Red-negative cells only"))


def spread(v: np.ndarray) -> np.ndarray:
    """Close to linear around zero and logarithmic above, so dim and bright cells both show."""
    return np.arcsinh(np.asarray(v, float) / 150)


def unspread(v):
    return 150 * np.sinh(v)


class RedPlot(pg.PlotWidget):
    """How red the cells are, with movable thresholds."""

    def __init__(self, parent=None):
        super().__init__(parent, background=None)
        self.setMinimumHeight(190)
        self.setMouseEnabled(False, False)
        self.setMenuEnabled(False)
        self.hideButtons()
        self.hideAxis("left")
        self.lines: list[pg.InfiniteLine] = []
        axis = self.getAxis("bottom")
        axis.setLabel("Red (a.u.), corrected")
        axis.setTicks([[(float(spread(v)), f"{v:,.0f}") for v in (0, 100, 1e3, 1e4, 1e5)]])
        for a in (axis,):
            a.setPen(ink())
            a.setTextPen(ink())

    def show_cells(self, groups) -> None:
        """``groups``: (values, colour) from back to front."""
        self.clear()
        self.lines.clear()
        edges = np.linspace(spread(-500), spread(2.5e5), 140)
        for values, color in groups:
            if values.size:
                n = np.histogram(spread(values), edges)[0]
                fill = pg.mkColor(color)
                fill.setAlpha(90)
                self.plot(edges, n / max(n.max(), 1), stepMode="center", fillLevel=0, brush=fill, pen=color)
        self.setYRange(0, 1.05, padding=0)

    def set_lines(self, values, moved=None) -> None:
        for ln in self.lines:
            self.removeItem(ln)
        self.lines = []
        for v in values:
            ln = pg.InfiniteLine(float(spread(v)), movable=moved is not None, pen=pg.mkPen(ink(), width=2))
            if moved:
                ln.sigPositionChangeFinished.connect(
                    lambda *_: moved(sorted(float(unspread(x.value())) for x in self.lines))
                )
            self.addItem(ln)
            self.lines.append(ln)


class RedDialog(QDialog):
    """Set up the red channel of a data set."""

    def __init__(self, main):
        super().__init__(main)
        self.main, self.study, self.exp = main, main.study, main.exp
        name = f": {self.exp.name}" if self.study.many else ""
        self.setWindowTitle(f"Red channel{name}")
        self.resize(560, 560)
        lay = QVBoxLayout(self)
        note = QLabel(
            "For an extra red protein, such as mCherry. Load a red-only sample as “Red only” to measure how "
            "much red leaks into the FRET channels; it is subtracted from every cell before E is calculated."
        )
        note.setWordWrap(True)
        lay.addWidget(note)
        form = QFormLayout()
        self.channel = QComboBox()
        self.channel.addItem("Not used", "")
        now = self.exp.settings.channels.explicit.get("RED", "")
        names = pipeline.channel_names(self.study)
        for n in dict.fromkeys([*names, *([now] if now else [])]):
            self.channel.addItem(n, n)
        self.channel.setCurrentIndex(max(self.channel.findData(now), 0))
        self.channel.activated.connect(self.choose)
        form.addRow("Detector", self.channel)
        self.state = QLabel()
        self.state.setWordWrap(True)
        form.addRow("Bleedthrough", self.state)
        self.keep = QComboBox()
        for key, text in KEEP:
            self.keep.addItem(text, key)
        self.keep.setCurrentIndex(self.keep.findData(self.exp.red_keep))
        self.keep.currentIndexChanged.connect(self.show_state)
        form.addRow("Analyse", self.keep)
        row = QHBoxLayout()
        self.cut = NumberEdit(self.exp.red_cut)
        self.cut.setToolTip("0 = the background level of the unstained cells")
        self.cut.changed.connect(self.show_state)
        self.auto = QLabel()
        self.auto.setObjectName("muted")
        row.addWidget(self.cut)
        row.addWidget(self.auto, 1)
        form.addRow("Threshold", row)
        row = QHBoxLayout()
        self.on: dict[str, QCheckBox] = {}
        for c in (CONSTRUCTS, SPURIOUS, DIMERS):
            b = self.on[c] = QCheckBox(c.replace("_", " "))
            b.setChecked(c in self.exp.red_on)
            row.addWidget(b)
        row.addStretch()
        form.addRow("In", row)
        lay.addLayout(form)
        self.plot = RedPlot()
        lay.addWidget(self.plot, 1)
        self.legend = QLabel("Blue: constructs. Grey: unstained cells. Drag the line to move the threshold.")
        self.legend.setObjectName("muted")
        lay.addWidget(self.legend)
        lay.addWidget(button_box(self, "Apply"))
        self.values = (np.empty(0), np.empty(0))
        self.read()

    def choose(self) -> None:
        """Another detector: read that channel from the files."""
        name = self.channel.currentData()
        self.main.run("Red channel", lambda p: pipeline.set_red_channel(self.study, name, p), self)
        if name and self.exp.cal.ready():
            self.main.run("Calibration", lambda p: pipeline.calibrate(self.exp, p), self)
        self.read()

    def read(self) -> None:
        e = self.exp
        have = [f for f in e.all_files() if f.events and "RED" in f.events]
        if have:
            pick = [f for f in have if f.category == CONSTRUCTS and not f.red_range][:12]
            blank = [f for f in have if f.category == BACKGROUND][:3]

            def values(files):
                parts = []
                for f in files:
                    rows = np.arange(f.n_events) if f.mask is None else np.flatnonzero(f.mask)
                    parts.append(e.red(f, rows[:: rows.size // 50_000 + 1]))
                return np.concatenate(parts) if parts else np.empty(0)

            self.values = values(blank), values(pick)
        for w in (self.keep, self.cut, *self.on.values()):
            w.setEnabled(bool(have))
        self.plot.setVisible(bool(have))
        self.legend.setVisible(bool(have))
        self.show_state()

    def threshold(self) -> float:
        return self.cut.value() or self.exp.cal.cut_red

    def show_state(self, *_) -> None:
        c = self.exp.cal
        if not self.exp.has_red():
            self.state.setText("Choose the detector of the red protein first.")
        elif c.red_leaks():
            self.state.setText(
                f"Corrected. Red into CFP {100 * c.red_cfp:.2g}%, YFP {100 * c.red_yfp:.2g}%, "
                f"FRET {100 * c.red_fret:.2g}%"
            )
        else:
            self.state.setText("⚠ Not corrected yet: load a red-only sample as “Red only” and calibrate, "
                               "or type the values in the Calibration panel.")  # fmt: skip
        blank, cells = self.values
        self.plot.show_cells([(blank, "#8a8a8a"), (cells, "#2a78d6")])
        used = self.keep.currentData() and self.threshold()
        self.plot.set_lines([self.threshold()] if used else [], self._moved)
        share = (
            f"; {100 * np.mean(cells >= self.threshold()):.0f}% of gated cells are red" if cells.size else ""
        )
        self.auto.setText((f"Unstained level: {readable(c.cut_red)}" if c.cut_red else "") + share)

    def _moved(self, values) -> None:
        self.cut.show_value(max(values[0], 1.0))
        self.show_state()

    def accept(self) -> None:
        e = self.exp
        if self.keep.currentData() and not self.threshold():
            QMessageBox.warning(self, "Red channel", "Type a threshold: no unstained file with a red "
                                "channel was found to take it from.")  # fmt: skip
            return
        on = [c for c, b in self.on.items() if b.isChecked()]
        before = (e.red_keep, e.red_cut, e.red_on)
        e.red_keep, e.red_cut, e.red_on = self.keep.currentData(), self.cut.value(), on
        if before != (e.red_keep, e.red_cut, e.red_on):
            for c in {*before[2], *on} - {CONSTRUCTS}:  # controls with other cells
                e.touch(c)
        super().accept()


class LevelsDialog(QDialog):
    """Split constructs into groups of cells with different amounts of red."""

    def __init__(self, main, files):
        super().__init__(main)
        self.setWindowTitle("Split by red level")
        self.resize(560, 420)
        self.study, self.files = main.study, files
        self.values = pipeline.red_values(self.study, files)
        lay = QVBoxLayout(self)
        note = QLabel(
            f"Each of the {len(files)} selected constructs gets one extra entry per level, with the "
            "same levels for all of them. Select the entries to see their curves together, and fit them with "
            "the plateaus held (Kd only) to compare Kd."
        )
        note.setWordWrap(True)
        lay.addWidget(note)
        form = QFormLayout()
        self.n = QSpinBox(minimum=2, maximum=6, value=3)
        self.n.valueChanged.connect(self.equal)
        form.addRow("Levels with equal cells", self.n)
        self.edges = QLineEdit()
        self.edges.setToolTip("Red values between the levels, separated by spaces")
        self.edges.editingFinished.connect(self.show_levels)
        form.addRow("Limits between levels", self.edges)
        lay.addLayout(form)
        self.plot = RedPlot()
        self.plot.show_cells([(self.values, "#2a78d6")])
        lay.addWidget(self.plot, 1)
        self.text = QLabel()
        self.text.setWordWrap(True)
        lay.addWidget(self.text)
        box = button_box(self, "Split")
        self.ok = box.button(QDialogButtonBox.StandardButton.Ok)
        lay.addWidget(box)
        self.equal()

    def equal(self, *_) -> None:
        self._put(pipeline.level_edges(self.values, self.n.value()))

    def _put(self, values) -> None:
        self.edges.setText("  ".join(f"{v:.4g}" for v in values))
        self.show_levels()

    def limits(self) -> list[float]:
        return sorted({float(t) for t in self.edges.text().replace(",", " ").replace(";", " ").split()})

    def show_levels(self) -> None:
        try:
            edges = self.limits()
        except ValueError:
            edges = []
        self.plot.set_lines(edges, self._put)
        self.ok.setEnabled(bool(edges))
        counts = np.histogram(self.values, [-np.inf, *edges, np.inf])[0]
        each = counts / max(len(self.files), 1)
        text = "Cells per level: " + ", ".join(f"{n:,}" for n in counts)
        if len(self.files) > 1:
            text += f" (about {each.min():,.0f} or more per construct)"
        if each.min() < 100:
            text += ". ⚠ Fewer than 100 cells per curve make Kd uncertain; use fewer levels."
        self.text.setText(text)


class Details(QDialog):
    """Plain text in a window, with a copy button."""

    def __init__(self, title: str, text: str, parent=None):
        from PySide6.QtWidgets import QApplication, QPlainTextEdit

        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(620, 640)
        lay = QVBoxLayout(self)
        box = QPlainTextEdit(text, readOnly=True)
        lay.addWidget(box)
        row = QHBoxLayout()
        b = QPushButton("Copy")
        b.clicked.connect(lambda: QApplication.clipboard().setText(text))
        row.addWidget(b)
        row.addStretch()
        close = QPushButton("Close")
        close.clicked.connect(self.accept)
        row.addWidget(close)
        lay.addLayout(row)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, False)
