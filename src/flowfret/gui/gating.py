"""Gate window: draw, find and apply scatter gates."""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
)  # fmt: skip

from ..core import project
from ..core.gating import GateError, auto_gate, in_polygon
from ..core.settings import PlotSettings
from .controls import ColorBox
from .plots import Cloud, CloudPlot, ink, robust_limits, round_limits


class GateWindow(QDialog):
    """Works on one file at a time; gates take effect on it at once."""

    def __init__(self, main, file=None, note: str = "", close_text: str = "Close"):
        super().__init__(main)
        self.main, self.study = main, main.study
        self.setWindowTitle("Gate cells")
        self.setWindowFlag(Qt.WindowType.WindowMaximizeButtonHint)
        self.resize(1250, 640)
        self.files = [
            f for f in self.study.all_files() if f.events and not f.events.pregated and not f.red_range
        ]
        self.panels = self.study.settings.gating.panels
        self.rois: dict[int, pg.PolyLineROI] = {}
        lay = QVBoxLayout(self)
        if note:
            banner = QLabel(note)
            banner.setWordWrap(True)
            lay.addWidget(banner)
        top = QHBoxLayout()
        self.box = QComboBox()
        for f in self.files:
            self.box.addItem(f"{f.category.replace('_', ' ')}  /  {self.study.label(f)}")
        for text, step in (("◀", -1), ("▶", 1)):
            b = QPushButton(text)
            b.setFixedWidth(36)
            b.setToolTip("Previous file" if step < 0 else "Next file")
            b.clicked.connect(lambda _=False, s=step: self.go(s))
            top.addWidget(b)
        top.addWidget(self.box, 1)
        self.count = QLabel()
        top.addWidget(self.count)
        self.inside = QCheckBox("Show only events inside the earlier gates")
        self.inside.setChecked(True)
        self.inside.toggled.connect(self.draw)
        top.addWidget(self.inside)
        self.colors = ColorBox(self.study.settings.plot.gate_colormap)
        self.colors.setToolTip("Colours from sparse to crowded")
        self.colors.activated.connect(self.recolor)
        top.addWidget(self.colors)
        lay.addLayout(top)
        grid = QGridLayout()
        lay.addLayout(grid, 1)
        self.plots: list[CloudPlot] = []
        for k, (x, y) in enumerate(self.panels):
            p = CloudPlot(x, y)
            self.plots.append(p)
            col = k % 3
            grid.addWidget(p, 2 * (k // 3), col)
            row = QHBoxLayout()
            for text, slot in (("Draw", self.pick), ("Auto", self.auto), ("Clear", self.clear)):
                b = QPushButton(text)
                b.clicked.connect(lambda _=False, s=slot, k=k: s(k))
                row.addWidget(b)
            grid.addLayout(row, 2 * (k // 3) + 1, col)
        for c in range(min(3, len(self.panels))):
            grid.setColumnStretch(c, 1)
        self.hint = QLabel()
        lay.addWidget(self.hint)
        row = QHBoxLayout()
        for text, tip, slot in (
            ("Auto-gate every file", "Finds one gate per data set from all its files", self.auto_all),
            ("Apply to category", "Copies these gates to the files of this category", self.to_category),
            ("Apply to all files", "Copies these gates to every file of this data set", self.to_all),
            ("Load gates…", "", self.load), ("Save gates…", "", self.save),
        ):  # fmt: skip
            b = QPushButton(text)
            b.setToolTip(tip)
            b.clicked.connect(slot)
            row.addWidget(b)
        row.addStretch()
        close = QPushButton(close_text)
        close.setDefault(True)
        close.clicked.connect(self.accept)
        row.addWidget(close)
        for i in range(row.count()):
            if w := row.itemAt(i).widget():
                w.setAutoDefault(False)
        lay.addLayout(row)
        self.box.setCurrentIndex(self.files.index(file) if file in self.files else 0)
        self.box.currentIndexChanged.connect(self.draw)
        self._idle()
        self.draw()

    @property
    def exp(self):
        """The data set of the file shown."""
        return self.study.owner(self.file)

    @property
    def file(self):
        return self.files[self.box.currentIndex()]

    def go(self, step: int) -> None:
        self.box.setCurrentIndex(max(0, min(len(self.files) - 1, self.box.currentIndex() + step)))

    def _idle(self) -> None:
        self.hint.setText("Drag a corner to move it, drag a gate to shift it, click an edge to add a corner.")

    def recolor(self) -> None:
        self.exp.settings.plot.gate_colormap = self.colors.currentData()
        self.draw()

    def draw(self, *_) -> None:
        f, s = self.file, self.exp.settings
        step = max(1, f.n_events // s.plot.max_events)
        look = PlotSettings(style="density", dot_size=s.plot.dot_size,
                            colormap=s.plot.gate_colormap)  # fmt: skip
        keep = np.ones(len(range(0, f.n_events, step)), bool)
        for k, ((xr, yr), p) in enumerate(zip(self.panels, self.plots, strict=True)):
            if k in self.rois:
                p.plotItem.removeItem(self.rois.pop(k))
            if xr not in f.events or yr not in f.events:
                p.set_clouds([])
                continue
            x, y = np.asarray(f.events[xr][::step]), np.asarray(f.events[yr][::step])
            show = keep if self.inside.isChecked() else np.ones_like(keep)
            p.set_clouds([Cloud(x[show], y[show], ink())], look)
            gate = f.gates[k] if k < len(f.gates) else None
            home = [robust_limits([x]), robust_limits([y])]
            if gate is not None:  # the whole gate stays in view
                corners = np.asarray(gate)
                home = [
                    round_limits(min(lo, c.min()), max(hi, c.max() * 1.02))
                    for (lo, hi), c in zip(home, corners.T, strict=True)
                ]
            p.set_home(*home)
            if gate is not None:
                self._add_roi(k, gate)
                keep = keep & in_polygon(x, y, gate)
        self.count.setText(f"{f.n_gated:,} of {f.n_events:,} events kept")

    def _add_roi(self, k: int, gate) -> None:
        roi = pg.PolyLineROI(gate.tolist(), closed=True, pen=pg.mkPen(ink(), width=2),
                             handlePen=pg.mkPen(ink(), width=2))  # fmt: skip
        roi.setZValue(20)
        roi.sigRegionChangeFinished.connect(lambda _r, k=k: self._moved(k))
        self.plots[k].plotItem.addItem(roi, ignoreBounds=True)
        self.rois[k] = roi

    def _moved(self, k: int) -> None:
        roi = self.rois.get(k)
        if roi is None:
            return
        pts = [roi.mapToParent(p) for _, p in roi.getLocalHandlePositions()]
        self.set_gate(k, np.array([(p.x(), p.y()) for p in pts]))

    def set_gate(self, k: int, poly) -> None:
        gates = (list(self.file.gates) + [None] * len(self.panels))[: len(self.panels)]
        gates[k] = poly
        self.exp.set_gates(self.file, gates)
        self.main.changed("Gate")
        self.draw()

    def pick(self, k: int) -> None:
        for p in self.plots:
            p.cancel_pick()
        self.hint.setText(
            "Click the corners of the gate. Double click or Enter closes it, Backspace removes "
            "the last corner, Esc cancels."
        )

        def done(poly):
            self._idle()
            if poly is not None:
                self.set_gate(k, poly)

        self.plots[k].pick_polygon(done)

    def auto(self, k: int) -> None:
        try:
            self.set_gate(k, auto_gate(self.file.events, k, self.file.gates, self.exp.settings.gating))
        except GateError as e:
            QMessageBox.warning(self, "Automatic gate", f"No gate was found: {e}.")

    def clear(self, k: int) -> None:
        self.set_gate(k, None)

    def _apply(self, files) -> None:
        gates = list(self.file.gates)
        self.main.apply_gates(gates, files, self)
        self.draw()

    def to_category(self) -> None:
        self._apply([f for f in self.exp.files[self.file.category] if f in self.files])

    def to_all(self) -> None:
        mine = self.exp.all_files()
        self._apply([f for f in self.files if f in mine])

    def auto_all(self) -> None:
        self.main.auto_gate_all(self)
        self.draw()

    def load(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Load gates", "", "Gates (*.json *.gate)")
        if not path:
            return
        try:
            gates = project.load_gates(path)
        except (ValueError, OSError) as e:
            QMessageBox.warning(self, "Load gates", str(e))
            return
        self.exp.set_gates(self.file, gates[: len(self.panels)])
        self.main.changed("Gate")
        self.draw()

    def save(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Save gates", "gates.json", "Gates (*.json)")
        if path:
            project.save_gates(self.exp, self.file.gates, path)
