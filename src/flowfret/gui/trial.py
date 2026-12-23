"""Sliders for Kd and the plateaus: how well do other values fit the same cells?

Dfree and Afree follow from Kd, so the cells move along the x axis with the slider. The
misfit is worked out from the totals ND and NA, which do not depend on Kd.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QGridLayout, QHBoxLayout, QLabel, QPushButton, QSlider, QVBoxLayout, QWidget

from ..core.binding import MODELS
from ..core.fitting import FitResult, precision_weights
from ..core.fret import Cells, free_concentrations
from .plots import pretty, readable

STEPS = 400
SPAN = 100.0  # Kd from 1/100 to 100 times the fitted one


@dataclass
class Trial:
    """Cells of one file and the values being tried."""

    cells: Cells
    fit: FitResult  # the stored fit
    now: FitResult
    drawn: bool = False  # the axes are set

    def moved(self) -> Cells:
        """The same cells at the free concentrations that belong to the tried Kd."""
        d, a = free_concentrations(self.cells.nd, self.cells.na, self.now.kd, self.now.n)
        return replace(self.cells, dfree=d, afree=a)


def misfit(c: Cells, r: FitResult) -> tuple[float, float]:
    """Mean weighted squared distance of E_D and E_A from the curves, outliers limited."""
    out = []
    with np.errstate(all="ignore"):
        shares = MODELS.get(r.model, MODELS["1:1"]).fractions(c.nd, c.na, r.kd, r.n)
    for x, e, top, share in ((c.nd, c.ed, r.ed_max, shares[0]), (c.na, c.ea, r.ea_max, shares[1])):
        ok = np.isfinite(x) & np.isfinite(e) & np.isfinite(share) & (x > 0)
        if ok.sum() < 5:
            out.append(np.nan)
            continue
        w = precision_weights(x[ok], e[ok])
        size = np.abs(e[ok] - top * share[ok]) * np.sqrt(w)
        cut = 3 * 1.4826 * np.median(np.abs(e[ok] - np.median(e[ok])) * np.sqrt(w))
        out.append(float(np.mean(np.minimum(size, max(cut, 1e-9)) ** 2)))
    return tuple(out)


class TrialBox(QWidget):
    changed = Signal()
    accepted = Signal(object)  # FitResult with the tried values
    closed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.trial: Trial | None = None
        self._busy = False
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 6, 0, 0)
        grid = QGridLayout()
        lay.addLayout(grid)
        self.sliders: dict[str, QSlider] = {}
        self.values: dict[str, QLabel] = {}
        for r, (key, text) in enumerate((("kd", "Kd"), ("ea_max", "EAmax"), ("ed_max", "EDmax"))):
            grid.addWidget(QLabel(pretty(text)), r, 0)
            s = self.sliders[key] = QSlider(Qt.Orientation.Horizontal)
            s.setRange(0, STEPS)
            s.setAccessibleName(f"Try {text}")
            s.valueChanged.connect(lambda v, k=key: self._moved(k, v))
            grid.addWidget(s, r, 1)
            v = self.values[key] = QLabel()
            v.setMinimumWidth(62)
            v.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            grid.addWidget(v, r, 2)
        self.verdict = QLabel()
        self.verdict.setToolTip(
            "Dfree and Afree are worked out again for every Kd, so the cells move with it"
        )
        self.verdict.setObjectName("muted")
        self.verdict.setWordWrap(True)
        lay.addWidget(self.verdict)
        row = QHBoxLayout()
        self.use = QPushButton("Use these")
        self.back = QPushButton("Back to the fit")
        done = QPushButton("Close")
        self.use.clicked.connect(lambda: self.trial and self.accepted.emit(self.trial.now))
        self.back.clicked.connect(self.reset)
        done.clicked.connect(self.closed)
        for b in (self.use, self.back, done):
            row.addWidget(b)
        lay.addLayout(row)

    def start(self, cells: Cells, fit: FitResult) -> None:
        ok = np.isfinite(cells.ea) & np.isfinite(cells.ed) & (cells.nd > 0) & (cells.na > 0)
        self.trial = Trial(cells.take(ok), fit, replace(fit))
        self.best = misfit(self.trial.cells, fit)
        self.reset()

    def reset(self) -> None:
        if self.trial:
            self.trial.now = replace(self.trial.fit)
            self._show()

    def _show(self) -> None:
        t = self.trial
        self._busy = True
        self.sliders["kd"].setValue(round(STEPS * (0.5 + np.log(t.now.kd / t.fit.kd) / np.log(SPAN) / 2)))
        for k in ("ea_max", "ed_max"):
            self.sliders[k].setValue(round(STEPS * getattr(t.now, k)))
        self._busy = False
        self._report()

    def _moved(self, key: str, step: int) -> None:
        if self._busy or self.trial is None:
            return
        t = self.trial
        value = t.fit.kd * SPAN ** (2 * step / STEPS - 1) if key == "kd" else max(step / STEPS, 1e-3)
        setattr(t.now, key, float(value))
        self._report()

    def _report(self) -> None:
        t = self.trial
        for k, v in self.values.items():
            v.setText(readable(getattr(t.now, k)) if k == "kd" else f"{getattr(t.now, k):.3f}")
        new = misfit(t.cells, t.now)
        parts = []
        for name, a, b in zip(("E_D", "E_A"), new, self.best, strict=True):
            if np.isfinite(a) and b > 0:
                parts.append(f"{name} ×{a / b:.3g}")
        self.verdict.setText(pretty(
            f"Misfit relative to the fit: {', '.join(parts)}"
        ))  # fmt: skip
        self.use.setEnabled(any(
            not np.isclose(getattr(t.now, k), getattr(t.fit, k)) for k in self.values))  # fmt: skip
        self.changed.emit()
