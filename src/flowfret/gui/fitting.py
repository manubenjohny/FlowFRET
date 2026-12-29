"""The fit window: what is free, which curve decides Kd, and plateaus to hold."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)  # fmt: skip

from ..core import pipeline
from ..core.experiment import Cancelled, DataFile, Experiment
from ..core.fitting import EMAX_ONLY, FREE, KD_ONLY, TOGETHER, FitError
from ..core.plateaus import Plateaus, plateau_range, shared_plateaus
from ..core.study import Study
from .controls import choice
from .forms import WEIGHTS, button_box, read_only
from .jobs import run_job
from .plots import SymbolHeader, pretty, readable

MODES = (
    (FREE, "Kd and plateaus", "Fit Kd, EAmax and EDmax of every file by itself"),
    (TOGETHER, "One plateau for all",
     "Find one EAmax and EDmax from all these files together, then fit Kd of each with it held"),
    (KD_ONLY, "Kd only", "Fit Kd; hold EAmax and EDmax at the values in the table"),
    (EMAX_ONLY, "Plateaus only", "Fit EAmax and EDmax; hold Kd"),
)  # fmt: skip
SOURCES = (
    ("ed", "ED curve", "Kd from E_D alone; EAmax follows. The rule of the MATLAB program"),
    ("ea", "EA curve", "Kd from E_A alone; EDmax follows"),
    ("both", "Both curves", "One Kd that fits E_D and E_A together, each weighted by its own noise"),
)


def parse_held(text: str, names: list[str]) -> tuple[dict[int, tuple[float, float]], int, bool]:
    """Plateaus pasted from a spreadsheet: (row -> values, skipped lines, matched by name).

    The last two columns are EAmax and EDmax; 0 stands for a blank cell. Rows are
    matched by the name in the first column, or by position when no name matches.
    """

    def num(t: str) -> float:
        try:
            v = float(t.strip().replace(",", "."))
        except ValueError:
            return 0.0
        return v if np.isfinite(v) else 0.0

    lines = [ln.split("\t") for ln in text.splitlines()]
    while lines and not any(c.strip() for c in lines[-1]):
        lines.pop()
    if lines and len(lines[0]) >= 2 and lines[0][-1].strip() and not num(lines[0][-1]):
        lines = lines[1:]  # header
    row_of = {n: i for i, n in reversed(list(enumerate(names)))}
    named = {k: row_of[c[0].strip()] for k, c in enumerate(lines) if len(c) >= 3 and c[0].strip() in row_of}
    out, skipped = {}, 0
    for k, c in enumerate(lines):
        if len(c) < 2:
            continue
        row = named.get(k) if named else (k if k < len(names) else None)
        if row is None:
            skipped += 1
        else:
            out[row] = (num(c[-2]), num(c[-1]))
    return out, skipped, bool(named)


class HeldTable(QWidget):
    """EAmax and EDmax to hold per file; exchanges the table with a spreadsheet."""

    def __init__(self, files: list[DataFile], names: list[str], shared, parent=None):
        super().__init__(parent)
        self.files, self.names = files, names
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        note = QLabel(pretty(
            "Type EAmax and EDmax to hold, above 0 and at most 1. A blank cell is estimated from the "
            "top cells of that file, which is too low if the file does not reach the plateau."
        ))  # fmt: skip
        note.setObjectName("muted")
        note.setWordWrap(True)
        lay.addWidget(note)
        row = QHBoxLayout()
        for text, slot, tip in (
            ("Shared plateau…", shared, "Estimate one plateau from files that you choose"),
            ("Set all rows…", self.set_all, ""), ("Clear all", lambda: self.set_every(0, 0), ""),
            ("Copy table", self.copy, "To edit many rows in a spreadsheet"), ("Paste", self.paste, ""),
        ):  # fmt: skip
            b = QPushButton(text)
            b.setToolTip(tip)
            b.setAutoDefault(False)
            b.clicked.connect(lambda _=False, s=slot: s())
            row.addWidget(b)
        row.addStretch()
        lay.addLayout(row)
        self.table = QTableWidget(len(files), 3)
        self.table.setHorizontalHeader(SymbolHeader(self.table))
        self.table.setHorizontalHeaderLabels(["Construct", "EAmax", "EDmax"])
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.table.verticalHeader().hide()
        self.table.setAlternatingRowColors(True)
        for r, f in enumerate(files):
            self.table.setItem(r, 0, read_only(names[r]))
            self._set(r, f.fit.ea_max, f.fit.ed_max)
        lay.addWidget(self.table, 1)

    def _set(self, r: int, *values: float) -> None:
        for c, v in enumerate(values, 1):
            self.table.setItem(r, c, QTableWidgetItem(f"{v:.6g}" if 0 < v <= 1 else ""))

    def set_every(self, ea: float, ed: float) -> None:
        for r in range(len(self.files)):
            self._set(r, ea, ed)

    def _text(self, r: int, c: int) -> str:
        it = self.table.item(r, c)
        return it.text().strip() if it else ""

    def copy(self) -> None:
        rows = [[self._text(r, c) for c in range(3)] for r in range(len(self.files))]
        QApplication.clipboard().setText(
            "\n".join("\t".join(r) for r in [["Construct", "EAmax", "EDmax"], *rows])
        )

    def paste(self) -> None:
        values, skipped, by_name = parse_held(QApplication.clipboard().text(), self.names)
        for r, v in values.items():
            self._set(r, *v)
        if not values:
            QMessageBox.information(self, "Paste", "The clipboard holds no table with two numbers per row.")
        elif skipped:
            QMessageBox.warning(self, "Paste", f"{skipped} pasted rows match no construct here.")
        elif not by_name and len(values) != len(self.files):
            QMessageBox.warning(
                self, "Paste",
                f"{len(values)} rows were filled by position, but the table has "
                f"{len(self.files)}. Check that the values are beside the right construct.",
            )  # fmt: skip

    def set_all(self) -> None:
        text, ok = QInputDialog.getText(self, "Set all rows", "EAmax, EDmax for every row:")
        if ok:
            try:
                ea, ed = (float(t) for t in text.replace(";", " ").replace(",", " ").split())
            except ValueError:
                QMessageBox.warning(self, "Set all rows", "Enter two numbers, such as 0.3 0.4")
            else:
                self.set_every(ea, ed)

    def held(self) -> dict[str, tuple[float, float]]:
        """uid -> plateaus, 0 where the data decide. Raises ValueError on a bad cell."""
        out = {}
        for r, f in enumerate(self.files):
            vals = []
            for c in (1, 2):
                t = self._text(r, c)
                try:
                    v = float(t.replace(",", ".")) if t else 0.0
                except ValueError:
                    v = -1.0
                if t and not 0 < v <= 1:
                    raise ValueError(f"{f.name}: '{t}' is not above 0 and at most 1.")
                vals.append(v)
            out[f.uid] = tuple(vals)
        return out


class FitDialog(QDialog):
    def __init__(self, exp: Study | Experiment, files: list[DataFile], mode: str, parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"Fit {len(files)} file{'s' if len(files) != 1 else ''}")
        self.exp, self.files = exp, files
        lay = QVBoxLayout(self)
        lay.setSpacing(10)
        self.modes = self._choice(lay, "Fit", MODES, mode)
        self.sources = self._choice(lay, "Kd from", SOURCES, exp.settings.fit.kd_from)
        tips = {
            "brightness": "Dim cells scatter more and count less. Closest to the true Kd in simulations.",
            "density": "Where the plot is crowded, cells count most. Free fits then give too low a Kd.",
            "balanced": "Every part of the concentration range counts the same.",
        }
        options = [(k, text, tips[k]) for k, text in WEIGHTS.items()]
        self.weights = self._choice(lay, "Cells count", options, exp.settings.fit.weights)
        self.vary = QCheckBox("Let a file have its own plateau where its cells clearly show one")
        self.vary.setToolTip(
            "Off: every file gets the same plateau.\n"
            "On: files that reach far along the curve may differ from it. The others stay close to it."
        )
        self.vary.setChecked(exp.settings.fit.plateaus_vary)
        lay.addWidget(self.vary)
        self.together = QLabel(pretty(
            "All these files decide the plateau; those that reach far along the curve count most.<br>"
            "Choose files whose complexes should give the same FRET."
        ))  # fmt: skip
        self.together.setObjectName("muted")
        lay.addWidget(self.together)
        self.held_table = HeldTable(files, [exp.label(f) for f in files], self.share)
        lay.addWidget(self.held_table, 1)
        lay.addWidget(button_box(self, "Fit"))
        self.modes.buttonClicked.connect(self._show_mode)
        self._show_mode()

    def _choice(self, lay, title: str, options, now: str) -> QButtonGroup:
        row, group = QHBoxLayout(), QButtonGroup(self)
        row.setSpacing(14)
        label = QLabel(pretty(title))
        label.setMinimumWidth(60)
        row.addWidget(label)
        for i, (key, text, tip) in enumerate(options):
            b = choice(text, pretty(tip), one_of=True)
            b.setProperty("key", key)
            b.setChecked(key == now)
            group.addButton(b, i)
            row.addWidget(b)
        row.addStretch()
        lay.addLayout(row)
        return group

    def _show_mode(self, *_) -> None:
        held = self.mode == KD_ONLY
        self.held_table.setVisible(held)
        self.vary.setVisible(self.mode == TOGETHER)
        self.together.setVisible(self.mode == TOGETHER)
        for b in self.sources.buttons():
            b.setEnabled(self.mode != EMAX_ONLY)
        self.setMinimumSize(560, 460 if held else 0)
        self.resize(640, 600 if held else self.minimumSizeHint().height())

    @property
    def mode(self) -> str:
        return self.modes.checkedButton().property("key")

    def options(self):
        """Fit settings with the choices of this window."""
        return replace(
            self.exp.settings.fit,
            kd_from=self.sources.checkedButton().property("key"),
            weights=self.weights.checkedButton().property("key"),
            plateaus_vary=self.vary.isChecked(),
        )

    def held(self) -> dict[str, tuple[float, float]] | None:
        return self.held_table.held() if self.mode == KD_ONLY else None

    def share(self) -> None:
        candidates = [f for f in self.exp.constructs if f.events and self.exp.ready(f) and not f.red_range]
        try:
            cells, reach = run_job(
                self, "Reading cells", lambda p: pipeline.fit_input(self.exp, candidates, p)
            )
        except Cancelled:
            return
        d = SharedPlateauDialog(
            candidates,
            [self.exp.label(f) for f in candidates],
            cells,
            reach,
            self.options(),
            len(self.files),
            self,
        )
        if d.exec() and d.result_:
            self.held_table.set_every(d.result_.ea_max, d.result_.ed_max)

    def accept(self) -> None:
        try:
            self.held()
        except ValueError as e:
            QMessageBox.warning(self, "Fit", str(e))
            return
        super().accept()


class SharedPlateauDialog(QDialog):
    """Choose files; one EAmax and EDmax is estimated from them together."""

    COLUMNS = ("Construct", "Cells", "ND up to", "NA up to", "Pull")

    def __init__(self, files, labels, cells, reach, options, n_target: int, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Shared plateau")
        self.resize(760, 640)
        self.files, self.cells, self.reach, self.o = files, cells, reach, options
        self.result_: Plateaus | None = None
        lay = QVBoxLayout(self)
        note = QLabel(pretty(
            "Tick files that should have the same plateau: the same construct, reaching far along the "
            "curve. Each keeps its own Kd. The files that reach furthest are ticked to begin with. "
            "Do not mix constructs or treatments that could change the FRET efficiency of the complex."
        ))  # fmt: skip
        note.setWordWrap(True)
        lay.addWidget(note)
        row = QHBoxLayout()
        far = pipeline.far_reaching(reach, options.kd_from)
        for text, rows in (("Furthest reaching", far), ("All", range(len(files))), ("None", ())):
            b = QPushButton(text)
            b.setAutoDefault(False)
            b.clicked.connect(lambda _=False, r=rows: self.tick(r))
            row.addWidget(b)
        row.addStretch()
        lay.addLayout(row)
        self.table = QTableWidget(len(files), len(self.COLUMNS))
        self.table.setHorizontalHeader(SymbolHeader(self.table))
        self.table.setHorizontalHeaderLabels(self.COLUMNS)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.table.verticalHeader().hide()
        self.table.setAlternatingRowColors(True)
        self.table.setToolTip("Pull: how far the shared plateau moves without this file")
        for r, h in enumerate(reach):
            it = read_only(labels[r])
            it.setFlags(it.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            it.setCheckState(Qt.CheckState.Unchecked)
            self.table.setItem(r, 0, it)
            for c, v in enumerate((h.cells, h.nd, h.na), 1):
                self.table.setItem(r, c, read_only(readable(v), True))
            self.table.setItem(r, 4, read_only("", True))
        lay.addWidget(self.table, 1)
        self.answer = QLabel()
        self.answer.setObjectName("heading")
        self.detail = QLabel()
        self.detail.setWordWrap(True)
        lay.addWidget(self.answer)
        lay.addWidget(self.detail)
        box = button_box(self, f"Use for {n_target} file{'s' if n_target != 1 else ''}")
        self.ok = box.button(QDialogButtonBox.StandardButton.Ok)
        lay.addWidget(box)
        self.tick(far)
        if far:
            self.table.scrollToItem(self.table.item(far[0], 0), QTableWidget.ScrollHint.PositionAtTop)
        self.table.itemChanged.connect(lambda it: self.estimate() if it.column() == 0 else None)

    def chosen(self) -> list[int]:
        on = Qt.CheckState.Checked
        return [r for r in range(len(self.files)) if self.table.item(r, 0).checkState() == on]

    def tick(self, rows) -> None:
        rows = set(rows)
        self.table.blockSignals(True)
        for r in range(len(self.files)):
            self.table.item(r, 0).setCheckState(
                Qt.CheckState.Checked if r in rows else Qt.CheckState.Unchecked
            )
        self.table.blockSignals(False)
        self.table.viewport().update()
        self.estimate()

    def estimate(self) -> None:
        rows = self.chosen()
        self.result_, pull, detail = None, {}, ""
        if rows:
            data = [(self.cells[r], self.files[r].fit.n) for r in rows]
            try:
                self.result_, spread = run_job(
                    self, "Shared plateau",
                    lambda _p: (shared_plateaus(data, self.o), plateau_range(data, self.o)),
                )  # fmt: skip
            except FitError as e:
                detail = f"No estimate: {e}."
        s = self.result_
        if s:
            a, d = (f" ± {v:.2g}" if np.isfinite(v) else "" for v in s.error)
            self.answer.setText(pretty(f"EAmax = {s.ea_max:.3f}{a}     EDmax = {s.ed_max:.3f}{d}"))
            detail = f"From {s.used} files. The ± is how far the files agree (standard error)."
            pull = dict(zip(rows, s.pull, strict=True))
            lo, hi = spread
            if hi > 1.15 * lo:
                detail += (
                    f" The ED and EA curves by themselves give EDmax from {lo:.2f} to {hi:.2f}, "
                    "and Kd changes with it. Comparisons between files that share the plateau hold up better "
                    "than the Kd values themselves."
                )
            strong = [r for r, v in pull.items() if abs(v) > 0.1]
            if strong:
                names = ", ".join(self.files[r].name for r in strong[:3])
                detail += f" Changes by more than 10% without: {names}."
            if s.note:
                detail += f" {s.note[0].upper()}{s.note[1:]}."
        else:
            self.answer.setText("")
        self.detail.setText(pretty(detail) or "Tick the files to use.")
        self.ok.setEnabled(s is not None)
        self.table.blockSignals(True)
        for r in range(len(self.files)):
            v = pull.get(r, np.nan)
            self.table.item(r, 4).setText(f"{100 * v:+.1f}%" if np.isfinite(v) else "")
        self.table.blockSignals(False)
        self.table.viewport().update()
