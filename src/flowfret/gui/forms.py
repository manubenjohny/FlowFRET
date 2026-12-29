"""Small form widgets and the settings dialog, which is built from a table."""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)  # fmt: skip

from ..core import legacy
from ..core.binding import MODELS
from ..core.fcs import FCSError, open_fcs
from ..core.naming import SORT_MODES
from ..core.settings import Settings
from .plots import pretty


class NumberEdit(QLineEdit):
    """Line edit for one number. An empty box means 0; bad text is put back."""

    changed = Signal(float)

    def __init__(self, value: float = 0.0, parent=None):
        super().__init__(parent)
        self._value = value
        self.show_value(value)
        self.editingFinished.connect(self._commit)

    def show_value(self, v: float) -> None:
        self._value = v
        self.setText(f"{v:.6g}" if v else "0")
        self.setCursorPosition(0)

    def value(self) -> float:
        return self._value

    def _commit(self) -> None:
        text = self.text().strip()
        if text == (f"{self._value:.6g}" if self._value else "0"):
            return
        try:
            v = float(text.replace(",", ".") if text.count(",") == 1 else text) if text else 0.0
            if v != v or v in (float("inf"), float("-inf")):
                raise ValueError
        except ValueError:
            self.show_value(self._value)
            return
        self.show_value(v)
        self.changed.emit(v)


# (section, field, label, help). Widgets follow from the type of the field.
FORM = {
    "Fit": [
        ("fit", "model", "Binding model", "nD/nA uses each file's stoichiometry in the fit too."),
        ("fit", "kd_from", "Kd comes from",
         "Can also be chosen in the fit window. Has no effect in Emax Only."),
        ("fit", "log_kd", "Fit log10 of Kd", "Keeps Kd positive; steadier over wide ranges."),
        ("fit", "weights", "Cells count", "Can also be chosen in the fit window."),
        ("fit", "clean_cells", "Clean cell selection",
         "Needs E_A and E_D inside the window below."),
        ("fit", "dim_error", "Leave out dim cells: largest error of E",
         "Cells where an error the size of the background cutoff would shift E by more than this. "
         "Applies to weights by brightness; 0 = keep all."),
        ("fit", "e_min", "Lowest E in clean selection", ""),
        ("fit", "e_max", "Highest E in clean selection", ""),
        ("fit", "default_kd", "Starting Kd", ""),
        ("fit", "default_emax", "Starting plateau", "Used when the data give none."),
        ("fit", "emax_percentile", "Plateau estimate from percentile", ""),
        ("fit", "density_bins", "Bins for density weights", ""),
        ("fit", "max_cells", "Fit at most this many cells",
         "Files with more are fitted on an even sample of them."),
    ],
    "Calibration": [
        ("calibration", "robust_ratio", "Robust RA1, RD1 and RD2",
         "Uses expressing cells only. Off: line through all cells."),
        ("calibration", "dimer_median", "Dimer centres by median", "Off: densest spot."),
        ("calibration", "dimer_min_percentile", "Dimers: drop dimmest percent",
         "Dim cells hold immature fluorophores, which bias G and F."),
        ("calibration", "trim_percent", "Background: trimmed percent", ""),
        ("calibration", "cutoff_percentile", "Background: cutoff percentile", ""),
        ("mask", "floor", "Lowest channel minimum", "Used when the background cutoff is lower."),
        ("mask", "auto_max", "Channel maximum from the files",
         "A little below the end of each detector, as the files give it: 250,000 on 18-bit cytometers."),
        ("mask", "saturation", "Channel maximum otherwise",
         "For files that give no usable range, or for all files if the box above is off."),
        ("mask", "nd_na_max", "Highest ND/NA", ""),
        ("mask", "na_nd_max", "Highest NA/ND", ""),
    ],
    "Gates": [
        ("gating", "method", "Finding cells",
         "valley: cells end at the density dip next to debris. classic: rule of the MATLAB program."),
        ("gating", "threshold", "Contour level", "Fraction of the peak density."),
        ("gating", "expand", "Enlarge gate by factor", ""),
        ("gating", "max_vertices", "Corners at most", ""),
        ("gating", "bins", "Density grid", ""),
        ("gating", "panels", "Gate plots",
         "One plot per line as X, Y with channel roles. The first one separates cells from debris."),
    ],
    "File names": [
        ("autoload", "dimer_prefix", "Dimer files start with", ""),
        ("autoload", "calib_prefix", "Calibration files start with", ""),
        ("autoload", "background", "… Background contains", "Separate words with commas."),
        ("autoload", "acceptor", "… Acceptor contains", ""),
        ("autoload", "donor", "… Donor contains", ""),
        ("autoload", "spurious", "… Spurious FRET contains", ""),
        ("autoload", "red", "… Red-only control contains", "Only for experiments with an extra red protein."),
        ("autoload", "sort_mode", "Sort constructs", ""),
    ],
    "Display and storage": [
        ("plot", "max_events", "Plots show at most",
         "Larger files are thinned on the screen only."),
        ("storage", "cache_above_mb", "Disk cache for files above (MB)",
         "Larger files are read from a fast local copy instead of memory."),
        ("storage", "cache_limit_gb", "Disk cache size (GB)", ""),
    ],
}  # fmt: skip
WEIGHTS = {
    "brightness": "By brightness",
    "density": "By density, as in MATLAB",
    "balanced": "Every concentration equally",
}
CHOICES = {
    "weights": WEIGHTS,
    "sort_mode": SORT_MODES,
    "kd_from": {"ed": "ED curve", "ea": "EA curve", "both": "Both curves together"},
    "method": {"valley": "valley", "classic": "classic"},
}


def make_editor(name: str, value) -> QWidget:
    choices = {k: f"{k}  –  {m.description}" for k, m in MODELS.items()} if name == "model" else None
    choices = choices or CHOICES.get(name)
    if choices:
        w = QComboBox()
        for key, text in choices.items():
            w.addItem(text, key)
        if w.findData(value) < 0:
            w.addItem(str(value), value)
        w.setCurrentIndex(w.findData(value))
    elif isinstance(value, bool):
        w = QCheckBox()
        w.setChecked(value)
    elif isinstance(value, int):
        w = QSpinBox(minimum=3, maximum=2_000_000_000, value=value)
        w.setGroupSeparatorShown(True)
    elif isinstance(value, float):
        w = NumberEdit(value)
    elif name == "panels":
        w = QLineEdit("; ".join(f"{x}, {y}" for x, y in value))
    else:
        w = QLineEdit(", ".join(value) if isinstance(value, list) else value)
    return w


def read_editor(w: QWidget, old):
    if isinstance(w, QComboBox):
        return w.currentData()
    if isinstance(w, QCheckBox):
        return w.isChecked()
    if isinstance(w, QSpinBox):
        return w.value()
    if isinstance(w, NumberEdit):
        w._commit()
        return w.value()
    text = w.text().strip()
    if isinstance(old, list) and old and isinstance(old[0], list):
        rows = [[t.strip().upper() for t in r.split(",")] for r in re.split(r"[;\n]", text) if r.strip()]
        if not rows or any(len(r) != 2 or not all(r) for r in rows):
            raise ValueError("Gate plots: write pairs such as FSCH, SSCH; FSCA, FSCH")
        return rows
    if isinstance(old, list):
        return [t.strip() for t in text.split(",") if t.strip()]
    return text


class ChannelTab(QWidget):
    """Which channel of the FCS file plays which role."""

    def __init__(self, s: Settings, parent=None):
        super().__init__(parent)
        lay = QVBoxLayout(self)
        note = QLabel(
            "A channel is found by the first of its words that occurs in the channel name "
            "(spaces, dashes and case do not matter). An exact name wins over the words. "
            "Extra roles, for example a viability dye, can be used in gate plots. "
            "What is chosen under Tools > Channels is kept per cytometer and comes first."
        )
        note.setWordWrap(True)
        lay.addWidget(note)
        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(["Role", "Words", "Exact channel name"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.verticalHeader().hide()
        lay.addWidget(self.table)
        row = QHBoxLayout()
        self.names: list[str] = []
        for text, slot in (
            ("Read names from an FCS file…", self.read_names),
            ("Add role", lambda: self.add_row("", "", "")),
            ("Remove role", lambda: self.table.removeRow(self.table.currentRow())),
        ):
            b = QPushButton(text)
            b.clicked.connect(slot)
            row.addWidget(b)
        row.addStretch()
        lay.addLayout(row)
        row = QHBoxLayout()
        self.known = QComboBox()
        self.forget = QPushButton("Forget")
        self.forget.setToolTip("Files of this cytometer are then found by the table above again")
        self.forget.clicked.connect(self._forget)
        self.known_title = QLabel("Chosen for")
        row.addWidget(self.known_title)
        row.addWidget(self.known, 1)
        row.addWidget(self.forget)
        lay.addLayout(row)
        self.show_settings(s)

    def _forget(self) -> None:
        self.by_cytometer.pop(self.known.currentData(), None)
        self._show_known()

    def _show_known(self) -> None:
        self.known.clear()
        for name, roles in self.by_cytometer.items():
            text = ", ".join(f"{r} {roles[r]}" for r in ("CFP", "YFP", "FRET") if roles.get(r))
            self.known.addItem(f"{name or 'Unnamed cytometer'}: {text}", name)
        for w in (self.known_title, self.known, self.forget):
            w.setVisible(bool(self.by_cytometer))

    def show_settings(self, s: Settings) -> None:
        self.by_cytometer = copy.deepcopy(s.channels.by_cytometer)
        self._show_known()
        self.table.setRowCount(0)
        roles = dict.fromkeys([*s.channels.tokens, *s.channels.explicit])
        for role in roles:
            self.add_row(role, ", ".join(s.channels.tokens.get(role, [])), s.channels.explicit.get(role, ""))

    def add_row(self, role, words, exact) -> None:
        r = self.table.rowCount()
        self.table.insertRow(r)
        self.table.setItem(r, 0, QTableWidgetItem(role))
        self.table.setItem(r, 1, QTableWidgetItem(words))
        box = QComboBox(editable=True)
        box.addItems(["", *self.names])
        box.setCurrentText(exact)
        self.table.setCellWidget(r, 2, box)

    def read_names(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "FCS file", "", "FCS files (*.fcs *.FCS)")
        if not path:
            return
        try:
            self.names = [c.name for c in open_fcs(path).channels]
        except (FCSError, OSError) as e:
            QMessageBox.warning(self, "Channels", str(e))
            return
        for r in range(self.table.rowCount()):
            box = self.table.cellWidget(r, 2)
            now = box.currentText()
            box.clear()
            box.addItems(["", *self.names])
            box.setCurrentText(now)

    def apply(self, s: Settings) -> None:
        tokens, explicit = {}, {}
        for r in range(self.table.rowCount()):
            role = self.table.item(r, 0).text().strip().upper()
            words = [t.strip() for t in self.table.item(r, 1).text().split(",") if t.strip()]
            exact = self.table.cellWidget(r, 2).currentText().strip()
            if not role:
                continue
            tokens[role] = words
            if exact:
                explicit[role] = exact
        missing = [r for r in ("CFP", "YFP", "FRET") if r not in tokens]
        if missing:
            raise ValueError(f"Channels: the role {', '.join(missing)} is needed.")
        s.channels.tokens, s.channels.explicit = tokens, explicit
        s.channels.by_cytometer = copy.deepcopy(self.by_cytometer)


class SettingsDialog(QDialog):
    def __init__(self, settings: Settings, parent=None, tab: str = "Fit"):
        super().__init__(parent)
        self.setWindowTitle("Settings")
        self.resize(720, 620)
        self.settings = copy.deepcopy(settings)
        self.editors: dict[tuple[str, str], QWidget] = {}
        lay = QVBoxLayout(self)
        self.tabs = QTabWidget()
        lay.addWidget(self.tabs)
        for title, rows in FORM.items():
            page = QWidget()
            form = QFormLayout(page)
            form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
            for section, name, label, hint in rows:
                w = make_editor(name, getattr(getattr(self.settings, section), name))
                self.editors[section, name] = w
                form.addRow(pretty(label), w)
                if hint:
                    h = QLabel(pretty(hint))
                    h.setWordWrap(True)
                    h.setEnabled(False)
                    form.addRow("", h)
            self.tabs.addTab(page, title)
        self.channels = ChannelTab(self.settings)
        self.tabs.insertTab(2, self.channels, "Channels")
        for i in range(self.tabs.count()):
            if self.tabs.tabText(i) == tab:
                self.tabs.setCurrentIndex(i)
        box = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel
            | QDialogButtonBox.StandardButton.RestoreDefaults
        )
        role = QDialogButtonBox.ButtonRole.ActionRole
        box.addButton("Import…", role).clicked.connect(self.import_file)
        box.addButton("Export…", role).clicked.connect(self.export_file)
        box.accepted.connect(self.accept)
        box.rejected.connect(self.reject)
        restore = box.button(QDialogButtonBox.StandardButton.RestoreDefaults)
        restore.clicked.connect(lambda: self.show_settings(Settings()))
        lay.addWidget(box)

    def show_settings(self, s: Settings) -> None:
        self.settings = s
        for (section, name), old in list(self.editors.items()):
            new = make_editor(name, getattr(getattr(s, section), name))
            form = old.parentWidget().layout()
            form.replaceWidget(old, new)
            old.deleteLater()
            self.editors[section, name] = new
        self.channels.show_settings(s)

    def collect(self) -> Settings:
        s = copy.deepcopy(self.settings)
        for (section, name), w in self.editors.items():
            obj = getattr(s, section)
            setattr(obj, name, read_editor(w, getattr(obj, name)))
        self.channels.apply(s)
        if not s.fit.e_min < s.fit.e_max:
            raise ValueError("The lowest E must be below the highest E.")
        for name, v in (("Contour level", s.gating.threshold), ("Enlarge gate", s.gating.expand)):
            if not v > 0:
                raise ValueError(f"{name} must be above 0.")
        for name, v in (
            ("Background: cutoff percentile", s.calibration.cutoff_percentile),
            ("Dimers: drop dimmest percent", s.calibration.dimer_min_percentile),
            ("Plateau estimate from percentile", s.fit.emax_percentile),
        ):
            if not 0 <= v <= 100:
                raise ValueError(f"{name} must be between 0 and 100.")
        return s

    def accept(self) -> None:
        try:
            self.settings = self.collect()
        except ValueError as e:
            QMessageBox.warning(self, "Settings", str(e))
            return
        super().accept()

    def import_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Import settings", "", "Settings (*.json *.mat);;All files (*)"
        )
        if not path:
            return
        try:
            mat = path.lower().endswith(".mat")
            self.show_settings(legacy.load_settings(path) if mat else Settings.load(Path(path)))
        except (OSError, ValueError, json.JSONDecodeError) as e:
            QMessageBox.warning(self, "Import settings", str(e))

    def export_file(self) -> None:
        try:
            s = self.collect()
        except ValueError as e:
            QMessageBox.warning(self, "Settings", str(e))
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Export settings", "flowfret-settings.json", "Settings (*.json)"
        )
        if path:
            s.save(Path(path))


def button_box(dialog: QDialog, ok: str = "") -> QDialogButtonBox:
    box = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
    if ok:
        box.button(QDialogButtonBox.StandardButton.Ok).setText(ok)
    box.accepted.connect(dialog.accept)
    box.rejected.connect(dialog.reject)
    return box


def read_only(text: str, align_right: bool = False) -> QTableWidgetItem:
    it = QTableWidgetItem(text)
    it.setFlags(Qt.ItemFlag.ItemIsSelectable | Qt.ItemFlag.ItemIsEnabled)
    if align_right:
        it.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
    return it
