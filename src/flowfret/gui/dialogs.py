"""Windows for loading, fitting, exporting and checking."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)  # fmt: skip

from ..core import calibration, export
from ..core.experiment import DataFile, Experiment
from ..core.gating import in_polygon
from ..core.naming import CATEGORIES, CONSTRUCTS, RED_ONLY
from ..core.stats import prctile
from ..core.study import Study
from .forms import NumberEdit, button_box, read_only
from .plots import GRAY, Cloud, CloudPlot, ink, pretty, robust_limits, series


class LoadDialog(QDialog):
    """Categories of the files to load, and the data set they go to."""

    def __init__(self, groups: list[tuple[str, list]], study: Study, parent=None):
        super().__init__(parent)
        self.groups = groups
        self.rows = [(k, *row) for k, (_, rows) in enumerate(groups) for row in rows]
        self.setWindowTitle(f"Load {len(self.rows)} files")
        self.resize(860, 620)
        many = len(groups) > 1
        lay = QVBoxLayout(self)
        text = "Check the category of each file. The rules for file names are under Settings > File names."
        if many:
            text += f" The files come from {len(groups)} folders. Each folder becomes a data set"
            text += " with its own controls, gates and calibration."
        note = QLabel(text)
        note.setWordWrap(True)
        lay.addWidget(note)
        self.target = QComboBox()
        if study.all_files() and not many:
            self.target.addItem(f"New data set “{groups[0][0]}”, with its own calibration", None)
            for e in study.sets:
                self.target.addItem(f"Add to “{e.name or 'the present files'}”, using its calibration", e)
            controls = any(cat not in (None, CONSTRUCTS) for _, _, cat, _ in self.rows)
            if not controls:
                self.target.setCurrentIndex(1 + study.sets.index(study.active))
            form = QFormLayout()
            form.addRow("Load as", self.target)
            lay.addLayout(form)
        # The category of the extra red control is offered only where it plays a part
        red = "RED" in study.settings.channels.explicit or any(cat == RED_ONLY for _, _, cat, _ in self.rows)
        offered = [c for c in CATEGORIES if red or c != RED_ONLY]
        self.table = QTableWidget(len(self.rows), 5)
        self.table.setHorizontalHeaderLabels(["Load", "File", "Category", "Remark", "Data set"])
        self.table.verticalHeader().hide()
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        for r, (k, path, cat, remark) in enumerate(self.rows):
            tick = QTableWidgetItem()
            tick.setFlags(Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEnabled)
            tick.setCheckState(Qt.CheckState.Checked if cat else Qt.CheckState.Unchecked)
            self.table.setItem(r, 0, tick)
            self.table.setItem(r, 1, read_only(path.name))
            box = QComboBox()
            for c in offered:
                box.addItem(c.replace("_", " "), c)
            box.setCurrentIndex(offered.index(cat or CONSTRUCTS))
            self.table.setCellWidget(r, 2, box)
            self.table.setItem(r, 3, read_only(remark))
            self.table.setItem(r, 4, read_only(groups[k][0]))
        self.table.resizeColumnToContents(0)
        for c, width in ((2, 140), (3, 200), (4, 150)):
            self.table.setColumnWidth(c, width)
        self.table.setColumnHidden(4, not many)
        lay.addWidget(self.table)
        lay.addWidget(button_box(self, "Load"))

    def selected(self) -> list[tuple[Experiment | None, str, list[tuple[Path, str]]]]:
        """(data set or None for a new one, name, files with categories) per folder."""
        out = []
        for k, (name, _) in enumerate(self.groups):
            items = [
                (path, self.table.cellWidget(r, 2).currentData())
                for r, (g, path, *_) in enumerate(self.rows)
                if g == k and self.table.item(r, 0).checkState() == Qt.CheckState.Checked
            ]
            if items:
                out.append((self.target.currentData(), name, items))
        return out


class LimitsDialog(QDialog):
    """Channel and ratio limits of the analysed cells."""

    def __init__(self, exp: Experiment, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Cell limits")
        self.exp = exp
        grid = QGridLayout(self)
        self.edits: dict[str, NumberEdit] = {}
        for c, t in enumerate(("Lowest", "Highest"), 1):
            grid.addWidget(QLabel(t), 0, c)
        for r, ch in enumerate(("cfp", "yfp", "fret"), 1):
            grid.addWidget(QLabel(f"{ch.upper()} above background"), r, 0)
            for c, end in enumerate(("min", "max"), 1):
                grid.addWidget(self._edit(f"{ch}_{end}"), r, c)
        for r, (name, text) in enumerate((("nd_na_max", "ND/NA"), ("na_nd_max", "NA/ND")), 4):
            grid.addWidget(QLabel(text), r, 0)
            grid.addWidget(self._edit(name), r, 2)
        box = button_box(self)
        reset = box.addButton("From background", QDialogButtonBox.ButtonRole.ActionRole)
        reset.setToolTip("Back to the background cutoffs and the values in the settings")
        reset.clicked.connect(lambda: self.done(2))
        grid.addWidget(box, 6, 0, 1, 3)

    def _edit(self, name: str) -> NumberEdit:
        self.edits[name] = NumberEdit(getattr(self.exp.limits, name))
        return self.edits[name]

    def apply(self) -> bool:
        """Store the limits; False when nothing changed."""
        changed = False
        for name, e in self.edits.items():
            e._commit()
            if f"{getattr(self.exp.limits, name):.6g}" != f"{e.value():.6g}":
                setattr(self.exp.limits, name, e.value())
                changed = True
        self.exp.limits_manual |= changed
        return changed


class ExportFigureDialog(QDialog):
    def __init__(self, n_selected: int, n_all: int, xlim, ylim, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Export figure")
        form = QFormLayout(self)
        self.what = QComboBox()
        self.what.addItem(f"Selected files ({n_selected}), EA and ED of each", "each")
        for side, name in (("ea", "EA"), ("ed", "ED")):
            self.what.addItem(f"All files ({n_all}) on one page, {name}", side)
        form.addRow("Figure", self.what)
        self.style_box = QComboBox()
        self.style_box.addItems(export.STYLES)
        form.addRow("Style", self.style_box)
        self.edits = [NumberEdit(float(f"{v:.3g}")) for v in (*xlim, *ylim)]
        for k, name in enumerate(("Free partner", "FRET efficiency")):
            row = QHBoxLayout()
            row.addWidget(self.edits[2 * k])
            row.addWidget(QLabel("to"))
            row.addWidget(self.edits[2 * k + 1])
            form.addRow(name, row)
        form.addRow(button_box(self, "Export…"))

    def limits(self):
        v = [e.value() for e in self.edits]
        return (v[0], v[1]), (v[2], v[3])

    def accept(self) -> None:
        for e in self.edits:
            e._commit()
        (x0, x1), (y0, y1) = self.limits()
        if x1 > x0 and y1 > y0:
            super().accept()
        else:
            QMessageBox.warning(self, "Export figure", "Each range needs the smaller number first.")


class GFDialog(QDialog):
    """G and F from the dimers, with control over the cells and centres used."""

    def __init__(self, exp: Experiment, parent=None):
        super().__init__(parent)
        self.setWindowTitle("G and F from the dimers")
        self.resize(860, 680)
        self.exp = exp
        self.clouds = [c for c in calibration.dimer_clouds(exp) if c.x.size >= 5]
        self.lasso = None
        lay = QVBoxLayout(self)
        self.plot = CloudPlot("YFP direct / CFP direct", "YFP FRET / CFP direct")
        lay.addWidget(self.plot, 1)
        self.report = QLabel()
        self.report.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        lay.addWidget(self.report)
        row = QHBoxLayout()
        self.pct = QDoubleSpinBox(minimum=0, maximum=99, singleStep=5, decimals=0)
        self.pct.setValue(exp.settings.calibration.dimer_min_percentile)
        self.center = QComboBox()
        self.center.addItem("Median", True)
        self.center.addItem("Densest spot", False)
        self.center.setCurrentIndex(0 if exp.settings.calibration.dimer_median else 1)
        pick, clear = QPushButton("Draw region"), QPushButton("Clear region")
        pick.setToolTip("Click corners around the cells to use; double click to close")
        for w in (QLabel("Drop dimmest %"), self.pct, QLabel("Centre"), self.center, pick, clear):
            row.addWidget(w)
        row.addStretch()
        lay.addLayout(row)
        row = QHBoxLayout()
        self.g, self.f = NumberEdit(), NumberEdit()
        for w in (QLabel("G"), self.g, QLabel("F"), self.f):
            row.addWidget(w)
        row.addStretch()
        lay.addLayout(row)
        lay.addWidget(button_box(self, "Use G and F"))
        self.pct.valueChanged.connect(self.refit)
        self.center.currentIndexChanged.connect(self.refit)
        pick.clicked.connect(lambda: self.plot.pick_polygon(self._region))
        clear.clicked.connect(lambda: self._region(None, clear=True))
        self.g.changed.connect(self._typed)
        self.f.changed.connect(self._typed)
        self.manual = False
        self.refit()
        xs = robust_limits([c.x for c in self.clouds])
        ys = robust_limits([c.y for c in self.clouds])
        self.plot.set_home((0, xs[1]), (min(-2, -2 * self.f.value()), max(ys[1], 1)))
        if exp.cal.gf_manual:
            self.g.show_value(exp.cal.g)
            self.f.show_value(exp.cal.f)
            self._typed()

    def _region(self, poly, clear=False) -> None:
        if poly is not None or clear:
            self.lasso = poly
            self.refit()

    def _keep(self, c) -> np.ndarray:
        if self.lasso is not None:
            return in_polygon(c.x, c.y, self.lasso)
        return c.intensity >= prctile(c.intensity, self.pct.value())

    def _fit(self, median: bool):
        centers = [calibration.cloud_center(c, self._keep(c), median) for c in self.clouds]
        try:
            return centers, *calibration.gf_from_centers(centers)
        except calibration.CalibrationError:
            return centers, 0.0, 0.0

    def refit(self) -> None:
        self.manual = False
        centers, g, f = self._fit(self.center.currentData())
        _, g2, f2 = self._fit(not self.center.currentData())
        self.g.show_value(g)
        self.f.show_value(f)
        other = self.center.itemText(1 - self.center.currentIndex()).lower()
        used = sum(int(self._keep(c).sum()) for c in self.clouds)
        total = sum(c.x.size for c in self.clouds)
        self.report.setText(
            f"{used:,} of {total:,} cells in {len(self.clouds)} files.  "
            f"With centres by {other} instead: G = {g2:.4g}, F = {f2:.4g}"
        )
        self._draw(centers)

    def _typed(self, *_) -> None:
        self.manual = True
        self._draw(self._fit(self.center.currentData())[0])

    def _draw(self, centers) -> None:
        shown = []
        for c, color in zip(self.clouds, series(len(self.clouds)), strict=True):
            keep = self._keep(c)
            shown.insert(0, Cloud(c.x[~keep], c.y[~keep], GRAY))
            shown.append(Cloud(c.x[keep], c.y[keep], color, c.name, top=True))
        self.plot.set_clouds(shown)
        if self.g.value():
            x = np.array([0, 1e4])
            self.plot.add_line(x, x / self.g.value() - self.f.value())
        if self.lasso is not None:
            self.plot.add_polygon(self.lasso)
        self.plot.add_points(*np.array(centers).T)

    def apply(self) -> None:
        """Keep the settings used here. Values that a rerun could not reproduce
        (typed, or from a drawn region) are marked as manual."""
        s = self.exp.settings.calibration
        s.dimer_min_percentile, s.dimer_median = self.pct.value(), self.center.currentData()
        self.exp.edit_calibration("g", self.g.value())
        self.exp.edit_calibration("f", self.f.value())
        self.exp.cal.gf_manual = self.manual or self.lasso is not None


class SpuriousDialog(QDialog):
    """Spurious FRET controls before and after the correction."""

    def __init__(self, report, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Spurious FRET check")
        self.resize(980, 700)
        grid = QGridLayout(self)
        old, new = report.old, report.new
        titles = (f"Before: RD1 = {old.rd1:.4g}", f"After: RD1 = {new.rd1:.4g}")
        for c, (title, data) in enumerate(zip(titles, (report.before, report.after), strict=True)):
            grid.addWidget(QLabel(f"<b>{pretty(title)}</b>"), 0, c)
            for r, (x, y, label, slope) in enumerate(
                (("dfree", "ea", "E_A", new.ea_slope), ("afree", "ed", "E_D", new.ed_slope)), 1
            ):
                p = CloudPlot(x.capitalize(), label)
                p.set_clouds([Cloud(data[x], data[y], ink())])
                top = robust_limits([data[x]])[1]
                p.add_line([0, top], [0, 0], GRAY, 1, dash=True)
                if c:
                    p.add_line([0, top], [0, top * slope])
                p.set_home((0, top), (-0.1, 0.5))
                grid.addWidget(p, r, c)
        note = QLabel(pretty(
            f"The cells should lie around zero after the correction. The red lines are the slopes "
            f"that remain (E_A {new.ea_slope:.3g}, E_D {new.ed_slope:.3g}); they are subtracted "
            "from every construct."
        ))  # fmt: skip
        note.setWordWrap(True)
        grid.addWidget(note, 3, 0, 1, 2)


class InspectDialog(QDialog):
    """Where a population picked on a FRET plot lies in the raw channels."""

    def __init__(self, exp: Experiment, f: DataFile, chosen: np.ndarray, total: int, parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"{f.name}: {chosen.size:,} of {total:,} cells")
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.resize(1050, 700)
        grid = QGridLayout(self)
        grid.addWidget(QLabel("Picked cells in colour, a sample of all events in gray."), 0, 0, 1, 3)
        pairs = [*exp.settings.gating.panels, ["CFP", "YFP"], ["CFP", "FRET"], ["YFP", "FRET"]]
        pairs = [p for p in pairs if p[0] in f.events and p[1] in f.events]
        step = max(1, f.n_events // 500_000)
        for k, (a, b) in enumerate(pairs):
            x, y = f.events[a], f.events[b]
            p = CloudPlot(a, b)
            p.set_clouds(
                [Cloud(np.asarray(x[::step]), np.asarray(y[::step]), GRAY),
                 Cloud(x[chosen], y[chosen], series(2)[1], top=True)]
            )  # fmt: skip
            p.set_home(robust_limits([x[::step]]), robust_limits([y[::step]]))
            grid.addWidget(p, 1 + k // 3, k % 3)
