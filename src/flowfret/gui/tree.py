"""File list: constructs, and the controls in a group that folds once they are used."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QItemSelectionModel, Qt, Signal
from PySide6.QtWidgets import QAbstractItemView, QHeaderView, QTreeWidget, QTreeWidgetItem

from ..core.experiment import DataFile, Experiment
from ..core.export import shared_start
from ..core.naming import CATEGORIES, CONSTRUCTS, RED_ONLY
from ..core.study import Study
from .plots import SymbolHeader, range_text, readable

ROLE = Qt.ItemDataRole.UserRole  # a DataFile, or the category of a group
CONTROLS = "controls"  # stands for the group of all control categories
SET = ROLE + 1  # the data set a group or data-set row stands for


class FileTree(QTreeWidget):
    moved = Signal(list, str, int, object)  # files, category, position (-1 = end), data set
    set_chosen = Signal(object)  # a click on the row of a data set or one of its groups
    dropped = Signal(list)  # paths from outside

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setHeader(SymbolHeader(self, right=True))
        self.setHeaderLabels(["File", "Cells", "Kd", "95% range"])
        self.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.setDragDropMode(QAbstractItemView.DragDropMode.DragDrop)
        self.setDefaultDropAction(Qt.DropAction.MoveAction)
        self.setUniformRowHeights(True)
        self.setIndentation(12)
        self.setTextElideMode(Qt.TextElideMode.ElideMiddle)
        self.header().setStretchLastSection(False)
        self.header().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.header().resizeSection(1, 52)
        self.header().resizeSection(2, 68)
        self.header().resizeSection(3, 100)
        self.setMinimumWidth(340)  # the names stay readable
        self.groups: list[QTreeWidgetItem] = []
        self._controls: list[QTreeWidgetItem] = []
        self._open: dict[tuple, bool] = {}  # opened or folded by hand
        self._filter = ""
        self.itemClicked.connect(self._clicked)
        self.itemCollapsed.connect(lambda it: self._open.update({self._key(it): False}))
        self.itemExpanded.connect(lambda it: self._open.update({self._key(it): True}))

    @staticmethod
    def _key(it) -> tuple:
        return id(it.data(0, SET)), it.data(0, ROLE)

    def _clicked(self, it, _column) -> None:
        if it.data(0, SET) is not None:
            self.set_chosen.emit(it.data(0, SET))

    def _heading(self, parent, text: str, exp: Experiment, category: str | None) -> QTreeWidgetItem:
        g = QTreeWidgetItem(parent, [text])
        g.setData(0, ROLE, category)
        g.setFirstColumnSpanned(True)
        g.setData(0, SET, exp)
        flags = Qt.ItemFlag.ItemIsEnabled
        drop = category and category != CONTROLS
        g.setFlags(flags | Qt.ItemFlag.ItemIsDropEnabled if drop else flags)
        font = g.font(0)
        font.setBold(True)
        if category is None:
            font.setPointSizeF(font.pointSizeF() * 1.08)
        g.setFont(0, font)
        g.setExpanded(self._open.get(self._key(g), True))
        return g

    def fill(self, study: Study, select: list[DataFile] | None = None) -> None:
        """Rebuild the rows, keeping the selection."""
        keep = {f.uid for f in (self.files() if select is None else select)}
        top = self.verticalScrollBar().value()
        self.blockSignals(True)
        self.clear()
        self.groups, self._controls = [], []
        first = None
        for exp in study.sets:
            parent, box = self, None
            if len(study.sets) > 1 or (exp.name and exp.all_files()):
                parent = self._heading(self, exp.name, exp, None)
            for c in CATEGORIES:
                files = exp.files[c]
                if c == RED_ONLY and not files and "RED" not in study.settings.channels.explicit:
                    continue
                if c != CONSTRUCTS and box is None:
                    n = sum(len(v) for k, v in exp.files.items() if k != CONSTRUCTS)
                    parent = box = self._heading(parent, f"Controls ({n})", exp, CONTROLS)
                    self._controls.append(box)
                g = self._heading(parent, f"{c.replace('_', ' ')} ({len(files)})", exp, c)
                self.groups.append(g)
                skip = shared_start([f.name for f in files])
                for f in files:
                    it = QTreeWidgetItem(g, [f"…{f.name[skip:]}" if skip else f.name])
                    it.setData(0, ROLE, f)
                    it.setToolTip(0, f"{f.name}\n{f.path}")
                    it.setFlags(
                        Qt.ItemFlag.ItemIsEnabled
                        | Qt.ItemFlag.ItemIsSelectable
                        | Qt.ItemFlag.ItemIsDragEnabled
                    )
                    for col in (1, 2, 3):
                        it.setTextAlignment(col, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                    if f.uid in keep:
                        it.setSelected(True)
                        first = first or it
        if first:
            self.setCurrentItem(first, 0, QItemSelectionModel.SelectionFlag.NoUpdate)
        self.blockSignals(False)
        self.set_filter(self._filter)
        self.show_values(study)
        self.verticalScrollBar().setValue(top)

    def set_filter(self, text: str) -> None:
        """Show only files whose name contains every word."""
        self._filter = text
        words = text.lower().split()
        for g in self.groups:
            for i in range(g.childCount()):
                name = g.child(i).data(0, ROLE).name.lower()
                g.child(i).setHidden(not all(w in name for w in words))
        self._fold()

    def _fold(self) -> None:
        """Calibrated controls are folded away, unless they were opened by hand, one of their
        files is selected or the search finds one."""
        self.blockSignals(True)
        for box in self._controls:
            groups = [box.child(k) for k in range(box.childCount())]
            files = [g.child(i) for g in groups for i in range(g.childCount())]
            needed = any(it.isSelected() or (self._filter.strip() and not it.isHidden()) for it in files)
            usual = self._open.get(self._key(box), not box.data(0, SET).cal.ready())
            box.setExpanded(needed or usual)
        self.blockSignals(False)

    def show_values(self, study: Study) -> None:
        self._fold()
        for g in self.groups:
            exp, c = g.data(0, SET), g.data(0, ROLE)
            for i in range(g.childCount()):
                it = g.child(i)
                f = it.data(0, ROLE)
                if f.events is None:
                    it.setText(1, "missing")
                    it.setToolTip(1, "The source file was not found")
                elif c == CONSTRUCTS and exp.cal.ready():
                    it.setText(1, f"{exp.n_cells(f):,}")
                    it.setToolTip(1, f"Cells analysed. {f.n_gated:,} of {f.n_events:,} events "
                                     "are inside the gates")  # fmt: skip
                else:
                    it.setText(1, f"{f.n_gated:,}")
                    it.setToolTip(1, f"{f.n_gated:,} of {f.n_events:,} events are inside the gates")
                if c == CONSTRUCTS and f.fit.kd:
                    old = exp.fit_outdated(f)
                    limit = f.fit.undetected
                    kd = f"> {readable(f.fit.ci[0][0])}" if limit else readable(f.fit.kd)
                    it.setText(2, f"{kd}{' *' if old else ''}")
                    it.setText(3, range_text(f.fit))
                    it.setToolTip(2, "* Gates, limits or calibration changed after this fit" if old else "")
                else:
                    it.setText(2, "")
                    it.setText(3, "")

    def files(self) -> list[DataFile]:
        """Selected files, in list order."""
        return [
            g.child(i).data(0, ROLE)
            for g in self.groups
            for i in range(g.childCount())
            if g.child(i).isSelected()
        ]

    def dragEnterEvent(self, ev) -> None:
        if ev.mimeData().hasUrls():
            ev.acceptProposedAction()
        else:
            super().dragEnterEvent(ev)

    def dragMoveEvent(self, ev) -> None:
        if ev.mimeData().hasUrls():
            ev.acceptProposedAction()
        else:
            super().dragMoveEvent(ev)

    def dropEvent(self, ev) -> None:
        if ev.mimeData().hasUrls():
            paths = [Path(u.toLocalFile()) for u in ev.mimeData().urls() if u.isLocalFile()]
            ev.acceptProposedAction()
            self.dropped.emit(paths)
            return
        target = self.itemAt(ev.position().toPoint())
        ev.setDropAction(Qt.DropAction.IgnoreAction)  # rows are rebuilt from the data
        ev.accept()
        if target is None:
            return
        if target.data(0, SET) is not None and target.data(0, ROLE) in (None, CONTROLS):
            return
        if target.data(0, SET) is not None:  # a category
            self.moved.emit(self.files(), target.data(0, ROLE), -1, target.data(0, SET))
        else:
            group = target.parent()
            below = self.dropIndicatorPosition() == QAbstractItemView.DropIndicatorPosition.BelowItem
            self.moved.emit(self.files(), group.data(0, ROLE), group.indexOfChild(target) + int(below),
                            group.data(0, SET))  # fmt: skip
