"""File list: one group per category, inside its data set when there are several."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QItemSelectionModel, Qt, Signal
from PySide6.QtWidgets import QAbstractItemView, QHeaderView, QTreeWidget, QTreeWidgetItem

from ..core.experiment import DataFile, Experiment
from ..core.export import shared_start
from ..core.naming import CATEGORIES, CONSTRUCTS, RED_ONLY
from ..core.study import Study
from .plots import SymbolHeader, readable
from .theme import quality_color

ROLE = Qt.ItemDataRole.UserRole  # a DataFile, or the category of a group
SET = ROLE + 1  # the data set a group or data-set row stands for


class FileTree(QTreeWidget):
    moved = Signal(list, str, int, object)  # files, category, position (-1 = end), data set
    set_chosen = Signal(object)  # a click on the row of a data set or one of its groups
    dropped = Signal(list)  # paths from outside

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setHeader(SymbolHeader(self))
        self.setHeaderLabels(["File", "Cells", "Kd", "Fit"])
        self.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.setDragDropMode(QAbstractItemView.DragDropMode.DragDrop)
        self.setDefaultDropAction(Qt.DropAction.MoveAction)
        self.setUniformRowHeights(True)
        self.setIndentation(12)
        self.setTextElideMode(Qt.TextElideMode.ElideMiddle)
        self.header().setStretchLastSection(False)
        self.header().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.header().resizeSection(1, 62)
        self.header().resizeSection(2, 72)
        self.header().resizeSection(3, 74)
        self.groups: list[QTreeWidgetItem] = []
        self._folded: set[tuple] = set()
        self._filter = ""
        self.itemClicked.connect(self._clicked)
        self.itemCollapsed.connect(lambda it: self._folded.add(self._key(it)))
        self.itemExpanded.connect(lambda it: self._folded.discard(self._key(it)))

    @staticmethod
    def _key(it) -> tuple:
        return id(it.data(0, SET)), it.data(0, ROLE)

    def _clicked(self, it, _column) -> None:
        if it.data(0, SET) is not None:
            self.set_chosen.emit(it.data(0, SET))

    def _heading(self, parent, text: str, exp: Experiment, category: str | None) -> QTreeWidgetItem:
        g = QTreeWidgetItem(parent, [text])
        g.setData(0, ROLE, category)
        g.setData(0, SET, exp)
        flags = Qt.ItemFlag.ItemIsEnabled
        g.setFlags(flags | Qt.ItemFlag.ItemIsDropEnabled if category else flags)
        font = g.font(0)
        font.setBold(True)
        if category is None:
            font.setPointSizeF(font.pointSizeF() * 1.08)
        g.setFont(0, font)
        g.setExpanded(self._key(g) not in self._folded)
        return g

    def fill(self, study: Study, select: list[DataFile] | None = None) -> None:
        """Rebuild the rows, keeping the selection."""
        keep = {f.uid for f in (self.files() if select is None else select)}
        top = self.verticalScrollBar().value()
        self.blockSignals(True)
        self.clear()
        self.groups = []
        first = None
        for exp in study.sets:
            parent = self
            if len(study.sets) > 1:
                parent = self._heading(self, exp.name, exp, None)
            for c in CATEGORIES:
                files = exp.files[c]
                if c == RED_ONLY and not files and "RED" not in study.settings.channels.explicit:
                    continue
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
                    for col in (1, 2):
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

    def show_values(self, study: Study) -> None:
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
                    it.setText(3, f.fit.verdict)
                    if f.fit.quality:
                        it.setForeground(3, quality_color(f.fit.quality))
                    tips = [f.fit.note] if f.fit.note else []
                    tips += ["* Gates, limits or calibration changed after this fit"] if old else []
                    for col in (2, 3):
                        it.setToolTip(col, "\n".join(tips))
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
        if target.data(0, SET) is not None and target.data(0, ROLE) is None:
            return
        if target.data(0, SET) is not None:  # a category
            self.moved.emit(self.files(), target.data(0, ROLE), -1, target.data(0, SET))
        else:
            group = target.parent()
            below = self.dropIndicatorPosition() == QAbstractItemView.DropIndicatorPosition.BelowItem
            self.moved.emit(self.files(), group.data(0, ROLE), group.indexOfChild(target) + int(below),
                            group.data(0, SET))  # fmt: skip
