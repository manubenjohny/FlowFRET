"""File list: constructs, and the controls in a group that folds once they are used."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from PySide6.QtCore import QItemSelectionModel, Qt, Signal
from PySide6.QtGui import QDrag
from PySide6.QtWidgets import QAbstractItemView, QApplication, QHeaderView, QTreeWidget, QTreeWidgetItem

from ..core.experiment import DataFile, Experiment
from ..core.export import shared_start
from ..core.naming import CATEGORIES, CONSTRUCTS, RED_ONLY
from ..core.samples import fields, group_fields
from ..core.study import Study
from .plots import SymbolHeader, range_text, readable

ROLE = Qt.ItemDataRole.UserRole  # a DataFile, or the category of a group
CONTROLS = "controls"  # stands for the group of all control categories
SET = ROLE + 1  # the data set a group or data-set row stands for


class FileTree(QTreeWidget):
    moved = Signal(list, str, int, object)  # files, category, position (-1 = end), data set
    set_chosen = Signal(object)  # a click on the row of a data set or one of its groups
    dropped = Signal(list)  # paths from outside
    placed = Signal(list, object, bool, bool)  # files, the file to put them beside, after it, join it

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
        self.together = False  # constructs of all data sets, one heading per construct
        self._pressed = None  # heading of a construct under the mouse button, and where
        self._heading_dragged = None
        self.itemClicked.connect(self._clicked)
        self.itemCollapsed.connect(lambda it: self._open.update({self._key(it): False}))
        self.itemExpanded.connect(lambda it: self._open.update({self._key(it): True}))

    @staticmethod
    def _key(it) -> tuple:
        return id(it.data(0, SET)), it.data(0, ROLE)

    def _clicked(self, it, _column) -> None:
        if it.data(0, SET) is not None:
            self.set_chosen.emit(it.data(0, SET))
        elif self.is_construct(it):
            add = bool(QApplication.keyboardModifiers() & Qt.KeyboardModifier.ControlModifier)
            self.pick(it, add)

    def is_construct(self, it) -> bool:
        """Whether a row is the heading of a group in the list of all data sets."""
        return self.together and any(it is g for g in self.groups)

    def pick(self, heading, add: bool = False) -> None:
        """Select the files below the heading of a construct."""
        self.blockSignals(True)
        if not add:
            self.clearSelection()
        for i in range(heading.childCount()):
            heading.child(i).setSelected(not heading.child(i).isHidden())
        self.blockSignals(False)
        self.itemSelectionChanged.emit()

    def mousePressEvent(self, ev) -> None:
        it = self.itemAt(ev.position().toPoint())
        on_text = it is not None and self.visualItemRect(it).contains(ev.position().toPoint())
        if ev.button() == Qt.MouseButton.LeftButton and on_text and self.is_construct(it):
            self._pressed = it, ev.position().toPoint()  # a click selects its files, a drag moves it
            return
        self._pressed = None
        super().mousePressEvent(ev)

    def mouseMoveEvent(self, ev) -> None:
        if self._pressed is None:
            super().mouseMoveEvent(ev)
            return
        it, start = self._pressed
        if (ev.position().toPoint() - start).manhattanLength() >= QApplication.startDragDistance():
            self._pressed, self._heading_dragged = None, it
            drag = QDrag(self)
            drag.setMimeData(self.model().mimeData([self.indexFromItem(it)]))
            drag.exec(Qt.DropAction.MoveAction)
            self._heading_dragged = None

    def mouseReleaseEvent(self, ev) -> None:
        pressed, self._pressed = self._pressed, None
        if pressed is None:
            super().mouseReleaseEvent(ev)
        else:
            self.itemClicked.emit(pressed[0], 0)

    def mouseDoubleClickEvent(self, ev) -> None:
        if not self.is_construct(self.itemAt(ev.position().toPoint())):
            super().mouseDoubleClickEvent(ev)

    def _heading(self, parent, text: str, exp: Experiment | None, category: str | None) -> QTreeWidgetItem:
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
        self.together = study.together
        first = self._fill_together(study, keep) if self.together else None
        for exp in () if self.together else study.sets:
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
                    it = self._row(g, f, f"…{f.name[skip:]}" if skip else f.name, keep)
                    it.setFlags(it.flags() | Qt.ItemFlag.ItemIsDragEnabled)
                    first = first or (it if it.isSelected() else None)
        if first:
            self.setCurrentItem(first, 0, QItemSelectionModel.SelectionFlag.NoUpdate)
        self.blockSignals(False)
        self.set_filter(self._filter)
        self.show_values(study)
        self.verticalScrollBar().setValue(top)

    def _row(self, parent, f: DataFile, text: str, keep: set) -> QTreeWidgetItem:
        it = QTreeWidgetItem(parent, [text])
        it.setData(0, ROLE, f)
        it.setToolTip(0, f"{f.name}\n{f.path}")
        it.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
        for col in (1, 2, 3):
            it.setTextAlignment(col, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        it.setSelected(f.uid in keep)
        return it

    def _fill_together(self, study: Study, keep: set) -> QTreeWidgetItem | None:
        """One heading per group; below it the files of every data set. No controls."""
        files, first, grouping = study.constructs, None, study.grouping
        groups: dict[tuple, list[DataFile]] = {}
        for f in files:
            groups.setdefault(study.group_of(f), []).append(f)
        differ = lambda k: len({f.labels.get(k, "") for f in files}) > 1  # noqa: E731
        rest = [k for k in fields(files) if k not in group_fields(grouping) and differ(k)]
        sets, skip = study.short_sets(), shared_start([f.name for f in files])
        text = {f.uid: [f.labels[k] for k in rest if f.labels.get(k)] + [f.tag] * bool(f.tag) for f in files}
        same = Counter((study.set_name(f), study.group_of(f), *text[f.uid]) for f in files)
        if not text or max(same.values()) > 1 or not all(text.values()):  # the labels do not tell files apart
            text = {f.uid: [f.name[skip:]] for f in files}
        for key, members in groups.items():
            name = study.group_name(members[0])
            g = self._heading(self, f"{name} ({len(members)})", None, "|".join(key) or "all")
            g.setToolTip(0, f"{name}\nClick to select its files, Ctrl+click to add them to the selection.\n"
                            "Drag to move the group")  # fmt: skip
            self.groups.append(g)
            for f in members:
                parts = text[f.uid] + [sets[study.set_name(f)]] * study.many
                it = self._row(g, f, " · ".join(parts) if len(parts) > 1 else f.name, keep)
                it.setFlags(it.flags() | Qt.ItemFlag.ItemIsDragEnabled)
                first = first or (it if it.isSelected() else None)
        return first

    def set_filter(self, text: str) -> None:
        """Show only files whose name contains every word."""
        self._filter = text
        words = text.lower().split()
        for g in self.groups:
            for i in range(g.childCount()):
                name = g.child(i).data(0, ROLE).name.lower()
                g.child(i).setHidden(not all(w in name for w in words))
            if self.together:
                g.setHidden(all(g.child(i).isHidden() for i in range(g.childCount())))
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
            exp, c = g.data(0, SET), CONSTRUCTS if self.together else g.data(0, ROLE)
            for i in range(g.childCount()):
                it = g.child(i)
                f = it.data(0, ROLE)
                exp = study.owner(f) if self.together else exp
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
                    it.setText(2, f"{f.fit.kd_text(readable)}{' *' if old else ''}")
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
        if self.together:
            self._drop_together(target)
            return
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

    def _drop_together(self, target) -> None:
        """Order by hand: a heading moves with its files, files also into another construct."""
        rows = lambda g: [g.child(i).data(0, ROLE) for i in range(g.childCount())]  # noqa: E731
        moving, on_heading = self._heading_dragged, self.is_construct(target)
        if moving is not None:
            group = target if on_heading or target is None else target.parent()
            group = group or self.groups[-1]  # below the list
            if group is not moving:
                # On a heading: before that construct. On its files: after it
                self.placed.emit(rows(moving), rows(group)[0 if on_heading else -1], not on_heading, False)
        elif target is not None and (files := self.files()):
            if on_heading:
                self.placed.emit(files, rows(target)[0], False, True)
            else:
                below = self.dropIndicatorPosition() == QAbstractItemView.DropIndicatorPosition.BelowItem
                self.placed.emit(files, target.data(0, ROLE), below, True)
