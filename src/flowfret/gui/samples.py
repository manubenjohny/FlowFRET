"""The sample table: what each construct file is."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)  # fmt: skip

from ..core import samples
from .forms import button_box, read_only


class SampleDialog(QDialog):
    def __init__(self, study, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Sample table")
        self.resize(860, 560)
        self.study, self.files = study, study.constructs
        self.columns = list(dict.fromkeys([*samples.FIELDS, *samples.fields(self.files)]))
        lay = QVBoxLayout(self)
        note = QLabel(
            "Guessed from the file names. Used to sort and colour the constructs, and written into the "
            "results tables. Typing into one of several selected cells fills them all."
        )
        note.setWordWrap(True)
        note.setObjectName("muted")
        lay.addWidget(note)
        row = QHBoxLayout()
        for text, slot in (("Guess again from the names", self.guess), ("Add column…", self.add_column),
                           ("Copy table", self.copy), ("Paste", self.paste)):  # fmt: skip
            b = QPushButton(text)
            b.setAutoDefault(False)
            b.clicked.connect(lambda _=False, s=slot: s())
            row.addWidget(b)
        row.addStretch()
        lay.addLayout(row)
        self.table = QTableWidget(len(self.files), 0)
        self.table.verticalHeader().hide()
        self.table.setAlternatingRowColors(True)
        self.table.itemChanged.connect(self._fill_selection)
        lay.addWidget(self.table, 1)
        lay.addWidget(button_box(self, "Apply"))
        QShortcut(QKeySequence.StandardKey.Copy, self.table, self.copy)
        QShortcut(QKeySequence.StandardKey.Paste, self.table, self.paste)
        self._show([f.labels for f in self.files])

    def _show(self, labels) -> None:
        self.table.blockSignals(True)
        self.table.setColumnCount(1 + len(self.columns))
        self.table.setHorizontalHeaderLabels(["File", *self.columns])
        head = self.table.horizontalHeader()
        head.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        for r, (f, own) in enumerate(zip(self.files, labels, strict=True)):
            self.table.setItem(r, 0, read_only(self.study.label(f)))
            for c, k in enumerate(self.columns, 1):
                self.table.setItem(r, c, QTableWidgetItem(own.get(k, "")))
        self.table.resizeColumnsToContents()
        for c in range(self.table.columnCount()):
            self.table.setColumnWidth(c, min(max(self.table.columnWidth(c), 90), 300))
        self.table.blockSignals(False)

    def _fill_selection(self, item) -> None:
        """Typing into one of several selected cells of a column fills them all."""
        self.table.blockSignals(True)
        chosen = self.table.selectedItems()
        if item in chosen:
            for it in chosen:
                if it.column() == item.column() and it.flags() & Qt.ItemFlag.ItemIsEditable:
                    it.setText(item.text())
        self.table.blockSignals(False)

    def guess(self) -> None:
        found = samples.guess([f.name for f in self.files])
        now = self.labels()
        self._show([{k: v for k, v in old.items() if k not in samples.FIELDS} | new
                    for old, new in zip(now, found, strict=True)])  # fmt: skip

    def add_column(self) -> None:
        name, ok = QInputDialog.getText(self, "Add column", "Name, such as Passage or Operator:")
        name = name.strip()
        if ok and name and name not in ("File", *self.columns):
            now = self.labels()
            self.columns.append(name)
            self._show(now)

    def labels(self) -> list[dict[str, str]]:
        out = []
        for r in range(len(self.files)):
            texts = ((k, self.table.item(r, c).text().strip()) for c, k in enumerate(self.columns, 1))
            out.append({k: t for k, t in texts if t})
        return out

    def copy(self) -> None:
        rows = [[self.table.item(r, c).text() for c in range(self.table.columnCount())]
                for r in range(len(self.files))]  # fmt: skip
        QApplication.clipboard().setText("\n".join("\t".join(r) for r in [["File", *self.columns], *rows]))

    def paste(self) -> None:
        """A whole table from a spreadsheet (matched by the file name), or cells from the current one on."""
        lines = [ln.split("\t") for ln in QApplication.clipboard().text().splitlines() if ln.strip()]
        if not lines:
            return
        now = self.labels()
        if lines[0][0].strip() == "File" and len(lines[0]) > 1:
            names = [t.strip() for t in lines[0][1:]]
            self.columns += [k for k in dict.fromkeys(names) if k and k not in self.columns]
            row_of = {self.study.label(f): r for r, f in enumerate(self.files)}
            for ln in lines[1:]:
                r = row_of.get(ln[0].strip())
                if r is not None:
                    now[r] |= dict(zip(names, (t.strip() for t in ln[1:]), strict=False))
            self._show(now)
            return
        top, left = max(self.table.currentRow(), 0), max(self.table.currentColumn(), 1)
        self.table.blockSignals(True)
        for r, ln in enumerate(lines, top):
            for c, t in enumerate(ln, left):
                if r < self.table.rowCount() and c < self.table.columnCount():
                    self.table.item(r, c).setText(t.strip())
        self.table.blockSignals(False)

    def apply(self) -> None:
        for f, labels in zip(self.files, self.labels(), strict=True):
            f.labels = labels
