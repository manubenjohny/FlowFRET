"""Finished figures as tiles, to be dragged or copied into another program such as Panelwise."""

from __future__ import annotations

import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PySide6.QtCore import QMimeData, QSize, Qt, QUrl
from PySide6.QtGui import QDrag, QIcon, QImage, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QDialog,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QVBoxLayout,
)

from ..core import export, link

TILE = QSize(190, 130)
PICTURE_DPI = 300  # of the picture that programs take which cannot read SVG
folders: list[tempfile.TemporaryDirectory] = []  # kept until FlowFRET ends: other programs read the files


@dataclass
class Sheet:
    """One figure: the SVG file, and a picture of it."""

    path: Path
    pixels: np.ndarray
    width_mm: float
    note: str = ""  # for the tile, where the figure is more than a drawing

    def image(self) -> QImage:
        img = np.ascontiguousarray(self.pixels)
        h, w = img.shape[:2]
        return QImage(img.data, w, h, 4 * w, QImage.Format.Format_RGBA8888).copy()


def new_folder() -> Path:
    folders.append(tempfile.TemporaryDirectory(prefix="FlowFRET_", ignore_cleanup_errors=True))
    return Path(folders[-1].name)


def write(fig, folder: Path, name: str, tie: link.Link | None = None, note: str = "") -> Sheet:
    """Write a figure as SVG. The name is made usable for a file, and different from the others.

    With ``tie`` the file says which plot it is, so that Panelwise updates the panel it has of it.
    """
    safe = export.file_name(name)
    path, k = folder / f"{safe}.svg", 2
    while path.exists():
        path, k = folder / f"{safe} ({k}).svg", k + 1
    pixels = export.pixels(fig, PICTURE_DPI)
    export.save_figure(fig, path)
    if tie is not None:
        link.mark(path, tie)
    return Sheet(path, pixels.copy(), 25.4 * fig.get_size_inches()[0], note)


class Tiles(QListWidget):
    def __init__(self, sheets: list[Sheet], parent=None):
        super().__init__(parent)
        self.sheets = sheets
        self.setViewMode(QListWidget.ViewMode.IconMode)
        self.setResizeMode(QListWidget.ResizeMode.Adjust)
        self.setMovement(QListWidget.Movement.Static)
        self.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.setDragEnabled(True)
        self.setDragDropMode(QAbstractItemView.DragDropMode.DragOnly)
        self.setIconSize(TILE)
        self.setGridSize(TILE + QSize(20, 36))
        self.setTextElideMode(Qt.TextElideMode.ElideMiddle)
        for s in sheets:
            it = QListWidgetItem(QIcon(QPixmap.fromImage(s.image())), s.path.stem)
            it.setToolTip(s.note or f"{s.path.stem}\nFull size: {s.width_mm:.0f} mm wide")
            self.addItem(it)
        self.setCurrentRow(0)

    def chosen(self) -> list[Sheet]:
        """The selected figures in the order shown."""
        return [self.sheets[r] for r in sorted(self.row(it) for it in self.selectedItems())]

    def files(self) -> QMimeData:
        data = QMimeData()
        data.setUrls([QUrl.fromLocalFile(str(s.path)) for s in self.chosen()])
        return data

    def startDrag(self, _actions) -> None:
        if not self.selectedItems():
            return
        drag = QDrag(self)
        drag.setMimeData(self.files())
        drag.setPixmap(self.selectedItems()[0].icon().pixmap(TILE / 2))
        drag.exec(Qt.DropAction.CopyAction)


class SendWindow(QDialog):
    """Stays in front of other programs, so that the figures can be dragged into them."""

    def __init__(self, sheets: list[Sheet]):
        # Without a parent it stays when FlowFRET is minimised to make room
        super().__init__(None, Qt.WindowType.Window | Qt.WindowType.WindowStaysOnTopHint
                         | Qt.WindowType.CustomizeWindowHint | Qt.WindowType.WindowTitleHint
                         | Qt.WindowType.WindowCloseButtonHint)  # fmt: skip
        self.setWindowTitle("Figures for Panelwise")
        self.tiles = Tiles(sheets)
        self.text = QLabel("Drag a figure onto the white page of a figure in Panelwise, or copy it and "
                           "paste it there. Axes, fits and text stay sharp lines. After a change, "
                           "send it again: Panelwise updates the panel it already has.")  # fmt: skip
        self.text.setWordWrap(True)
        self.size_note = QLabel(objectName="muted")
        self.size_note.setWordWrap(True)
        self.copy_button = QPushButton("Copy")
        self.copy_button.setToolTip("As a picture and SVG, to paste into Panelwise, Word or PowerPoint")
        self.copy_button.clicked.connect(self.copy)
        close = QPushButton("Close")
        close.clicked.connect(self.close)
        for b in (self.copy_button, close):
            b.setAutoDefault(False)
        row = QHBoxLayout()
        row.addWidget(self.copy_button)
        row.addStretch()
        row.addWidget(close)
        lay = QVBoxLayout(self)
        for w in (self.text, self.tiles, self.size_note):
            lay.addWidget(w, w is self.tiles)
        lay.addLayout(row)
        self.tiles.itemSelectionChanged.connect(self._chosen)
        self._chosen()
        across = min(len(sheets), 3)
        self.resize(across * self.tiles.gridSize().width() + 60, 340 if len(sheets) <= 3 else 500)

    def _chosen(self) -> None:
        now = self.tiles.chosen()
        self.copy_button.setEnabled(len(now) == 1)
        widths = sorted({round(s.width_mm) for s in now})
        if len(now) == 1 and now[0].note:
            self.size_note.setText(now[0].note)
            return
        self.size_note.setText(
            f"Panelwise fits it to a panel. For the size set here, make the panel {widths[0]} mm wide."
            if len(widths) == 1 else ""
        )  # fmt: skip

    def copy(self) -> None:
        if now := self.tiles.chosen():
            data = QMimeData()
            data.setImageData(now[0].image())
            data.setData("image/svg+xml", now[0].path.read_bytes())
            QApplication.clipboard().setMimeData(data)
