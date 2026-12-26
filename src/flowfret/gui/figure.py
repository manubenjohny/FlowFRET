"""Window that sets up a figure before it is exported, with a preview."""

from __future__ import annotations

from collections.abc import Sequence
from copy import deepcopy
from dataclasses import replace

import numpy as np
from PySide6.QtCore import QSize, Qt, QTimer
from PySide6.QtGui import QColor, QFont, QIcon, QImage, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)  # fmt: skip

from ..core import export
from ..core.experiment import DataFile
from ..core.settings import FigureSettings
from .controls import ColorBox
from .forms import NumberEdit, button_box

SHOWN = 2  # files in the preview of a page with all files
QUALITY = {300: "300 dpi, small file", 600: "600 dpi", 1200: "1200 dpi, for print"}
STYLES = {"dots": "Dots", "density": "Density", "contours": "Contours"}


class Preview(QLabel):
    """A picture that always fits its place."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(560, 300)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setStyleSheet("background: white; color: #333333;")  # figures are on white paper
        self.picture = QPixmap()

    def show_picture(self, picture: QPixmap) -> None:
        self.picture = picture
        self._fit()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._fit()

    def _fit(self) -> None:
        if self.picture.isNull():
            return
        ratio = self.devicePixelRatioF()
        fitted = self.picture.scaled(
            self.size() * ratio,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        fitted.setDevicePixelRatio(ratio)
        self.setPixmap(fitted)


class ExportFigureDialog(QDialog):
    """Starts from the look on the screen and the figure settings used last.

    ``look`` and ``figure`` are copies: the screen and the settings stay as they are until the
    caller takes them over.
    """

    def __init__(self, study, chosen: Sequence[DataFile], files: Sequence[DataFile], xlim, ylim, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Export figure")
        self.study, self.chosen, self.files = study, list(chosen), list(files)
        self.look, self.figure = deepcopy(study.settings.plot), deepcopy(study.settings.figure)
        self._busy = True
        self.timer = QTimer(self, singleShot=True, interval=250)
        self.timer.timeout.connect(self.draw)

        self.form = QFormLayout()
        self.form.setVerticalSpacing(7)
        self.form.setHorizontalSpacing(14)
        self._figure_rows(xlim, ylim)
        self._axis_rows()
        self._text_rows()
        self._cell_rows()
        self._fit_rows()

        sheet = QWidget()
        side = QVBoxLayout(sheet)
        side.setContentsMargins(0, 0, 10, 0)
        side.addLayout(self.form)
        side.addStretch()
        scroll = QScrollArea(widgetResizable=True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidget(sheet)
        scroll.setFixedWidth(sheet.sizeHint().width() + scroll.verticalScrollBar().sizeHint().width() + 6)

        self.preview = Preview()
        self.note = QLabel()
        self.note.setWordWrap(True)
        right = QVBoxLayout()
        right.addWidget(self.preview, 1)
        right.addWidget(self.note)
        top = QHBoxLayout()
        top.setSpacing(16)
        top.addWidget(scroll)
        top.addLayout(right, 1)
        lay = QVBoxLayout(self)
        lay.addLayout(top, 1)
        box = button_box(self, "Export…")
        self.send = False  # to another program instead of a file
        self.send_button = box.addButton("To Panelwise…", QDialogButtonBox.ButtonRole.ActionRole)
        self.send_button.setToolTip("Opens a small window with the plots, to drag into Panelwise. "
                                    "EA and ED of a file are separate there")  # fmt: skip
        self.send_button.clicked.connect(self._send)
        reset = box.addButton("Standard values", QDialogButtonBox.ButtonRole.ResetRole)
        reset.setToolTip("Axes of 4 × 3 cm, lines of 0.5 points, 1200 dpi; cells as on screen")
        reset.clicked.connect(self.reset)
        lay.addWidget(box)
        room = self.screen().availableSize()
        self.resize(min(1180, room.width() - 60), min(sheet.sizeHint().height() + 110, room.height() - 80))
        self.show_values()
        self.draw()

    # --- rows ------------------------------------------------------------------------
    def _heading(self, text: str) -> None:
        label = QLabel(text)
        font = QFont(label.font())
        font.setBold(True)
        label.setFont(font)
        label.setContentsMargins(0, 8, 0, 0)
        self.form.addRow(label)

    def _row(self, name: str, *widgets) -> None:
        row = QHBoxLayout()
        row.setSpacing(6)
        for w in widgets:
            row.addWidget(QLabel(w) if isinstance(w, str) else w)
        row.addStretch()
        self.form.addRow(name, row)

    def _number(self, place, key: str, low: float, high: float, step: float, unit: str = "", zero: str = ""):
        """Box for a number of ``look`` or ``figure``; ``zero`` is shown in place of the lowest value."""
        digits = 2 if step < 0.1 else 1
        box = QDoubleSpinBox(minimum=low, maximum=high, singleStep=step, decimals=digits)
        box.setSuffix(f" {unit}" if unit else "")
        box.setSpecialValueText(zero)
        box.setFixedWidth(88)
        box.valueChanged.connect(lambda v: self._set(place, key, v))
        self.boxes[key] = box
        return box

    def _tick(self, place, key: str, text: str) -> QCheckBox:
        box = QCheckBox(text)
        box.toggled.connect(lambda on: self._set(place, key, on))
        self.ticks[key] = box
        return box

    def _figure_rows(self, xlim, ylim) -> None:
        self.boxes: dict[str, QDoubleSpinBox] = {}
        self.ticks: dict[str, QCheckBox] = {}
        self.what = QComboBox()
        self.what.addItem(f"Selected files ({len(self.chosen)}), EA and ED of each", "each")
        for side, name in (("ea", "EA"), ("ed", "ED")):
            self.what.addItem(f"All files ({len(self.files)}) on one page, {name}", side)
        self.what.currentIndexChanged.connect(self.changed)
        self.form.addRow("Figure", self.what)
        self.style_box = QComboBox()
        self.style_box.addItems(export.STYLES)
        self.style_box.setToolTip("Sets the options under Cells. They can be changed afterwards.")
        self.style_box.activated.connect(self._preset)
        self.form.addRow("Style", self.style_box)
        self.edits = [NumberEdit(float(f"{v:.3g}")) for v in (*xlim, *ylim)]
        for e in self.edits:
            e.setFixedWidth(88)
            e.changed.connect(self.changed)

    def _axis_rows(self) -> None:
        self._heading("Axes")
        size = self._number("figure", "width", 1, 30, 0.5), self._number("figure", "height", 1, 30, 0.5, "cm")
        self._row("Width × height", size[0], "×", size[1])
        self._row("Free partner", self.edits[0], "to", self.edits[1])
        self._row("FRET efficiency", self.edits[2], "to", self.edits[3])
        steps = [
            self._number("figure", "x_step", 0, 1e7, 10_000, zero="auto"),
            self._number("figure", "y_step", 0, 1, 0.05, zero="auto"),
        ]
        steps[0].setDecimals(0)
        for box in steps:
            box.setToolTip("Distance between the numbers of the axis")
        self._row("Numbers every", steps[0], "and", steps[1])
        self._row("Line thickness", self._number("figure", "axis_line", 0.05, 5, 0.05, "pt"),
                  self._tick("figure", "round_ends", "Round ends"))  # fmt: skip
        self._row("Tick length", self._number("figure", "tick_length", 0, 15, 0.5, "pt", "none"),
                  self._tick("look", "log_x", "Log concentration"))  # fmt: skip

    def _text_rows(self) -> None:
        self._heading("Text")
        self.fonts = QComboBox()
        self.fonts.addItems(export.fonts())
        self.fonts.activated.connect(lambda _i: self._set("figure", "font", self.fonts.currentText()))
        self.form.addRow("Font", self.fonts)
        self._row("Titles and numbers", self._number("figure", "label_size", 3, 30, 0.5, "pt"), "and",
                  self._number("figure", "number_size", 3, 30, 0.5, "pt"))  # fmt: skip
        self._row("", self._tick("figure", "names", "File names above the plots"))

    def _cell_rows(self) -> None:
        self._heading("Cells")
        self.styles = QComboBox()
        for key, text in STYLES.items():
            self.styles.addItem(text, key)
        self.styles.activated.connect(self._style)
        self.colors = ColorBox(self.look.colormap)
        self.colors.setToolTip("Colours from sparse to crowded, for density and contours")
        self.colors.activated.connect(lambda _i: self._set("look", "colormap", self.colors.currentData()))
        self.form.addRow("Drawn as", self.styles)
        self.form.addRow("Colours", self.colors)
        self.quality = QComboBox()
        for dpi, text in QUALITY.items():
            self.quality.addItem(text, dpi)
        self.quality.setToolTip(
            "Of the picture of the cells. Axes, fit and text stay sharp lines in PDF and SVG."
        )
        self.quality.activated.connect(lambda _i: self._set("figure", "dpi", self.quality.currentData()))
        self.form.addRow("Image quality", self.quality)
        self._row("Dot size", self._number("look", "dot_size", 0.1, 10, 0.1, "pt"))
        self._row("Opacity", self._number("look", "opacity", 0, 100, 5, "%"))
        extras = ("norm_x", "X-normalised"), ("lines", "Contour lines"), ("medians", "Medians")
        self._row("", *(self._tick("look", key, text) for key, text in extras))

    def _fit_rows(self) -> None:
        self._heading("Fit")
        self.color = QPushButton()
        self.color.setIconSize(QSize(28, 12))
        self.color.setToolTip("Colour of the fit")
        self.color.clicked.connect(self._pick_color)
        self._row("Line thickness", self._number("figure", "fit_line", 0, 10, 0.05, "pt", "none"), self.color,
                  self._tick("look", "kd_band", "Kd range shaded"))  # fmt: skip

    # --- values ----------------------------------------------------------------------
    def _opacity_key(self) -> str:
        return "opacity" if self.look.style == "dots" else "density_opacity"

    def show_values(self) -> None:
        self._busy = True
        for key, box in self.boxes.items():
            if key == "opacity":
                box.setValue(100 * getattr(self.look, self._opacity_key()))
            elif key == "dot_size":
                box.setValue(self.look.dot_size * export.DOT)
            else:
                box.setValue(getattr(self.figure, key))
        for key, box in self.ticks.items():
            box.setChecked(getattr(self.figure if hasattr(self.figure, key) else self.look, key))
        self.boxes["dot_size"].setEnabled(self.look.style != "contours")
        self.colors.setEnabled(self.look.style != "dots")
        self.styles.setCurrentIndex(max(self.styles.findData(self.look.style), 0))
        self.colors.choose(self.look.colormap)
        if self.quality.findData(self.figure.dpi) < 0:  # another number from the settings file
            self.quality.addItem(f"{self.figure.dpi} dpi", self.figure.dpi)
        self.quality.setCurrentIndex(self.quality.findData(self.figure.dpi))
        self.fonts.setCurrentIndex(max(self.fonts.findText(self.figure.font), 0))
        patch = QPixmap(28, 12)
        patch.fill(QColor(self.figure.fit_color))
        self.color.setIcon(QIcon(patch))
        self._busy = False

    def _set(self, place: str, key: str, value) -> None:
        if self._busy:
            return
        if key == "opacity":
            key, value = self._opacity_key(), value / 100
        elif key == "dot_size":
            value /= export.DOT
        setattr(getattr(self, place), key, value)
        self.changed()

    def _style(self, _i: int) -> None:
        self.look.style = self.styles.currentData()
        self.show_values()
        self.changed()

    def _preset(self, _i: int) -> None:
        self.look = replace(export.look_of(self.study.settings.plot, self.style_box.currentText()))
        self.show_values()
        self.changed()

    def _pick_color(self) -> None:
        c = QColorDialog.getColor(QColor(self.figure.fit_color), self, "Colour of the fit")
        if c.isValid():
            self.figure.fit_color = c.name()
            self.show_values()
            self.changed()

    def reset(self) -> None:
        self.figure = FigureSettings()
        self.style_box.setCurrentIndex(0)
        self._preset(0)

    def limits(self):
        v = [e.value() for e in self.edits]
        return (v[0], v[1]), (v[2], v[3])

    def _limits_ok(self) -> bool:
        (x0, x1), (y0, y1) = self.limits()
        return x1 > x0 and y1 > y0

    # --- preview ---------------------------------------------------------------------
    def changed(self, *_args) -> None:
        if not self._busy:
            self.timer.start()

    def draw(self) -> None:
        """The first files, with fewer cells and pixels than the export."""
        what = self.what.currentData()
        files = self.chosen[:1] if what == "each" else self.files[:SHOWN]
        if not files or not self._limits_ok():
            self.preview.show_picture(QPixmap())
            text = (
                "Select files in the list first."
                if not files
                else "Each range needs the smaller number first."
            )
            self.preview.setText(text)
            self.note.setText("")
            return
        options = {"dpi": 250, "limit": 100_000, "figure": self.figure}
        if what == "each":
            fig = export.figure_file(self.study, files[0], self.look, *self.limits(), **options)
        else:
            fig = export.figure_all(
                self.study, files, what, self.look, *self.limits(), total=len(self.files), **options
            )
        img = np.ascontiguousarray(export.pixels(fig, 250))
        h, w = img.shape[:2]
        self.preview.show_picture(
            QPixmap.fromImage(QImage(img.data, w, h, 4 * w, QImage.Format.Format_RGBA8888).copy())
        )
        total = len(self.chosen if what == "each" else self.files)
        first = "file" if len(files) == 1 else f"{len(files)} files"
        text = f"Preview of the first {first} of {total}, enlarged."
        self.note.setText(text if total > len(files) else "Preview, enlarged.")

    def _send(self) -> None:
        self.send = True
        self.accept()

    def accept(self) -> None:
        for e in self.edits:
            e._commit()
        if self._limits_ok():
            self.timer.stop()
            super().accept()
        else:
            self.send = False
            QMessageBox.warning(self, "Export figure", "Each range needs the smaller number first.")
