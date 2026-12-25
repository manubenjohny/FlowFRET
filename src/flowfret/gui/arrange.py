"""Dragging things to another place in a plot or gallery, with a line where they will go."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from PySide6.QtCore import QEvent, QObject, QPoint, QRect, Qt, QTimer
from PySide6.QtGui import QCursor
from PySide6.QtWidgets import QAbstractScrollArea, QApplication, QToolButton, QWidget

from .plots import ACCENT

EDGE, STEP = 28, 14  # near the edge of the view it scrolls


@dataclass
class Load:
    """What is dragged."""

    files: list
    whole: bool = False  # whole groups, not single files


@dataclass
class Place:
    beside: object  # a DataFile
    after: bool
    mark: QRect  # line that shows the place


class Carry(QObject):
    """Lets the person drag parts of ``source``, which lies in the scroll area ``area``.

    ``take(pos)`` gives the Load at a position, ``find(pos, load)`` the Place under the mouse
    or None, and ``drop(load, place)`` does the move.
    """

    def __init__(self, source: QWidget, area: QAbstractScrollArea, take: Callable, find: Callable,
                 drop: Callable):  # fmt: skip
        super().__init__(source)
        self.source, self.area = source, area
        self.take, self.find, self.drop = take, find, drop
        self.load: Load | None = None
        self.start, self.moving = QPoint(), False
        self.mark = QWidget(source)
        self.mark.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.mark.setStyleSheet(f"background: {ACCENT};")
        self.mark.hide()
        self.timer = QTimer(self, interval=40)
        self.timer.timeout.connect(self._scroll)
        source.installEventFilter(self)

    def eventFilter(self, _obj, ev) -> bool:
        kind = ev.type()
        if kind == QEvent.Type.MouseButtonPress and ev.button() == Qt.MouseButton.LeftButton:
            self.start, self.moving = ev.position().toPoint(), False
            self.load = self.take(self.start)
        elif kind == QEvent.Type.MouseMove and self.load and ev.buttons() & Qt.MouseButton.LeftButton:
            pos = ev.position().toPoint()
            if not self.moving and (pos - self.start).manhattanLength() >= QApplication.startDragDistance():
                self.moving = True
                self.source.setCursor(Qt.CursorShape.ClosedHandCursor)
                self.timer.start()
            if self.moving:
                self._show(pos)
            return True
        elif kind == QEvent.Type.MouseButtonRelease and self.load:
            load, moved = self.load, self.moving
            self.stop()
            if moved:
                if place := self.find(ev.position().toPoint(), load):
                    self.drop(load, place)
                return True
        return False

    def stop(self) -> None:
        self.load, self.moving = None, False
        self.timer.stop()
        self.mark.hide()
        self.source.unsetCursor()

    def _show(self, pos: QPoint) -> None:
        place = self.find(pos, self.load)
        self.mark.setVisible(place is not None)
        if place:
            self.mark.setGeometry(place.mark)
            self.mark.raise_()

    def _scroll(self) -> None:
        view = self.area.viewport()
        y = view.mapFromGlobal(QCursor.pos()).y()
        way = (y > view.height() - EDGE) - (y < EDGE)
        if way and self.moving:
            bar = self.area.verticalScrollBar()
            bar.setValue(bar.value() + way * STEP)
            self._show(self.source.mapFromGlobal(QCursor.pos()))


def menu_button(text: str, tip: str) -> QToolButton:
    b = QToolButton(text=text, toolTip=tip)
    b.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
    return b
