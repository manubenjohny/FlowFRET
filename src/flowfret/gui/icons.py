"""Line icons of the toolbar, drawn on a 16 x 16 field in the colour of the text."""

from __future__ import annotations

from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPainterPath, QPen, QPixmap

from .theme import color

WIDTH = 19  # the rest is air before the text

# Lines are lists of points; ("o", x, y, r) is a circle and ("c", points) a smooth curve
SHAPES = {
    "load": [[(1.5, 13), (1.5, 3), (6, 3), (7.5, 5), (14.5, 5), (14.5, 13), (1.5, 13)]],
    "gate": [[(3, 12.5), (2, 5.5), (8, 2), (14, 6), (11.5, 13.5), (3, 12.5)], ("o", 7.8, 8, 1)],
    "calibrate": [[(1.5, 4.5), (8.5, 4.5)], [(12.5, 4.5), (14.5, 4.5)], ("o", 10.5, 4.5, 2),
                  [(1.5, 11.5), (3.5, 11.5)], [(7.5, 11.5), (14.5, 11.5)], ("o", 5.5, 11.5, 2)],
    "one": [[(2, 1.5), (2, 14), (14.5, 14)],
            ("c", [(2, 14), (4, 5.5), (8, 5), (14.5, 4.5)])],
    "fit": [[(2, 1.5), (2, 14), (14.5, 14)],
            ("c", [(2, 14), (3, 3.5), (7, 3), (14.5, 2.5)]),
            ("c", [(2, 14), (4, 7), (8, 6.5), (14.5, 6)]),
            ("c", [(2, 14), (6, 10.5), (10, 10), (14.5, 9.5)])],
    "report": [[(3, 1.5), (9.5, 1.5), (13, 5), (13, 14.5), (3, 14.5), (3, 1.5)],
               [(9.5, 1.5), (9.5, 5), (13, 5)],
               [(5.5, 8.5), (10.5, 8.5)], [(5.5, 11.5), (10.5, 11.5)]],
    "open": [[(1.5, 13), (1.5, 3), (6, 3), (7.5, 5), (13, 5), (13, 7.5)],
             [(1.5, 13), (4, 7.5), (15, 7.5), (12.5, 13), (1.5, 13)]],
    "save": [[(2, 2), (11.5, 2), (14, 4.5), (14, 14), (2, 14), (2, 2)],
             [(5, 2), (5, 5.5), (10.5, 5.5), (10.5, 2)],
             [(4.5, 14), (4.5, 9), (11.5, 9), (11.5, 14)]],
    "undo": [[(5.5, 2.5), (2, 6), (5.5, 9.5)], ("c", [(2, 6), (15.5, 4.5), (15.5, 14), (6.5, 13.5)])],
    "redo": [[(10.5, 2.5), (14, 6), (10.5, 9.5)], ("c", [(14, 6), (0.5, 4.5), (0.5, 14), (9.5, 13.5)])],
    "figure": [[(1.5, 2.5), (14.5, 2.5), (14.5, 13.5), (1.5, 13.5), (1.5, 2.5)], ("o", 5, 6, 1.2),
               [(1.5, 12), (6, 8.5), (8.5, 10.5), (11.5, 6.5), (14.5, 10)]],
    "settings": [("o", 8, 8, 2.4), ("o", 8, 8, 5),
                 *([(8 + 5 * x, 8 + 5 * y), (8 + 7 * x, 8 + 7 * y)] for x, y in (
                     (1, 0), (0.707, 0.707), (0, 1), (-0.707, 0.707), (-1, 0), (-0.707, -0.707), (0, -1),
                     (0.707, -0.707)))],
}  # fmt: skip


def _path(name: str) -> QPainterPath:
    path = QPainterPath()
    if name == "all":  # a filled triangle
        path.moveTo(4, 2.5)
        path.lineTo(13, 8)
        path.lineTo(4, 13.5)
        path.closeSubpath()
        return path
    for s in SHAPES[name]:
        if s[0] == "o":
            path.addEllipse(QPointF(s[1], s[2]), s[3], s[3])
        elif s[0] == "c":
            a, b, c, d = (QPointF(*xy) for xy in s[1])
            path.moveTo(a)
            path.cubicTo(b, c, d)
        else:
            path.moveTo(*s[0])
            for xy in s[1:]:
                path.lineTo(*xy)
    return path


def icon(name: str, normal: str = "text") -> QIcon:
    """``normal`` is a colour of the theme, or any other colour. Disabled icons are pale."""
    out = QIcon()
    for mode, ink in ((QIcon.Mode.Normal, normal), (QIcon.Mode.Disabled, "faint")):
        for scale in (1, 1.25, 1.5, 2, 3):
            pix = QPixmap(round(WIDTH * scale), round(16 * scale))
            pix.fill(Qt.GlobalColor.transparent)
            p = QPainter(pix)
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            p.scale(scale, scale)
            shade = QColor(ink if ink.startswith("#") else color(ink))
            pen = QPen(shade, 1.2, c=Qt.PenCapStyle.RoundCap, j=Qt.PenJoinStyle.RoundJoin)
            if name == "all":
                p.fillPath(_path(name), shade)
            else:
                p.strokePath(_path(name), pen)
            p.end()
            pix.setDevicePixelRatio(scale)
            out.addPixmap(pix, mode)
    return out
