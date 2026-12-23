"""Draws the arrow and the tick used by the look of the window (src/flowfret/gui/images)."""

from pathlib import Path

from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QColor, QGuiApplication, QImage, QPainter, QPen, QPolygonF

SHAPES = {
    "arrow": ("#808080", 1.4, [(1.5, 3.5), (5, 7), (8.5, 3.5)]),
    "arrow_up": ("#808080", 1.4, [(1.5, 6.5), (5, 3), (8.5, 6.5)]),
    "check": ("#ffffff", 1.6, [(1.5, 5.2), (4, 7.7), (8.5, 2.5)]),
}

app = QGuiApplication([])
out = Path(__file__).parent.parent / "src/flowfret/gui/images"
out.mkdir(exist_ok=True)
for name, (color, width, points) in SHAPES.items():
    for scale in (1, 2, 3):
        img = QImage(10 * scale, 10 * scale, QImage.Format.Format_ARGB32)
        img.fill(Qt.GlobalColor.transparent)
        p = QPainter(img)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.scale(scale, scale)
        p.setPen(QPen(QColor(color), width, c=Qt.PenCapStyle.RoundCap, j=Qt.PenJoinStyle.RoundJoin))
        p.drawPolyline(QPolygonF([QPointF(*xy) for xy in points]))
        p.end()
        img.save(str(out / f"{name}{f'@{scale}x' if scale > 1 else ''}.png"))
