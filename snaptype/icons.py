"""Crisp vector icons drawn with QPainter (no external image assets)."""

from __future__ import annotations

from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QIcon,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
)


def _make_pixmap(size: int, paint, scale: int = 2) -> QPixmap:
    pixmap = QPixmap(size * scale, size * scale)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
    painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
    painter.scale(scale, scale)
    paint(painter, float(size))
    painter.end()
    pixmap.setDevicePixelRatio(float(scale))
    return pixmap


def _pen(color: QColor, width: float) -> QPen:
    pen = QPen(color, width)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    return pen


def _draw_crop(painter: QPainter, s: float, color: QColor, width: float = 1.9) -> None:
    painter.setPen(_pen(color, width * s / 20.0))
    painter.setBrush(Qt.BrushStyle.NoBrush)
    a, b = 0.16 * s, 0.84 * s
    arm = 0.27 * s
    for x, y, dx, dy in ((a, a, 1, 1), (b, a, -1, 1), (b, b, -1, -1), (a, b, 1, -1)):
        path = QPainterPath(QPointF(x, y + dy * arm))
        path.lineTo(x, y)
        path.lineTo(x + dx * arm, y)
        painter.drawPath(path)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(color)
    r = 0.07 * s
    painter.drawEllipse(QPointF(s / 2, s / 2), r, r)


def _draw_play(painter: QPainter, s: float, color: QColor) -> None:
    path = QPainterPath()
    path.moveTo(0.31 * s, 0.20 * s)
    path.lineTo(0.31 * s, 0.80 * s)
    path.lineTo(0.82 * s, 0.50 * s)
    path.closeSubpath()
    painter.setPen(_pen(color, 0.06 * s))
    painter.setBrush(color)
    painter.drawPath(path)


def _draw_pause(painter: QPainter, s: float, color: QColor) -> None:
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(color)
    painter.drawRoundedRect(QRectF(0.28 * s, 0.22 * s, 0.16 * s, 0.56 * s), 0.05 * s, 0.05 * s)
    painter.drawRoundedRect(QRectF(0.56 * s, 0.22 * s, 0.16 * s, 0.56 * s), 0.05 * s, 0.05 * s)


def _draw_eye(painter: QPainter, s: float, color: QColor, width: float = 1.9) -> None:
    painter.setPen(_pen(color, width * s / 20.0))
    painter.setBrush(Qt.BrushStyle.NoBrush)
    path = QPainterPath(QPointF(0.10 * s, 0.50 * s))
    path.quadTo(0.50 * s, 0.10 * s, 0.90 * s, 0.50 * s)
    path.quadTo(0.50 * s, 0.90 * s, 0.10 * s, 0.50 * s)
    painter.drawPath(path)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(color)
    painter.drawEllipse(QPointF(0.50 * s, 0.50 * s), 0.12 * s, 0.12 * s)


def _draw_bolt(painter: QPainter, s: float, color: QColor) -> None:
    points = [
        (0.57, 0.08), (0.24, 0.55), (0.45, 0.55), (0.40, 0.92),
        (0.77, 0.43), (0.54, 0.43),
    ]
    path = QPainterPath(QPointF(points[0][0] * s, points[0][1] * s))
    for x, y in points[1:]:
        path.lineTo(x * s, y * s)
    path.closeSubpath()
    painter.setPen(_pen(color, 0.05 * s))
    painter.setBrush(color)
    painter.drawPath(path)


def _draw_sliders(painter: QPainter, s: float, color: QColor, width: float = 1.9) -> None:
    pen = _pen(color, width * s / 20.0)
    rows = ((0.27, 0.64), (0.50, 0.36), (0.73, 0.58))
    radius = 0.085 * s
    for y_frac, knob_frac in rows:
        y = y_frac * s
        kx = knob_frac * s
        painter.setPen(pen)
        painter.drawLine(QPointF(0.13 * s, y), QPointF(kx - radius - 0.02 * s, y))
        painter.drawLine(QPointF(kx + radius + 0.02 * s, y), QPointF(0.87 * s, y))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(color)
        painter.drawEllipse(QPointF(kx, y), radius, radius)


def _draw_keyboard(painter: QPainter, s: float, color: QColor, width: float = 1.8) -> None:
    painter.setPen(_pen(color, width * s / 20.0))
    painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.drawRoundedRect(QRectF(0.10 * s, 0.25 * s, 0.80 * s, 0.50 * s), 0.10 * s, 0.10 * s)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(color)
    for row_y, cols in ((0.39, (0.26, 0.40, 0.54, 0.68)), (0.50, (0.26, 0.40, 0.54, 0.68))):
        for cx in cols:
            painter.drawEllipse(QPointF(cx * s, row_y * s), 0.038 * s, 0.038 * s)
    painter.drawRoundedRect(QRectF(0.34 * s, 0.60 * s, 0.32 * s, 0.05 * s), 0.025 * s, 0.025 * s)


def _draw_search(painter: QPainter, s: float, color: QColor, width: float = 2.0) -> None:
    painter.setPen(_pen(color, width * s / 20.0))
    painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.drawEllipse(QPointF(0.44 * s, 0.44 * s), 0.25 * s, 0.25 * s)
    painter.drawLine(QPointF(0.63 * s, 0.63 * s), QPointF(0.84 * s, 0.84 * s))


_ICONS = {
    "crop": lambda p, s, c: _draw_crop(p, s, c),
    "play": _draw_play,
    "pause": _draw_pause,
    "eye": _draw_eye,
    "bolt": _draw_bolt,
    "sliders": _draw_sliders,
    "keyboard": _draw_keyboard,
    "search": _draw_search,
}


def icon_pixmap(name: str, color: str = "#6A4BFF", size: int = 18) -> QPixmap:
    color_obj = QColor(color)
    draw = _ICONS.get(name, _draw_crop)
    return _make_pixmap(size, lambda p, s: draw(p, s, color_obj))


def icon(name: str, color: str = "#6A4BFF", size: int = 18) -> QIcon:
    return QIcon(icon_pixmap(name, color, size))


def draw_logo(painter: QPainter, size: float) -> None:
    """Rounded purple tile with snap corners and a white T."""
    rect = QRectF(0, 0, size, size)
    path = QPainterPath()
    path.addRoundedRect(rect, size * 0.28, size * 0.28)
    gradient = QLinearGradient(0, 0, size, size)
    gradient.setColorAt(0.0, QColor("#9073FF"))
    gradient.setColorAt(0.55, QColor("#6A4BFF"))
    gradient.setColorAt(1.0, QColor("#4C2EDB"))
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QBrush(gradient))
    painter.drawPath(path)

    # Soft highlight in the top-right corner.
    painter.save()
    painter.setClipPath(path)
    painter.setBrush(QColor(255, 255, 255, 24))
    painter.drawEllipse(QPointF(size * 0.86, size * 0.10), size * 0.42, size * 0.42)
    painter.setBrush(QColor(255, 255, 255, 12))
    painter.drawEllipse(QPointF(size * 0.05, size * 0.98), size * 0.36, size * 0.36)
    painter.restore()

    # Snap corners.
    white = QColor("#FFFFFF")
    inset = 0.16 * size
    far = 0.84 * size
    arm = 0.13 * size
    pen = QPen(white, size * 0.055)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    painter.setPen(pen)
    painter.setBrush(Qt.BrushStyle.NoBrush)
    for x, y, dx, dy in (
        (inset, inset, 1, 1),
        (far, inset, -1, 1),
        (far, far, -1, -1),
        (inset, far, 1, -1),
    ):
        p = QPainterPath(QPointF(x, y + dy * arm))
        p.lineTo(x, y)
        p.lineTo(x + dx * arm, y)
        painter.drawPath(p)

    # Letter T.
    font = QFont("Segoe UI")
    font.setPixelSize(int(round(size * 0.46)))
    font.setWeight(QFont.Weight.Bold)
    painter.setFont(font)
    painter.setPen(white)
    painter.drawText(rect.adjusted(0, -size * 0.015, 0, 0), Qt.AlignmentFlag.AlignCenter, "T")


def logo_pixmap(size: int = 42) -> QPixmap:
    return _make_pixmap(size, draw_logo)
