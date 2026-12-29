"""Full-screen dimmed overlay(s) for drag-selecting a screen region."""

from __future__ import annotations

import time

import numpy as np
from PyQt6.QtCore import QObject, QPointF, QRectF, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import (
    QColor,
    QCursor,
    QFont,
    QFontMetrics,
    QImage,
    QPainter,
    QPainterPath,
    QPen,
)
from PyQt6.QtWidgets import QApplication, QWidget

from .region import Region
from .theme import FONT_LATIN, FONT_UI
from .winutil import PhysicalMonitor, list_physical_monitors, logical_rect_to_region


def _grab_monitor(monitor: PhysicalMonitor) -> QImage:
    """Freeze the monitor's current content as a QImage (physical pixels)."""
    try:
        import mss

        screenshotter = mss.MSS() if hasattr(mss, "MSS") else mss.mss()
        with screenshotter as sct:
            shot = sct.grab(
                {"left": monitor.left, "top": monitor.top, "width": monitor.width, "height": monitor.height}
            )
        raw = np.asarray(shot)
        height, width = raw.shape[:2]
        image = QImage(raw.data, width, height, width * 4, QImage.Format.Format_ARGB32).copy()
        return image.convertToFormat(QImage.Format.Format_RGB32)
    except Exception:
        return QImage()


class ScreenOverlay(QWidget):
    """One overlay window per physical monitor."""

    finished = pyqtSignal(object, bool)  # (Region | None, cancelled)

    HINT = "拖动框选一个单词   ·   松开完成   ·   Esc 取消"

    def __init__(self, screen, monitor: PhysicalMonitor, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.screen = screen
        self.monitor = monitor
        self._bg = _grab_monitor(monitor)
        self._origin: QPointF | None = None
        self._current: QPointF | None = None
        self._cursor: QPointF | None = None
        self._dragging = False
        self._done = False
        self._message = ""
        self._message_until = 0.0

        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setGeometry(screen.geometry())

    # ------------------------------------------------------------------ helpers

    def _clamp(self, point: QPointF) -> QPointF:
        return QPointF(
            max(0.0, min(float(self.width()), point.x())),
            max(0.0, min(float(self.height()), point.y())),
        )

    def _selection(self) -> QRectF | None:
        if self._origin is None or self._current is None:
            return None
        return QRectF(self._origin, self._current).normalized()

    def _show_message(self, text: str, duration_ms: int = 1300) -> None:
        self._message = text
        self._message_until = time.perf_counter() + duration_ms / 1000.0
        QTimer.singleShot(duration_ms + 30, self._expire_message)
        self.update()

    def _expire_message(self) -> None:
        if self._message and time.perf_counter() >= self._message_until:
            self._message = ""
            self.update()

    def _cancel(self) -> None:
        if self._done:
            return
        self._done = True
        self.finished.emit(None, True)

    # -------------------------------------------------------------------- paint

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt API
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        widget_rect = QRectF(self.rect())

        if self._bg.isNull():
            painter.fillRect(widget_rect, QColor("#17132B"))
        else:
            painter.drawImage(widget_rect, self._bg)
        painter.fillRect(widget_rect, QColor(11, 8, 27, 140))

        selection = self._selection()
        if self._dragging and selection is not None and selection.width() > 0.5 and selection.height() > 0.5:
            dpr = self.screen.devicePixelRatio() or 1.0
            source = QRectF(
                selection.x() * dpr,
                selection.y() * dpr,
                selection.width() * dpr,
                selection.height() * dpr,
            )
            if not self._bg.isNull():
                source = source.intersected(QRectF(self._bg.rect()))
                painter.drawImage(selection, self._bg, source)

            # Crisp double border: white hairline inside, purple outside.
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(QColor(255, 255, 255, 190), 1.0))
            painter.drawRect(selection.adjusted(0.75, 0.75, -0.75, -0.75))
            painter.setPen(QPen(QColor("#8366FF"), 2.4))
            painter.drawRect(selection)

            # Corner handles.
            handle = 5.0
            painter.setPen(QPen(QColor("#6A4BFF"), 1.6))
            painter.setBrush(QColor("#FFFFFF"))
            for point in (
                selection.topLeft(),
                selection.topRight(),
                selection.bottomLeft(),
                selection.bottomRight(),
            ):
                painter.drawRoundedRect(
                    QRectF(point.x() - handle, point.y() - handle, handle * 2, handle * 2), 2.5, 2.5
                )

            # Physical pixel size label.
            phys_w = int(round(selection.width() * dpr))
            phys_h = int(round(selection.height() * dpr))
            size_text = f"{phys_w} × {phys_h} px"
            font = QFont(FONT_LATIN)
            font.setPixelSize(13)
            font.setWeight(QFont.Weight.DemiBold)
            metrics = QFontMetrics(font)
            text_w = metrics.horizontalAdvance(size_text)
            pill_w = text_w + 22
            pill_h = 27.0
            center_x = selection.center().x()
            x = max(8.0, min(float(self.width()) - pill_w - 8.0, center_x - pill_w / 2))
            if selection.top() >= pill_h + 18:
                y = selection.top() - pill_h - 10
            else:
                y = min(float(self.height()) - pill_h - 8, selection.bottom() + 10)
            pill_rect = QRectF(x, y, pill_w, pill_h)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor("#6A4BFF"))
            painter.drawRoundedRect(pill_rect, 9, 9)
            painter.setFont(font)
            painter.setPen(QColor("#FFFFFF"))
            painter.drawText(pill_rect, Qt.AlignmentFlag.AlignCenter, size_text)

        # Crosshair guides while moving before a drag starts.
        if not self._dragging and self._cursor is not None and self._origin is None:
            pen = QPen(QColor(255, 255, 255, 90), 1.0)
            painter.setPen(pen)
            painter.drawLine(QPointF(0, self._cursor.y()), QPointF(self.width(), self._cursor.y()))
            painter.drawLine(QPointF(self._cursor.x(), 0), QPointF(self._cursor.x(), self.height()))

        # Top hint / error capsule.
        message_active = bool(self._message) and time.perf_counter() < self._message_until
        text = self._message if message_active else self.HINT
        font = QFont(FONT_UI)
        font.setPixelSize(14)
        font.setWeight(QFont.Weight.DemiBold)
        metrics = QFontMetrics(font)
        text_w = metrics.horizontalAdvance(text)
        pill_w = min(float(self.width()) - 24.0, text_w + 34.0)
        pill_h = 38.0
        pill_rect = QRectF((self.width() - pill_w) / 2.0, 30.0, pill_w, pill_h)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#FDEBEC") if message_active else QColor(24, 19, 46, 225))
        painter.drawRoundedRect(pill_rect, 12, 12)
        painter.setFont(font)
        painter.setPen(QColor("#C9343B") if message_active else QColor("#FFFFFF"))
        painter.drawText(pill_rect, Qt.AlignmentFlag.AlignCenter, text)
        painter.end()

    # ------------------------------------------------------------------- events

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        self.raise_()
        self.activateWindow()
        self.setFocus(Qt.FocusReason.ActiveWindowFocusReason)

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            point = self._clamp(event.position())
            self._origin = point
            self._current = point
            self._cursor = point
            self._dragging = True
            self.update()
        elif event.button() == Qt.MouseButton.RightButton:
            self._cancel()

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        point = self._clamp(event.position())
        self._cursor = point
        if self._dragging:
            self._current = point
        self.update()

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if event.button() != Qt.MouseButton.LeftButton or not self._dragging:
            return
        self._current = self._clamp(event.position())
        self._dragging = False
        selection = self._selection()
        if selection is None:
            self._origin = None
            self._current = None
            self.update()
            return

        dpr = self.screen.devicePixelRatio() or 1.0
        phys_w = selection.width() * dpr
        phys_h = selection.height() * dpr
        if phys_w < 14 or phys_h < 14:
            self._origin = None
            self._current = None
            self._show_message("选区太小了，请拖大一点再松开")
            self.update()
            return

        region: Region | None = logical_rect_to_region(
            self.screen.name(),
            self.monitor,
            (selection.x(), selection.y(), selection.width(), selection.height()),
            dpr,
            (self.width(), self.height()),
        )
        if region is None:
            self._origin = None
            self._current = None
            self._show_message("这个位置无法框选，请重新拖动")
            self.update()
            return
        if self._done:
            return
        self._done = True
        self.finished.emit(region, False)

    def keyPressEvent(self, event) -> None:  # noqa: N802
        if event.key() == Qt.Key.Key_Escape:
            self._cancel()
        else:
            super().keyPressEvent(event)

    def leaveEvent(self, event) -> None:  # noqa: N802
        self._cursor = None
        self.update()
        super().leaveEvent(event)


class RegionSelector(QObject):
    """Owns one overlay per screen and emits the chosen physical region."""

    selected = pyqtSignal(object)
    cancelled = pyqtSignal()

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._overlays: list[ScreenOverlay] = []
        self._active = False

    @property
    def active(self) -> bool:
        return self._active

    def start(self) -> bool:
        if self._active:
            return True
        physical = {m.name: m for m in list_physical_monitors()}
        overlays: list[ScreenOverlay] = []
        for screen in QApplication.screens():
            monitor = physical.get(screen.name())
            if monitor is None:
                continue
            overlay = ScreenOverlay(screen, monitor)
            overlay.finished.connect(self._on_finished)
            overlays.append(overlay)
        if not overlays:
            return False
        self._overlays = overlays
        self._active = True
        for overlay in overlays:
            overlay.show()
        cursor_pos = QCursor.pos()
        active = next((o for o in overlays if o.geometry().contains(cursor_pos)), overlays[0])
        QTimer.singleShot(0, lambda: self._focus_overlay(active))
        return True

    @staticmethod
    def _focus_overlay(overlay: ScreenOverlay) -> None:
        try:
            overlay.raise_()
            overlay.activateWindow()
            overlay.setFocus(Qt.FocusReason.ActiveWindowFocusReason)
        except RuntimeError:
            pass

    def cancel(self) -> None:
        self._on_finished(None, True)

    def _on_finished(self, region, cancelled: bool) -> None:
        if not self._active:
            return
        self._active = False
        overlays, self._overlays = self._overlays, []
        for overlay in overlays:
            try:
                overlay.finished.disconnect()
            except Exception:
                pass
            overlay.hide()
            overlay.close()
        if cancelled or region is None:
            self.cancelled.emit()
        else:
            self.selected.emit(region)
