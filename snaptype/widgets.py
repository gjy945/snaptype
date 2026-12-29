"""Reusable Qt widgets for the SnapType control panel."""

from __future__ import annotations

from PyQt6.QtCore import QPointF, QRectF, QSize, Qt, pyqtSignal
from PyQt6.QtGui import (
    QColor,
    QFont,
    QFontMetrics,
    QImage,
    QPainter,
    QPainterPath,
    QPen,
)
from PyQt6.QtWidgets import (
    QFrame,
    QGraphicsDropShadowEffect,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from . import icons
from .theme import DANGER, PRIMARY, PRIMARY_SOFT, SUCCESS, ui_font


def apply_card_shadow(widget: QWidget, blur: int = 28, dy: int = 8, alpha: int = 24) -> None:
    effect = QGraphicsDropShadowEffect(widget)
    effect.setBlurRadius(blur)
    effect.setOffset(0, dy)
    effect.setColor(QColor(58, 38, 128, alpha))
    widget.setGraphicsEffect(effect)


class Card(QFrame):
    """White rounded card with a soft purple-tinted shadow."""

    def __init__(
        self,
        parent: QWidget | None = None,
        margins: tuple[int, int, int, int] = (20, 18, 20, 18),
        spacing: int = 12,
        shadow: bool = True,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("card")
        self.body = QVBoxLayout(self)
        self.body.setContentsMargins(*margins)
        self.body.setSpacing(spacing)
        if shadow:
            apply_card_shadow(self)


class IconBadge(QLabel):
    def __init__(
        self,
        icon_name: str,
        color: str = PRIMARY,
        bg: str = PRIMARY_SOFT,
        size: int = 30,
        icon_size: int = 17,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setFixedSize(size, size)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        radius = max(8, int(size * 0.32))
        self.setStyleSheet(
            f"QLabel {{ background-color: {bg}; border: none; border-radius: {radius}px; }}"
        )
        self.setPixmap(icons.icon_pixmap(icon_name, color, icon_size))


def section_header(
    icon_name: str,
    title: str,
    subtitle: str = "",
    tint_bg: str = PRIMARY_SOFT,
    tint_icon: str = PRIMARY,
    right_widget: QWidget | None = None,
) -> QWidget:
    row = QWidget()
    row.setFixedHeight(38)
    row.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
    layout = QHBoxLayout(row)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(10)
    layout.addWidget(IconBadge(icon_name, tint_icon, tint_bg))
    text_col = QVBoxLayout()
    text_col.setContentsMargins(0, 0, 0, 0)
    text_col.setSpacing(1)
    title_label = QLabel(title)
    title_label.setObjectName("sectionTitle")
    text_col.addWidget(title_label)
    if subtitle:
        sub_label = QLabel(subtitle)
        sub_label.setObjectName("sectionSub")
        text_col.addWidget(sub_label)
    layout.addLayout(text_col)
    layout.addStretch(1)
    if right_widget is not None:
        layout.addWidget(right_widget, 0, Qt.AlignmentFlag.AlignVCenter)
    return row


class PillLabel(QLabel):
    """Small rounded status/counter pill. Variants: neutral, primary, success, amber, danger, dark."""

    def __init__(self, text: str = "", variant: str = "neutral", parent: QWidget | None = None) -> None:
        super().__init__(text, parent)
        self.setObjectName("pill")
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self._variant = variant
        self.setProperty("variant", variant)

    def set_variant(self, variant: str) -> None:
        if variant == self._variant:
            return
        self._variant = variant
        self.setProperty("variant", variant)
        self.style().unpolish(self)
        self.style().polish(self)
        self.update()

    def set_state(self, text: str, variant: str) -> None:
        self.setText(text)
        self.set_variant(variant)


class StatusLine(QWidget):
    """Colored dot + single-line status message."""

    LEVEL_COLORS = {
        "neutral": "#B3AEC6",
        "ok": SUCCESS,
        "primary": PRIMARY,
        "warn": "#E8961A",
        "error": DANGER,
    }

    def __init__(self, text: str = "", level: str = "neutral", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(2, 0, 2, 0)
        layout.setSpacing(7)
        self._dot = QLabel()
        self._dot.setFixedSize(8, 8)
        self._label = QLabel(text)
        self._label.setObjectName("inlineStatus")
        self._label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self._label.setMinimumWidth(0)
        layout.addWidget(self._dot, 0, Qt.AlignmentFlag.AlignVCenter)
        layout.addWidget(self._label, 1, Qt.AlignmentFlag.AlignVCenter)
        self.set_state(text, level)

    def set_state(self, text: str, level: str = "neutral") -> None:
        self._label.setText(text)
        self._label.setToolTip(text)
        self._label.setProperty("level", level)
        self._label.style().unpolish(self._label)
        self._label.style().polish(self._label)
        color = self.LEVEL_COLORS.get(level, self.LEVEL_COLORS["neutral"])
        self._dot.setStyleSheet(f"background-color: {color}; border-radius: 4px; border: none;")


class RegionPreview(QWidget):
    """Rounded preview of the selected region (or a friendly empty state)."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFixedHeight(116)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._image: QImage | None = None
        self._placeholder_icon = icons.icon_pixmap("crop", "#A79DD0", 24)

    def set_image(self, image: QImage | None) -> None:
        self._image = image
        self.update()

    def has_image(self) -> bool:
        return self._image is not None

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt API
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        rect = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        path = QPainterPath()
        path.addRoundedRect(rect, 14, 14)

        if self._image is None or self._image.isNull():
            painter.fillPath(path, QColor("#FAF9FE"))
            pen = QPen(QColor("#D6CEEB"), 1.4, Qt.PenStyle.DashLine)
            pen.setDashPattern([4.0, 4.0])
            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawPath(path)

            icon_w, icon_h = 24.0, 24.0
            target = QRectF((rect.width() - icon_w) / 2, 20, icon_w, icon_h)
            painter.drawPixmap(target, self._placeholder_icon, QRectF(self._placeholder_icon.rect()))

            painter.setFont(ui_font(13, QFont.Weight.DemiBold))
            painter.setPen(QColor("#5C5578"))
            painter.drawText(
                QRectF(12, 50, rect.width() - 24, 22),
                Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignVCenter,
                "还没有框选区域",
            )
            painter.setFont(ui_font(11))
            painter.setPen(QColor("#9691AC"))
            metrics = QFontMetrics(painter.font())
            hint = "按 F8 或点击右上角「重新框选」，在屏幕上拖出一个单词"
            hint = metrics.elidedText(hint, Qt.TextElideMode.ElideRight, int(rect.width() - 28))
            painter.drawText(
                QRectF(10, 74, rect.width() - 20, 20),
                Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignVCenter,
                hint,
            )
            painter.end()
            return

        painter.fillPath(path, QColor("#F7F5FD"))
        painter.setPen(QPen(QColor("#EFEBF8"), 1))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawPath(path)

        painter.save()
        painter.setClipPath(path)
        margin = 10.0
        avail_w = rect.width() - margin * 2
        avail_h = rect.height() - margin * 2
        iw, ih = self._image.width(), self._image.height()
        scale = min(avail_w / max(iw, 1), avail_h / max(ih, 1))
        # Upscale very small crops a little so the preview stays readable.
        scale = min(scale, 2.5)
        draw_w = iw * scale
        draw_h = ih * scale
        target = QRectF(
            rect.x() + (rect.width() - draw_w) / 2,
            rect.y() + (rect.height() - draw_h) / 2,
            draw_w,
            draw_h,
        )
        painter.drawImage(target, self._image)
        painter.setPen(QPen(QColor(36, 30, 61, 28), 1))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRoundedRect(target.adjusted(-0.5, -0.5, 0.5, 0.5), 5, 5)
        painter.restore()
        painter.end()


class WordStage(QFrame):
    """Big centered display of the current recognized word."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("wordStage")
        self.setFixedHeight(112)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(16, 6, 16, 6)
        self._label = QLabel()
        self._label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self._label.setMinimumWidth(0)
        layout.addWidget(self._label, 1)
        self._word: str | None = None
        self.set_word(None)

    @property
    def word(self) -> str | None:
        return self._word

    def set_ocr_detail(self, detail: str) -> None:
        """Show the raw OCR reading on hover (useful when a glyph is tricky)."""
        self._label.setToolTip(detail)
        self.setToolTip(detail)

    def set_word(self, word: str | None) -> None:
        self._word = word
        if not word:
            self._label.setObjectName("placeholderWord")
            self._label.setText("等待识别…")
            self._label.setFont(ui_font(19, QFont.Weight.DemiBold))
            self._label.setWordWrap(False)
            self._label.setToolTip("")
        else:
            length = len(word)
            self._label.setWordWrap(length > 19)
            if length <= 9:
                pixel = 46
            elif length <= 12:
                pixel = 40
            elif length <= 15:
                pixel = 35
            elif length <= 19:
                pixel = 30
            else:
                pixel = 25
            font = QFont("Segoe UI")
            font.setFamilies(["Segoe UI", "Microsoft YaHei UI", "Microsoft YaHei", "SimHei"])
            font.setPixelSize(pixel)
            font.setWeight(QFont.Weight.Bold)
            font.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, max(1.0, pixel * 0.045))
            self._label.setObjectName("wordValue")
            self._label.setFont(font)
            self._label.setText(word)
            self._label.setToolTip(word)
        self._label.style().unpolish(self._label)
        self._label.style().polish(self._label)
        self._label.update()


class NumberStepper(QFrame):
    """Compact − value + control that avoids native spinbox arrows."""

    valueChanged = pyqtSignal(int)

    def __init__(
        self,
        value: int = 0,
        minimum: int = 0,
        maximum: int = 100,
        step: int = 1,
        suffix: str = "",
        value_width: int = 54,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("stepper")
        self._min = minimum
        self._max = maximum
        self._step = step
        self._suffix = suffix
        self._value = max(minimum, min(maximum, int(value)))
        self.setFixedHeight(32)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(2, 2, 2, 2)
        layout.setSpacing(0)
        self._minus = QPushButton("−")
        self._plus = QPushButton("+")
        for btn in (self._minus, self._plus):
            btn.setObjectName("stepBtn")
            btn.setFixedSize(26, 26)
            btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            btn.setAutoRepeat(True)
            btn.setAutoRepeatDelay(380)
            btn.setAutoRepeatInterval(60)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._label = QLabel()
        self._label.setObjectName("stepValue")
        self._label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._label.setFixedWidth(value_width)
        layout.addWidget(self._minus)
        layout.addWidget(self._label)
        layout.addWidget(self._plus)
        self._minus.clicked.connect(lambda: self._nudge(-1))
        self._plus.clicked.connect(lambda: self._nudge(1))
        self._refresh()

    def value(self) -> int:
        return self._value

    def setValue(self, value: int) -> None:  # noqa: N802 - mirrors Qt naming
        value = max(self._min, min(self._max, int(value)))
        if value == self._value:
            return
        self._value = value
        self._refresh()
        self.valueChanged.emit(value)

    def setMinimum(self, minimum: int) -> None:  # noqa: N802
        self._min = minimum
        self.setValue(self._value)

    def setMaximum(self, maximum: int) -> None:  # noqa: N802
        self._max = maximum
        self.setValue(self._value)

    def _nudge(self, direction: int) -> None:
        self.setValue(self._value + direction * self._step)

    def _refresh(self) -> None:
        self._label.setText(f"{self._value}{self._suffix}")
        self._minus.setEnabled(self._value > self._min)
        self._plus.setEnabled(self._value < self._max)

    def wheelEvent(self, event) -> None:  # noqa: N802
        if not self.isEnabled():
            return
        delta = event.angleDelta().y()
        if delta > 0:
            self._nudge(1)
        elif delta < 0:
            self._nudge(-1)
        event.accept()


class StatTile(QFrame):
    def __init__(self, caption: str, value: str = "0", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("statTile")
        self.setMinimumHeight(66)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 9, 12, 9)
        layout.setSpacing(1)
        self._value = QLabel(value)
        self._value.setObjectName("statValue")
        self._caption = QLabel(caption)
        self._caption.setObjectName("statCaption")
        layout.addWidget(self._value)
        layout.addWidget(self._caption)
        layout.addStretch(1)

    def set_value(self, text: str) -> None:
        self._value.setText(text)


def make_hotkey_chip(text: str) -> QLabel:
    chip = QLabel(text)
    chip.setAlignment(Qt.AlignmentFlag.AlignCenter)
    chip.setStyleSheet(
        "QLabel {"
        " background-color: #FFFFFF;"
        " border: 1px solid #E6E1F4;"
        " border-radius: 10px;"
        " padding: 6px 10px;"
        " color: #696383;"
        " font-size: 12px;"
        " font-weight: 600;"
        "}"
    )
    return chip


def divider() -> QFrame:
    line = QFrame()
    line.setFixedHeight(1)
    line.setStyleSheet("background-color: #EFEBF8; border: none;")
    return line


def style_primary_button(button: QPushButton, running: bool) -> None:
    button.setProperty("running", "true" if running else "false")
    button.style().unpolish(button)
    button.style().polish(button)
    button.update()


def make_ghost_button(text: str, icon_name: str | None = None, icon_color: str = "#5B3CEB") -> QPushButton:
    button = QPushButton(text)
    button.setObjectName("ghostBtn")
    button.setCursor(Qt.CursorShape.PointingHandCursor)
    button.setFixedHeight(50)
    button.setIconSize(QSize(17, 17))
    if icon_name:
        button.setIcon(icons.icon(icon_name, icon_color, 17))
    return button


def make_chip_button(text: str) -> QPushButton:
    button = QPushButton(text)
    button.setObjectName("chipBtn")
    button.setCursor(Qt.CursorShape.PointingHandCursor)
    button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
    button.setFixedHeight(27)
    return button
