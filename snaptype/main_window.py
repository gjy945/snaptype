"""Main control panel for SnapType."""

from __future__ import annotations

import asyncio
import json
import os
import sys
import threading
import time
from pathlib import Path

import numpy as np
from PyQt6.QtCore import QSize, Qt, QThread, QTimer, pyqtSignal
from PyQt6.QtGui import QImage
from PyQt6.QtWidgets import (
    QApplication,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QSizePolicy,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from . import __version__, icons
from .automator import AutomatorWorker, dash_label
from .ocr import create_ocr_engine
from .typing import click_at
from .overlay import RegionSelector
from .region import Region
from .theme import PRIMARY
from .widgets import (
    Card,
    NumberStepper,
    PillLabel,
    RegionPreview,
    StatTile,
    StatusLine,
    WordStage,
    divider,
    make_chip_button,
    make_ghost_button,
    make_hotkey_chip,
    section_header,
    style_primary_button,
)
from .winutil import (
    VK_F8,
    VK_F9,
    ensure_english_layout,
    focus_window,
    get_foreground_window,
    hotkey_id_from_message,
    is_own_window,
    is_window,
    list_physical_monitors,
    region_target_window,
    register_hotkey,
    unregister_hotkey,
)

DEFAULT_CONFIG = {
    "word_interval_ms": 150,
    "char_interval_ms": 0,
    "confirm_reads": 2,
    "skip_hyphenated": True,
    "minimize_on_start": True,
    "mode": "word",
    "auto_repair": True,
    "click_on_start": True,
    "region": None,
}

HOTKEY_SELECT = 1
HOTKEY_START = 2
HOTKEY_VKS = {HOTKEY_SELECT: VK_F8, HOTKEY_START: VK_F9}
WORD_INTERVAL_MAX = 2000
WORD_INTERVAL_STEP = 10


def config_path() -> Path:
    override = os.environ.get("SNAPTYPE_CONFIG")
    if override:
        return Path(override)
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent / "config.json"
    return Path(__file__).resolve().parent.parent / "config.json"


def _clamp_int(value, default: int, minimum: int, maximum: int) -> int:
    try:
        return max(minimum, min(maximum, int(value)))
    except (TypeError, ValueError):
        return default


def load_config() -> dict:
    cfg = dict(DEFAULT_CONFIG)
    try:
        raw = json.loads(config_path().read_text(encoding="utf-8"))
    except Exception:
        return cfg
    if not isinstance(raw, dict):
        return cfg
    cfg["word_interval_ms"] = _clamp_int(raw.get("word_interval_ms"), 150, 0, WORD_INTERVAL_MAX)
    cfg["char_interval_ms"] = _clamp_int(raw.get("char_interval_ms"), 0, 0, 200)
    cfg["confirm_reads"] = _clamp_int(raw.get("confirm_reads"), 2, 1, 5)
    cfg["skip_hyphenated"] = bool(raw.get("skip_hyphenated", True))
    cfg["minimize_on_start"] = bool(raw.get("minimize_on_start", True))
    cfg["mode"] = "line" if str(raw.get("mode", "word")).lower() == "line" else "word"
    cfg["auto_repair"] = bool(raw.get("auto_repair", True))
    cfg["click_on_start"] = bool(raw.get("click_on_start", True))
    region = Region.from_dict(raw["region"]) if isinstance(raw.get("region"), dict) else None
    if region is not None and region.fits_inside(list_physical_monitors()):
        cfg["region"] = region
    else:
        cfg["region"] = None
    return cfg


def grab_region_image(region: Region) -> QImage | None:
    """Capture the region once and return it as a QImage (physical pixels)."""
    try:
        import mss

        screenshotter = mss.MSS() if hasattr(mss, "MSS") else mss.mss()
        with screenshotter as sct:
            shot = sct.grab(region.as_mss())
        raw = np.asarray(shot)
        height, width = raw.shape[:2]
        image = QImage(raw.data, width, height, width * 4, QImage.Format.Format_ARGB32).copy()
        return image.convertToFormat(QImage.Format.Format_RGB32)
    except Exception:
        return None


class ProbeWorker(QThread):
    """One-shot OCR probe: identify the current region without typing anything."""

    probed = pyqtSignal(
        object, object, float, float, str, bool
    )  # word, QImage, total_ms, ocr_ms, raw text, has_dash
    failed = pyqtSignal(str)

    def __init__(self, region: Region, mode: str = "word", parent=None) -> None:
        super().__init__(parent)
        self.region = region
        self.mode = "line" if str(mode).lower() == "line" else "word"

    def run(self) -> None:  # noqa: D401 - QThread entry point
        try:
            import mss

            started = time.perf_counter()
            screenshotter = mss.MSS() if hasattr(mss, "MSS") else mss.mss()
            with screenshotter as sct:
                shot = sct.grab(self.region.as_mss())
            raw = np.frombuffer(shot.bgra, dtype=np.uint8).reshape(shot.height, shot.width, 4)
            image = QImage(raw.data, shot.width, shot.height, shot.width * 4, QImage.Format.Format_ARGB32).copy()
            image = image.convertToFormat(QImage.Format.Format_RGB32)

            async def _recognize():
                engine = create_ocr_engine()
                return await engine.recognize(raw, mode=self.mode)

            outcome = asyncio.run(_recognize())
            total_ms = (time.perf_counter() - started) * 1000.0
            self.probed.emit(
                outcome.word, image, total_ms, outcome.ocr_ms, outcome.raw_text, outcome.has_dash
            )
        except Exception as exc:  # noqa: BLE001 - report every failure to the UI
            message = str(exc) if "OCR" in str(exc) or "引擎" in str(exc) else ""
            if not message:
                message = f"试识别失败：{exc}"
            self.failed.emit(message)


class MainWindow(QMainWindow):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("SnapType · 屏幕 OCR 自动打字")
        self.setWindowIcon(icons.icon("bolt", PRIMARY, 64))
        self.resize(980, 744)
        self.setMinimumSize(940, 732)

        self._config = load_config()
        self._region: Region | None = self._config.get("region")
        self._word_interval = int(self._config["word_interval_ms"])
        self._char_interval = int(self._config["char_interval_ms"])
        self._confirm_reads = int(self._config["confirm_reads"])
        self._skip_hyphenated = bool(self._config["skip_hyphenated"])
        self._minimize_on_start = bool(self._config["minimize_on_start"])
        self._mode = str(self._config.get("mode", "word"))
        self._auto_repair = bool(self._config.get("auto_repair", True))
        self._click_on_start = bool(self._config.get("click_on_start", True))

        self._running = False
        self._closing = False
        self._worker: AutomatorWorker | None = None
        self._probe: ProbeWorker | None = None
        self._selector = RegionSelector(self)
        self._selector_trigger = "button"
        self._after_stop: str | None = None
        self._select_trigger_after_stop = "button"
        self._last_external_hwnd = 0
        self._region_target_hwnd = 0
        self._target_hwnd = 0
        self._hotkeys_registered = False
        self._hotkey_failures: list[str] = []
        self._last_error = ""
        self._stats = {"words": 0, "chars": 0}
        self._history_chips: list[QLabel] = []

        self._build_ui()
        self._apply_config_to_ui()
        self._connect_signals()
        if self._region is not None:
            self._load_region_preview()
            self._region_target_hwnd = region_target_window(self._region)
        self._update_region_ui()
        self._reset_idle_state()

        self._fg_timer = QTimer(self)
        self._fg_timer.setInterval(200)
        self._fg_timer.timeout.connect(self._track_foreground)
        self._fg_timer.start()

        # Import and initialize Windows OCR off the UI thread so the first
        # word of a session is recognized as fast as every later word.
        threading.Thread(target=self._prewarm_ocr, name="snaptype-ocr-prewarm", daemon=True).start()

    @staticmethod
    def _prewarm_ocr() -> None:
        try:
            create_ocr_engine()
        except Exception:
            pass

    # ------------------------------------------------------------------ build UI

    def _build_ui(self) -> None:
        root = QWidget()
        root.setObjectName("root")
        self.setCentralWidget(root)
        outer = QVBoxLayout(root)
        outer.setContentsMargins(24, 18, 24, 12)
        outer.setSpacing(14)

        # Header -----------------------------------------------------------
        header = QHBoxLayout()
        header.setSpacing(12)
        logo = QLabel()
        logo.setFixedSize(46, 46)
        logo.setPixmap(icons.logo_pixmap(46))
        logo.setScaledContents(True)
        header.addWidget(logo)

        title_col = QVBoxLayout()
        title_col.setSpacing(0)
        title_row = QHBoxLayout()
        title_row.setSpacing(8)
        title = QLabel("SnapType")
        title.setObjectName("appTitle")
        title_row.addWidget(title)
        version_pill = PillLabel(f"v{__version__}", "primary")
        title_row.addWidget(version_pill, 0, Qt.AlignmentFlag.AlignVCenter)
        title_row.addStretch(1)
        title_col.addLayout(title_row)
        subtitle = QLabel("框选屏幕文字 · 通用 OCR（中英文 / 数字 / 标点） · 自动输入")
        subtitle.setObjectName("appSubtitle")
        title_col.addWidget(subtitle)
        header.addLayout(title_col)
        header.addStretch(1)

        self._hk_f8_chip = make_hotkey_chip("F8  框选区域")
        self._hk_f9_chip = make_hotkey_chip("F9  开始 / 暂停")
        self._status_pill = PillLabel("待命", "neutral")
        self._status_pill.setMinimumWidth(76)
        header.addWidget(self._hk_f8_chip)
        header.addWidget(self._hk_f9_chip)
        header.addSpacing(2)
        header.addWidget(self._status_pill)
        outer.addLayout(header)

        # Body -------------------------------------------------------------
        body = QHBoxLayout()
        body.setSpacing(16)

        left_col = QVBoxLayout()
        left_col.setSpacing(14)
        left_col.addWidget(self._build_region_card())
        left_col.addWidget(self._build_typing_card(), 1)
        body.addLayout(left_col, 1)

        right_col = QVBoxLayout()
        right_col.setSpacing(14)
        right_col.addWidget(self._build_settings_card())
        right_col.addWidget(self._build_stats_card())
        right_col.addStretch(1)
        right_wrap = QWidget()
        right_wrap.setLayout(right_col)
        right_col.setContentsMargins(0, 0, 0, 0)
        right_wrap.setFixedWidth(334)
        body.addWidget(right_wrap)
        outer.addLayout(body, 1)

        footer = QLabel(
            "F8 框选后自动回到原窗口  ·  英文自动切英文键盘 · 中文直接输入  ·  焦点离开目标窗口时自动暂停"
        )
        footer.setObjectName("footerHint")
        footer.setAlignment(Qt.AlignmentFlag.AlignCenter)
        outer.addWidget(footer)

    def _small_ghost_button(self, text: str, icon_name: str | None = None) -> QPushButton:
        button = QPushButton(text)
        button.setObjectName("ghostBtn")
        button.setCursor(Qt.CursorShape.PointingHandCursor)
        button.setFixedHeight(34)
        button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        button.setIconSize(QSize(15, 15))
        if icon_name:
            button.setIcon(icons.icon(icon_name, "#5B3CEB", 15))
        return button

    def _build_region_card(self) -> Card:
        card = Card()
        self._region_button = self._small_ghost_button("框选区域  F8", "crop")
        card.body.addWidget(
            section_header("crop", "识别区域", "框住屏幕上要识别的文字", right_widget=self._region_button)
        )
        self._preview = RegionPreview()
        card.body.addWidget(self._preview)
        meta_row = QHBoxLayout()
        meta_row.setContentsMargins(2, 0, 2, 0)
        meta_row.setSpacing(8)
        self._region_meta = QLabel("尚未框选")
        self._region_meta.setObjectName("meta")
        meta_row.addWidget(self._region_meta)
        meta_row.addStretch(1)
        self._region_hint = QLabel("单词模式框住一个词 · 整句模式框住整行")
        self._region_hint.setObjectName("rangeLabel")
        meta_row.addWidget(self._region_hint)
        card.body.addLayout(meta_row)
        return card

    def _build_typing_card(self) -> Card:
        card = Card()
        self._ocr_pill = PillLabel("— ms", "neutral")
        card.body.addWidget(
            section_header("keyboard", "自动打字", "识别并确认后，立刻输入到目标窗口", right_widget=self._ocr_pill)
        )
        self._word_stage = WordStage()
        card.body.addWidget(self._word_stage)

        self._status_line = StatusLine("", "neutral")
        card.body.addWidget(self._status_line)

        button_row = QHBoxLayout()
        button_row.setSpacing(10)
        self._primary_btn = QPushButton("开始追捕")
        self._primary_btn.setObjectName("primaryBtn")
        self._primary_btn.setFixedHeight(52)
        self._primary_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._primary_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._primary_btn.setIcon(icons.icon("play", "#FFFFFF", 18))
        self._primary_btn.setIconSize(QSize(18, 18))
        self._primary_btn.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        button_row.addWidget(self._primary_btn, 1)

        self._probe_btn = make_ghost_button("试识别", "eye", "#5B3CEB")
        self._probe_btn.setFixedSize(112, 52)
        self._probe_btn.setToolTip("只识别当前区域一次并显示结果，不会输入任何内容")
        self._probe_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        button_row.addWidget(self._probe_btn)
        card.body.addLayout(button_row)

        card.body.addStretch(1)
        card.body.addWidget(divider())

        history_row = QHBoxLayout()
        history_row.setSpacing(8)
        history_caption = QLabel("最近输入")
        history_caption.setObjectName("rangeLabel")
        history_row.addWidget(history_caption)
        self._history_layout = QHBoxLayout()
        self._history_layout.setSpacing(6)
        self._history_empty = QLabel("暂无记录")
        self._history_empty.setObjectName("rangeLabel")
        self._history_layout.addWidget(self._history_empty)
        self._history_layout.addStretch(1)
        history_row.addLayout(self._history_layout, 1)
        card.body.addLayout(history_row)
        return card

    def _build_settings_card(self) -> Card:
        card = Card(margins=(18, 16, 18, 16), spacing=9)
        card.body.addWidget(
            section_header(
                "sliders",
                "节奏设置",
                "完全按你的节奏来",
                tint_bg="#FFF3DC",
                tint_icon="#D98A12",
            )
        )

        value_row = QHBoxLayout()
        value_row.setContentsMargins(0, 0, 0, 0)
        value_row.setSpacing(0)
        interval_label = QLabel("词间间隔")
        interval_label.setObjectName("fieldLabel")
        value_row.addWidget(interval_label, 0, Qt.AlignmentFlag.AlignBottom)
        value_row.addStretch(1)
        self._interval_value = QLabel("150")
        self._interval_value.setObjectName("intervalValue")
        value_row.addWidget(self._interval_value, 0, Qt.AlignmentFlag.AlignBottom)
        unit = QLabel("ms")
        unit.setObjectName("intervalUnit")
        value_row.addSpacing(3)
        value_row.addWidget(unit, 0, Qt.AlignmentFlag.AlignBottom)
        card.body.addLayout(value_row)

        self._interval_slider = QSlider(Qt.Orientation.Horizontal)
        self._interval_slider.setRange(0, WORD_INTERVAL_MAX)
        self._interval_slider.setSingleStep(WORD_INTERVAL_STEP)
        self._interval_slider.setPageStep(100)
        self._interval_slider.setFixedHeight(20)
        self._interval_slider.setCursor(Qt.CursorShape.PointingHandCursor)
        self._interval_slider.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        card.body.addWidget(self._interval_slider)

        range_row = QHBoxLayout()
        range_row.setContentsMargins(1, 0, 1, 0)
        left_range = QLabel("0 · 即时衔接")
        left_range.setObjectName("rangeLabel")
        right_range = QLabel("2000 ms")
        right_range.setObjectName("rangeLabel")
        range_row.addWidget(left_range)
        range_row.addStretch(1)
        range_row.addWidget(right_range)
        card.body.addLayout(range_row)

        preset_row = QHBoxLayout()
        preset_row.setSpacing(6)
        self._preset_buttons: list[QPushButton] = []
        for ms in (0, 100, 200, 500):
            chip = make_chip_button(f"{ms} ms")
            chip.setToolTip(f"把词间间隔设为 {ms} ms")
            chip.clicked.connect(lambda _checked=False, value=ms: self._set_word_interval(value, from_preset=True))
            preset_row.addWidget(chip)
            self._preset_buttons.append(chip)
        preset_row.addStretch(1)
        card.body.addLayout(preset_row)

        interval_hint = QLabel("当前单词输入完成后，等待多久再输入下一个词。")
        interval_hint.setObjectName("fieldHint")
        interval_hint.setToolTip("一个单词输入完成后，到识别并输入下一个单词之间的等待时间。数值越小越快。")
        card.body.addWidget(interval_hint)
        card.body.addWidget(divider())

        opt_row_1 = QHBoxLayout()
        opt_row_1.setSpacing(8)
        char_label = QLabel("字母间隔")
        char_label.setObjectName("fieldLabel")
        char_hint = QLabel("0 = 整词一次输入")
        char_hint.setObjectName("rangeLabel")
        self._char_stepper = NumberStepper(0, 0, 200, 5, " ms", value_width=60)
        self._char_stepper.setToolTip("每个字母之间额外的停顿。0 表示 0 毫秒，整词一次性极速输入。")
        opt_row_1.addWidget(char_label)
        opt_row_1.addWidget(char_hint)
        opt_row_1.addStretch(1)
        opt_row_1.addWidget(self._char_stepper)
        card.body.addLayout(opt_row_1)

        opt_row_2 = QHBoxLayout()
        opt_row_2.setSpacing(8)
        confirm_label = QLabel("稳定确认")
        confirm_label.setObjectName("fieldLabel")
        confirm_hint = QLabel("连读相同才输入")
        confirm_hint.setObjectName("rangeLabel")
        self._confirm_stepper = NumberStepper(2, 1, 5, 1, " 次", value_width=50)
        self._confirm_stepper.setToolTip(
            "连续读到同一个单词多少次后才开始输入。1 最快；2 更稳，可避免动画/误识别导致的错字。"
        )
        opt_row_2.addWidget(confirm_label)
        opt_row_2.addWidget(confirm_hint)
        opt_row_2.addStretch(1)
        opt_row_2.addWidget(self._confirm_stepper)
        card.body.addLayout(opt_row_2)

        toggle_row = QHBoxLayout()
        toggle_row.setSpacing(8)
        self._line_mode_btn = QPushButton("整句模式")
        self._line_mode_btn.setObjectName("toggleChip")
        self._line_mode_btn.setCheckable(True)
        self._line_mode_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._line_mode_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._line_mode_btn.setFixedHeight(32)
        self._line_mode_btn.setToolTip(
            "关闭 = 单词模式：框住一个词（适合「打字追捕」这类一个词一个词出现的页面），"
            "遇到带横杠的词可按下面的开关决定跳过或连横杠一起输入。\n"
            "开启 = 整句模式：框住整行 / 整句，按原样连同空格、数字和标点一起输入，"
            "不做修正重打（适合句子练习、翻译、输入框等页面）。"
        )
        toggle_row.addWidget(self._line_mode_btn, 1)

        self._repair_btn = QPushButton("自动修正")
        self._repair_btn.setObjectName("toggleChip")
        self._repair_btn.setCheckable(True)
        self._repair_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._repair_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._repair_btn.setFixedHeight(32)
        self._repair_btn.setToolTip(
            "开启后，输入完如果画面还停在同一个词上，会按绿色进度自动补发剩余字母或点击单词框重试"
            "（适合打对字母变绿的页面）。\n整句模式、或原词输入后一直停在屏幕上的页面建议关闭，避免重复输入。"
        )
        toggle_row.addWidget(self._repair_btn, 1)
        card.body.addLayout(toggle_row)

        toggle_row_2 = QHBoxLayout()
        toggle_row_2.setSpacing(8)
        self._skip_hyphen_btn = QPushButton("跳过带横杠的单词")
        self._skip_hyphen_btn.setObjectName("toggleChip")
        self._skip_hyphen_btn.setCheckable(True)
        self._skip_hyphen_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._skip_hyphen_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._skip_hyphen_btn.setFixedHeight(32)
        self._skip_hyphen_btn.setToolTip(
            "仅单词模式有效。开启后，遇到 air-conditioner 这类带横杠/连字符的单词会直接跳过："
            "不输入任何内容，等待下一个正常单词。\n关闭后会把横杠一起输入（如 air-conditioner）。"
        )
        toggle_row_2.addWidget(self._skip_hyphen_btn, 1)

        self._minimize_btn = QPushButton("开始后最小化")
        self._minimize_btn.setObjectName("toggleChip")
        self._minimize_btn.setCheckable(True)
        self._minimize_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._minimize_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._minimize_btn.setFixedHeight(32)
        self._minimize_btn.setToolTip(
            "开启后，开始追捕时本窗口会自动最小化，避免挡住识别区域；按 F9 暂停后会自动恢复。"
        )
        toggle_row_2.addWidget(self._minimize_btn, 1)
        card.body.addLayout(toggle_row_2)

        toggle_row_3 = QHBoxLayout()
        toggle_row_3.setSpacing(8)
        self._click_start_btn = QPushButton("开始时点击选区")
        self._click_start_btn.setObjectName("toggleChip")
        self._click_start_btn.setCheckable(True)
        self._click_start_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._click_start_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._click_start_btn.setFixedHeight(32)
        self._click_start_btn.setToolTip(
            "开启后，每次点「开始追捕」时会先用鼠标点一下选区中心，让页面输入框获得焦点"
            "（解决开始后没反应、要手动敲一下才动的问题）。\n"
            "如果选区中心有链接 / 按钮不想被点到，可以关闭。"
        )
        toggle_row_3.addWidget(self._click_start_btn, 1)
        card.body.addLayout(toggle_row_3)
        return card

    def _build_stats_card(self) -> Card:
        card = Card()
        card.body.addWidget(section_header("bolt", "本局数据", "实时统计当前这一局", tint_bg="#E4F7EE", tint_icon="#0E9A61"))
        grid = QGridLayout()
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(10)
        self._stat_words = StatTile("已输入条数", "0")
        self._stat_chars = StatTile("字符总数", "0")
        self._stat_ocr = StatTile("OCR 耗时 (ms)", "—")
        self._stat_resp = StatTile("输入响应 (ms)", "—")
        grid.addWidget(self._stat_words, 0, 0)
        grid.addWidget(self._stat_chars, 0, 1)
        grid.addWidget(self._stat_ocr, 1, 0)
        grid.addWidget(self._stat_resp, 1, 1)
        card.body.addLayout(grid)
        return card

    # ------------------------------------------------------------- config / init

    def _apply_config_to_ui(self) -> None:
        self._interval_slider.blockSignals(True)
        self._interval_slider.setValue(self._word_interval)
        self._interval_slider.blockSignals(False)
        self._interval_value.setText(str(self._word_interval))
        self._char_stepper.setValue(self._char_interval)
        self._confirm_stepper.setValue(self._confirm_reads)
        self._skip_hyphen_btn.setChecked(self._skip_hyphenated)
        self._minimize_btn.setChecked(self._minimize_on_start)
        self._line_mode_btn.setChecked(self._mode == "line")
        self._repair_btn.setChecked(self._auto_repair)
        self._click_start_btn.setChecked(self._click_on_start)

    def _connect_signals(self) -> None:
        self._region_button.clicked.connect(lambda: self.begin_select("button"))
        self._primary_btn.clicked.connect(self._on_primary_clicked)
        self._probe_btn.clicked.connect(self.run_probe)
        self._interval_slider.valueChanged.connect(self._on_interval_slider_changed)
        self._interval_slider.sliderReleased.connect(self._save_config)
        self._char_stepper.valueChanged.connect(self._on_char_interval_changed)
        self._confirm_stepper.valueChanged.connect(self._on_confirm_reads_changed)
        self._skip_hyphen_btn.toggled.connect(self._on_skip_hyphen_toggled)
        self._minimize_btn.toggled.connect(self._on_minimize_toggled)
        self._line_mode_btn.toggled.connect(self._on_line_mode_toggled)
        self._repair_btn.toggled.connect(self._on_auto_repair_toggled)
        self._click_start_btn.toggled.connect(self._on_click_on_start_toggled)
        self._selector.selected.connect(self._on_region_selected)
        self._selector.cancelled.connect(self._on_region_cancelled)

    def _save_config(self) -> None:
        data = {
            "word_interval_ms": int(self._word_interval),
            "char_interval_ms": int(self._char_interval),
            "confirm_reads": int(self._confirm_reads),
            "skip_hyphenated": bool(self._skip_hyphenated),
            "minimize_on_start": bool(self._minimize_on_start),
            "mode": self._mode,
            "auto_repair": bool(self._auto_repair),
            "click_on_start": bool(self._click_on_start),
            "region": self._region.to_dict() if self._region is not None else None,
        }
        try:
            config_path().write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            pass

    # ----------------------------------------------------------------- hotkeys

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        if not self._hotkeys_registered:
            self._register_hotkeys()

    def _register_hotkeys(self) -> None:
        if self._hotkeys_registered:
            return
        hwnd = int(self.winId())
        self._hotkey_failures = []
        for hotkey_id, vk in HOTKEY_VKS.items():
            if not register_hotkey(hwnd, hotkey_id, vk):
                self._hotkey_failures.append("F8" if vk == VK_F8 else "F9")
        self._hotkeys_registered = True
        if self._hotkey_failures:
            failed = "、".join(self._hotkey_failures)
            self._hk_f8_chip.setToolTip(f"全局热键注册失败：{failed}（可能被其他程序占用），仍可使用界面按钮")
            self._hk_f8_chip.setStyleSheet(
                self._hk_f8_chip.styleSheet().replace("#696383", "#C27A0A").replace("#E6E1F4", "#F1D7A6")
            )

    def _unregister_hotkeys(self) -> None:
        if not self._hotkeys_registered:
            return
        hwnd = int(self.winId())
        for hotkey_id in HOTKEY_VKS:
            try:
                unregister_hotkey(hwnd, hotkey_id)
            except Exception:
                pass
        self._hotkeys_registered = False

    def nativeEvent(self, eventType, message):  # noqa: N802 - Qt API
        hotkey_id = hotkey_id_from_message(eventType, message)
        if hotkey_id is not None:
            if hotkey_id == HOTKEY_SELECT:
                QTimer.singleShot(0, lambda: self.begin_select("hotkey"))
            elif hotkey_id == HOTKEY_START:
                QTimer.singleShot(0, self._on_hotkey_start)
            return True, 0
        return False, 0

    def _on_hotkey_start(self) -> None:
        if self._closing:
            return
        if self._running:
            self.stop_automation()
        else:
            self.start_automation("hotkey")

    # ------------------------------------------------------------ foreground

    def _track_foreground(self) -> None:
        fg = get_foreground_window()
        if fg and not is_own_window(fg) and is_window(fg):
            self._last_external_hwnd = fg

    def _return_to_target_after_selector(self) -> None:
        if self._closing:
            return
        target = self._last_external_hwnd
        if is_window(target) and focus_window(target):
            return
        self._activate_self()

    def _activate_self(self) -> None:
        if self._closing:
            return
        if self.isMinimized():
            self.showNormal()
        self.raise_()
        self.activateWindow()

    # ------------------------------------------------------------- UI state

    def _set_header(self, text: str, variant: str) -> None:
        self._status_pill.set_state(text, variant)

    def _set_inline(self, text: str, level: str = "neutral") -> None:
        self._status_line.set_state(text, level)

    def _reset_idle_state(self) -> None:
        if self._region is not None:
            self._set_header("就绪", "success")
            self._set_inline("区域已就绪，按 F9 或点击「开始追捕」", "neutral")
        else:
            self._set_header("待命", "neutral")
            self._set_inline("先框选要识别的文字区域，然后按 F9 开始", "neutral")

    def _set_running(self, running: bool) -> None:
        self._running = running
        if running:
            self._primary_btn.setText("暂停追捕")
            self._primary_btn.setIcon(icons.icon("pause", "#FFFFFF", 18))
            button_text = "暂停追捕  F9"
        else:
            self._primary_btn.setText("开始追捕")
            self._primary_btn.setIcon(icons.icon("play", "#FFFFFF", 18))
            button_text = "开始追捕  F9"
        style_primary_button(self._primary_btn, running)
        self._primary_btn.setToolTip(button_text)
        self._probe_btn.setEnabled(not running)

    def _update_region_ui(self) -> None:
        if self._region is None:
            self._region_button.setText("框选区域  F8")
            self._region_meta.setText("尚未框选")
            return
        region = self._region
        self._region_button.setText("重新框选  F8")
        self._region_meta.setText(
            f"x {region.left} · y {region.top} · {region.width} × {region.height} px"
        )

    def _load_region_preview(self) -> None:
        if self._region is None:
            self._preview.set_image(None)
            return
        self._preview.set_image(grab_region_image(self._region))

    # ------------------------------------------------------- region selection

    def begin_select(self, trigger: str = "button") -> None:
        if self._closing or self._selector.active:
            return
        if self._probe is not None:
            self._set_inline("正在试识别，请稍候再框选", "neutral")
            return
        if self._running:
            self._after_stop = "select"
            self._select_trigger_after_stop = trigger
            self.stop_automation()
            return
        self._open_selector(trigger)

    def _open_selector(self, trigger: str) -> None:
        fg = get_foreground_window()
        if fg and not is_own_window(fg) and is_window(fg):
            self._last_external_hwnd = fg
        self._selector_trigger = trigger
        if not self._selector.start():
            self._set_header("出错了", "danger")
            self._set_inline("无法打开框选遮罩，请检查显示器设置后重试", "error")
            return
        self._set_inline("在屏幕上拖动框选文字区域，Esc 取消", "primary")

    def _on_region_selected(self, region: Region) -> None:
        if self._closing:
            return
        self._region = region
        self._region_target_hwnd = region_target_window(region)
        self._config["region"] = region.to_dict()
        self._save_config()
        self._load_region_preview()
        self._update_region_ui()
        self._word_stage.set_word(None)
        self._ocr_pill.set_state("— ms", "neutral")
        self._set_header("就绪", "success")
        self._set_inline("区域已就绪，按 F9 或点击「开始追捕」", "neutral")
        if self._selector_trigger == "hotkey":
            QTimer.singleShot(35, self._return_to_target_after_selector)
        else:
            QTimer.singleShot(35, self._activate_self)

    def _on_region_cancelled(self) -> None:
        if self._closing:
            return
        self._reset_idle_state()
        if self._selector_trigger == "hotkey":
            QTimer.singleShot(35, self._return_to_target_after_selector)
        else:
            QTimer.singleShot(35, self._activate_self)

    # ------------------------------------------------------------- automation

    def _on_primary_clicked(self) -> None:
        if self._running:
            self.stop_automation()
        else:
            self.start_automation("button")

    def start_automation(self, trigger: str = "button") -> None:
        if self._closing or self._running or self._selector.active:
            return
        if self._probe is not None:
            return
        if self._region is None:
            self._set_inline("还没有框选区域，先框选要识别的文字", "warn")
            self.begin_select(trigger)
            return

        # If another application owns the foreground, that is the target.
        # Otherwise (e.g. the Start button was clicked) fall back to the window
        # under the selected region, then to the last external foreground window.
        fg = get_foreground_window()
        target = 0
        if fg and not is_own_window(fg) and is_window(fg):
            target = fg
        else:
            for candidate in (self._region_target_hwnd, self._last_external_hwnd):
                if candidate and not is_own_window(candidate) and is_window(candidate):
                    target = candidate
                    break
        if not target:
            self._set_header("需要目标窗口", "amber")
            self._set_inline("请先切到游戏/目标窗口（点击它），或重新框选一次区域后再试", "warn")
            return

        if get_foreground_window() != target:
            if not focus_window(target):
                self._set_header("未开始", "amber")
                self._set_inline("无法切回目标窗口，请点击目标窗口后按 F9 开始", "warn")
                return
        self._set_inline("正在准备输入环境…", "primary")
        QApplication.processEvents()
        ensure_english_layout(target)
        if get_foreground_window() != target:
            # Focus may have changed while the layout message was processed.
            if not focus_window(target):
                self._set_header("未开始", "amber")
                self._set_inline("目标窗口失去焦点，请重新按 F9 开始", "warn")
                return
        self._target_hwnd = target

        if self._click_on_start:
            # Many typing pages only accept keys while their input box has
            # focus (which is lost when the SnapType window was clicked).  A
            # single click on the region restores that focus so the first word
            # is not swallowed.
            click_at(
                self._region.left + self._region.width // 2,
                self._region.top + self._region.height // 2,
            )
            time.sleep(0.03)
            if get_foreground_window() != target:
                if not focus_window(target):
                    self._set_header("未开始", "amber")
                    self._set_inline("目标窗口失去焦点，请重新按 F9 开始", "warn")
                    return

        # Fresh run statistics.
        self._stats = {"words": 0, "chars": 0}
        self._stat_words.set_value("0")
        self._stat_chars.set_value("0")
        self._stat_ocr.set_value("—")
        self._stat_resp.set_value("—")
        self._ocr_pill.set_state("— ms", "neutral")
        self._word_stage.set_word(None)
        self._clear_history()
        self._last_error = ""

        worker = AutomatorWorker(
            region=self._region,
            target_hwnd=target,
            word_interval_ms=self._word_interval,
            char_interval_ms=self._char_interval,
            confirm_reads=self._confirm_reads,
            skip_hyphenated=self._skip_hyphenated,
            mode=self._mode,
            auto_repair=self._auto_repair,
            parent=self,
        )
        worker.candidate.connect(self._on_candidate)
        worker.typed.connect(self._on_typed)
        worker.skipped.connect(self._on_worker_skipped)
        worker.status_changed.connect(self._on_worker_status)
        worker.failed.connect(self._on_worker_failed)
        worker.run_finished.connect(self._on_worker_finished)
        self._worker = worker
        self._set_running(True)
        self._set_header("扫描中", "success")
        self._set_inline("正在扫描区域，等待新单词…", "primary")
        if self._minimize_on_start:
            self.showMinimized()
        worker.start()

    def stop_automation(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._set_inline("正在暂停…", "neutral")
            self._worker.request_stop()

    def _on_candidate(self, word: str, ocr_ms: float, raw_text: str = "") -> None:
        if self._closing:
            return
        self._word_stage.set_word(word)
        self._ocr_pill.set_state(f"{ocr_ms:.0f} ms", "primary")
        detail = f"识别词：{word}\nOCR 原文：{raw_text}" if raw_text else f"识别词：{word}"
        self._word_stage.set_ocr_detail(detail)
        self._ocr_pill.setToolTip(detail)

    def _on_typed(self, word: str, response_ms: float, ocr_ms: float, chars: int) -> None:
        if self._closing:
            return
        self._word_stage.set_word(word)
        self._ocr_pill.set_state(f"{ocr_ms:.0f} ms", "primary")
        self._stats["words"] += 1
        self._stats["chars"] += int(chars)
        self._stat_words.set_value(str(self._stats["words"]))
        self._stat_chars.set_value(str(self._stats["chars"]))
        self._stat_ocr.set_value(f"{ocr_ms:.0f}")
        self._stat_resp.set_value(f"{response_ms:.0f}")
        self._push_history(word)
        self._set_inline(f"已输入「{word}」· 响应 {response_ms:.0f} ms", "ok")

    def _on_worker_skipped(self, label: str, ocr_ms: float, raw_text: str) -> None:
        if self._closing:
            return
        self._word_stage.set_word(label)
        self._ocr_pill.set_state(f"{ocr_ms:.0f} ms", "amber")
        detail = f"检测到横杠：{label}\n将跳过，不输入任何内容"
        if raw_text:
            detail += f"\nOCR 原文：{raw_text}"
        self._word_stage.set_ocr_detail(detail)
        self._ocr_pill.setToolTip(detail)
        self._set_header("已跳过", "amber")
        self._set_inline(f"已跳过带横杠的单词「{label}」，等待下一个单词…", "warn")

    def _on_worker_status(self, code: str, text: str) -> None:
        if self._closing or not self._running:
            return
        current = self._word_stage.word or ""
        if code == "scanning":
            self._set_header("扫描中", "success")
            self._set_inline("正在扫描区域，等待新单词…", "primary")
        elif code == "confirming":
            self._set_header("确认中", "primary")
            self._set_inline(f"读到「{current}」，确认后立即输入", "primary")
        elif code == "typing":
            self._set_header("输入中", "primary")
            self._set_inline(f"正在输入「{current}」…", "primary")
        elif code == "waiting":
            self._set_header("间隔中", "amber")
            self._set_inline(f"已输入完成 · 等待 {self._word_interval} ms 后识别下一个词", "neutral")
        elif code == "repairing":
            self._set_header("修正中", "amber")
            if self._mode == "line":
                self._set_inline(f"「{current}」可能没有输入成功，正在清空并重新输入…", "warn")
            else:
                self._set_inline(f"「{current}」没有完全输入成功，正在自动补全修正…", "warn")
        elif code == "stuck":
            self._set_header("卡住了", "amber")
            if self._mode == "line":
                self._set_inline(
                    f"「{current}」停留太久，自动重试仍未通过：请检查识别结果，或手动修正一下", "warn"
                )
            else:
                self._set_inline(
                    f"「{current}」多次重试仍未通过：请手动敲一下这个词，或检查选区 / 识别结果", "warn"
                )

    def _on_worker_failed(self, message: str) -> None:
        self._last_error = message
        if self._closing:
            return
        self._set_header("出错了", "danger")
        self._set_inline(message, "error")

    def _on_worker_finished(self, reason: str) -> None:
        worker = self._worker
        self._worker = None
        if worker is not None:
            worker.wait(1000)
            worker.deleteLater()
        self._set_running(False)
        if self._closing:
            return

        if reason == "user":
            self._set_header("已暂停", "neutral")
            self._set_inline("已暂停。按 F9 继续，或调整下方节奏设置", "neutral")
        elif reason == "focus":
            self._set_header("已暂停", "amber")
            self._set_inline("焦点已离开目标窗口，已自动暂停；切回目标窗口后按 F9 继续", "warn")
        elif reason == "error":
            self._set_header("出错了", "danger")
            if not self._last_error:
                self._set_inline("运行出错，请重新框选区域后再试", "error")
        else:
            self._reset_idle_state()

        if self._after_stop == "select":
            self._after_stop = None
            trigger = self._select_trigger_after_stop
            self._activate_self()
            QTimer.singleShot(60, lambda: self._open_selector(trigger))
        else:
            self._activate_self()

    # ------------------------------------------------------------------ probe

    def run_probe(self) -> None:
        if self._closing or self._running or self._probe is not None or self._selector.active:
            return
        if self._region is None:
            self._set_inline("先框选一个区域，再试识别", "warn")
            return
        self._probe_btn.setEnabled(False)
        self._probe_btn.setText("识别中…")
        self._set_inline("正在试识别（只识别，不输入任何内容）…", "primary")
        probe = ProbeWorker(self._region, mode=self._mode, parent=self)
        probe.probed.connect(self._on_probe_result)
        probe.failed.connect(self._on_probe_failed)
        probe.finished.connect(self._on_probe_thread_finished)
        self._probe = probe
        probe.start()

    def _on_probe_result(
        self, word, image, total_ms: float, ocr_ms: float, raw_text: str = "", has_dash: bool = False
    ) -> None:
        if self._closing:
            return
        if image is not None:
            self._preview.set_image(image)
        self._ocr_pill.set_state(f"{ocr_ms:.0f} ms", "primary" if not has_dash else "amber")
        skip_dash = has_dash and self._mode == "word" and self._skip_hyphenated
        if word:
            display = dash_label(raw_text, str(word)) if skip_dash else str(word)
            self._word_stage.set_word(display)
            detail = f"识别结果：{word}\nOCR 原文：{raw_text}" if raw_text else f"识别结果：{word}"
            if skip_dash:
                detail = f"检测到横杠（将跳过，不输入任何内容）\n{detail}"
            self._word_stage.set_ocr_detail(detail)
            self._ocr_pill.setToolTip(detail)
            self._stat_ocr.set_value(f"{ocr_ms:.0f}")
            if skip_dash:
                self._set_header("将跳过", "amber")
                self._set_inline(
                    f"试识别：{display} 带横杠，开始后会跳过，不输入任何内容",
                    "warn",
                )
            else:
                self._set_header("就绪", "success")
                self._set_inline(
                    f"试识别：{word} · {len(str(word))} 个字符 · 响应 {total_ms:.0f} ms（未输入）",
                    "ok",
                )
        else:
            self._word_stage.set_word(None)
            self._set_header("未识别到文字", "amber")
            self._set_inline("没有识别到文字，请调整框选区域后重试", "warn")

    def _on_probe_failed(self, message: str) -> None:
        if self._closing:
            return
        self._set_header("识别失败", "danger")
        self._set_inline(message, "error")

    def _on_probe_thread_finished(self) -> None:
        probe = self._probe
        self._probe = None
        if probe is not None:
            probe.wait(500)
            probe.deleteLater()
        if self._closing:
            return
        self._probe_btn.setText("试识别")
        self._probe_btn.setEnabled(not self._running)

    # ---------------------------------------------------------------- settings

    def _on_interval_slider_changed(self, value: int) -> None:
        snapped = int(round(value / WORD_INTERVAL_STEP) * WORD_INTERVAL_STEP)
        snapped = max(0, min(WORD_INTERVAL_MAX, snapped))
        if snapped != value:
            self._interval_slider.blockSignals(True)
            self._interval_slider.setValue(snapped)
            self._interval_slider.blockSignals(False)
        self._word_interval = snapped
        self._interval_value.setText(str(snapped))
        if self._worker is not None:
            self._worker.word_interval_ms = snapped

    def _set_word_interval(self, value: int, from_preset: bool = False) -> None:
        value = max(0, min(WORD_INTERVAL_MAX, int(value)))
        self._interval_slider.setValue(value)  # triggers _on_interval_slider_changed
        if self._word_interval != value:
            self._on_interval_slider_changed(value)
        self._save_config()

    def _on_char_interval_changed(self, value: int) -> None:
        self._char_interval = int(value)
        if self._worker is not None:
            self._worker.char_interval_ms = int(value)
        self._save_config()

    def _on_confirm_reads_changed(self, value: int) -> None:
        self._confirm_reads = int(value)
        self._save_config()

    def _on_skip_hyphen_toggled(self, checked: bool) -> None:
        self._skip_hyphenated = bool(checked)
        if self._worker is not None:
            self._worker.skip_hyphenated = bool(checked)
        self._save_config()

    def _on_minimize_toggled(self, checked: bool) -> None:
        self._minimize_on_start = bool(checked)
        self._save_config()

    def _on_line_mode_toggled(self, checked: bool) -> None:
        self._mode = "line" if checked else "word"
        if self._worker is not None:
            self._worker.mode = self._mode
        self._save_config()

    def _on_auto_repair_toggled(self, checked: bool) -> None:
        self._auto_repair = bool(checked)
        if self._worker is not None:
            self._worker.auto_repair = bool(checked)
        self._save_config()

    def _on_click_on_start_toggled(self, checked: bool) -> None:
        self._click_on_start = bool(checked)
        self._save_config()

    # ----------------------------------------------------------------- history

    def _clear_history(self) -> None:
        for chip in self._history_chips:
            self._history_layout.removeWidget(chip)
            chip.deleteLater()
        self._history_chips = []
        self._history_empty.setVisible(True)

    def _push_history(self, word: str) -> None:
        self._history_empty.setVisible(False)
        label = word if len(word) <= 18 else word[:17] + "…"
        chip = PillLabel(label, "primary")
        self._history_layout.insertWidget(0, chip)
        self._history_chips.insert(0, chip)
        while len(self._history_chips) > 3:
            old = self._history_chips.pop()
            self._history_layout.removeWidget(old)
            old.deleteLater()

    # ------------------------------------------------------------------- close

    def closeEvent(self, event) -> None:  # noqa: N802
        self._closing = True
        self._fg_timer.stop()
        if self._selector.active:
            self._selector.cancel()
        if self._worker is not None:
            self._worker.request_stop()
            if not self._worker.wait(1500):
                self._worker.terminate()
                self._worker.wait(300)
        if self._probe is not None:
            if not self._probe.wait(1200):
                self._probe.terminate()
                self._probe.wait(300)
        self._unregister_hotkeys()
        self._save_config()
        event.accept()
