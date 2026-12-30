"""Recognition → confirmation → typing loop running in a background thread."""

from __future__ import annotations

import asyncio
import threading
import time
import zlib

import numpy as np
from PyQt6.QtCore import QThread, pyqtSignal

from .ocr import OcrUnavailableError, contains_dash, create_ocr_engine
from .preprocess import count_progress
from .region import Region
from .typing import InputBlockedError, click_at, send_backspace, send_text
from .winutil import get_foreground_window


def dash_label(raw_text: str, fallback: str | None = None) -> str:
    """Pick the OCR line containing the dash, for a readable skip message."""
    for part in (raw_text or "").split(" | "):
        for line in part.splitlines():
            line = line.strip()
            if line and contains_dash(line):
                return line
    return fallback or "带横杠的单词"


class WordGate:
    """Debounce OCR readings so a word is typed once, after being confirmed.

    - Consecutive identical readings (case-insensitive) confirm a word.
    - The word that was just typed is ignored until a different word appears.
    - Empty readings (mid-transition frames) never clear ``last_typed``, so a
      single blurry frame cannot cause the old word to be typed twice.
    """

    def __init__(self, confirm_reads: int = 2) -> None:
        self.confirm_reads = max(1, int(confirm_reads))
        self.last_typed_key: str | None = None
        self.last_emitted_key: str | None = None
        self.pending_key: str | None = None
        self.pending_text: str | None = None
        self.pending_count = 0

    @property
    def pending(self) -> str | None:
        return self.pending_text

    def should_emit(self, word: str | None) -> str | None:
        """Return the word when the UI should display it as a new candidate."""
        if not word:
            return None
        key = word.lower()
        if key == self.last_emitted_key or key == self.last_typed_key:
            return None
        self.last_emitted_key = key
        return word

    def reset_typed(self) -> None:
        """Forget the last typed word so the same word can be confirmed and
        typed again (used when a stuck word is restarted from scratch)."""
        self.last_typed_key = None
        self.last_emitted_key = None
        self.pending_key = None
        self.pending_text = None
        self.pending_count = 0

    def feed(self, word: str | None) -> str | None:
        """Feed one OCR reading; return the word to type once it is confirmed."""
        if not word:
            self.pending_key = None
            self.pending_text = None
            self.pending_count = 0
            return None
        key = word.lower()
        if key == self.last_typed_key:
            self.pending_key = None
            self.pending_text = None
            self.pending_count = 0
            return None
        if key == self.pending_key:
            self.pending_count += 1
        else:
            self.pending_key = key
            self.pending_text = word
            self.pending_count = 1
        if word.islower():
            # OCR case can flicker; prefer the lowercase reading when present.
            self.pending_text = word
        if self.pending_count >= self.confirm_reads:
            confirmed = self.pending_text or word
            self.last_typed_key = key
            self.last_emitted_key = key
            self.pending_key = None
            self.pending_text = None
            self.pending_count = 0
            return confirmed
        return None


class AutomatorWorker(QThread):
    """Captures the selected region, runs OCR and types newly confirmed words."""

    candidate = pyqtSignal(str, float, str)     # word, ocr_ms, raw OCR text
    typed = pyqtSignal(str, float, float, int)  # word, response_ms, ocr_ms, chars
    skipped = pyqtSignal(str, float, str)       # hyphenated word label, ocr_ms, raw OCR text
    status_changed = pyqtSignal(str, str)       # status code, display text
    failed = pyqtSignal(str)
    run_finished = pyqtSignal(str)              # reason: user | focus | error

    POLL_INTERVAL_S = 0.004
    RECHECK_INTERVAL_S = 0.25
    # After typing, wait this long for the page to process the keys before
    # treating the word as stalled and repairing it.
    VERIFY_SETTLE_S = 0.05
    MAX_REPAIR_ATTEMPTS = 6
    # Word mode: when repairing the remaining letters does not move the game
    # forward, refocus and type the whole word again from scratch (up to
    # MAX_STUCK_RESTARTS times) instead of waiting forever.
    STUCK_RESTART_S = 0.35
    MAX_STUCK_RESTARTS = 3
    # Line mode: if the same text is still on screen this long after typing,
    # the page probably did not accept the input (wrong character / lost
    # keys), so clear the input box and type it again (up to LINE_MAX_RETRIES).
    LINE_STUCK_TIMEOUT_S = 1.2
    LINE_MAX_RETRIES = 3

    def __init__(
        self,
        region: Region,
        target_hwnd: int,
        word_interval_ms: int = 150,
        char_interval_ms: int = 0,
        confirm_reads: int = 2,
        skip_hyphenated: bool = True,
        mode: str = "word",
        auto_repair: bool = True,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.region = region
        self.target_hwnd = int(target_hwnd)
        self.word_interval_ms = max(0, int(word_interval_ms))
        self.char_interval_ms = max(0, int(char_interval_ms))
        self.confirm_reads = max(1, int(confirm_reads))
        self.skip_hyphenated = bool(skip_hyphenated)
        self.mode = "line" if str(mode).lower() == "line" else "word"
        self.auto_repair = bool(auto_repair)
        self._stop_event = threading.Event()
        self._finish_reason = "user"

    def request_stop(self) -> None:
        self._stop_event.set()

    def run(self) -> None:  # noqa: D401 - QThread entry point
        try:
            asyncio.run(self._run())
        except Exception as exc:  # noqa: BLE001 - surface every failure to the UI
            self._finish_reason = "error"
            self.failed.emit(self._friendly_error(exc))
        finally:
            self.run_finished.emit(self._finish_reason)

    @staticmethod
    def _friendly_error(exc: Exception) -> str:
        if isinstance(exc, (OcrUnavailableError, InputBlockedError)):
            return str(exc)
        message = str(exc)
        if message.startswith(("无法截取", "屏幕捕获组件")):
            return message
        return f"运行出错：{message}"

    async def _run(self) -> None:
        engine = create_ocr_engine()  # may raise OcrUnavailableError
        try:
            import mss

            screenshotter = mss.MSS() if hasattr(mss, "MSS") else mss.mss()
        except Exception as exc:  # pragma: no cover - depends on host packages
            raise RuntimeError("屏幕捕获组件（mss）不可用，请重新安装依赖。") from exc

        rect = self.region.as_mss()
        try:
            await self._scan_loop(engine, screenshotter, rect)
        finally:
            close = getattr(screenshotter, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:
                    pass

    async def _scan_loop(self, engine: WindowsOcrEngine, screenshotter, rect: dict) -> None:
        gate = WordGate(self.confirm_reads)
        last_signature = None
        last_ocr_at = 0.0
        next_allowed = 0.0
        last_skipped_key: str | None = None
        # The word we typed most recently and still expect to see completed.
        pending_word: str | None = None
        last_typed_word: str | None = None
        pending_typed_at = 0.0
        pending_attempts = 0
        pending_clicked = False
        pending_restarts = 0
        stuck_notified = False
        self.status_changed.emit("scanning", "扫描中")

        while not self._stop_event.is_set():
            now = time.perf_counter()
            if pending_word is None and now < next_allowed:
                await asyncio.sleep(min(next_allowed - now, 0.02))
                continue

            # Never inject keys once focus has left the target window.
            if get_foreground_window() != self.target_hwnd:
                self._finish_reason = "focus"
                return

            capture_started = time.perf_counter()
            try:
                shot = screenshotter.grab(rect)
            except Exception as exc:
                raise RuntimeError("无法截取屏幕区域，请重新框选。") from exc
            raw = np.frombuffer(shot.bgra, dtype=np.uint8).reshape(shot.height, shot.width, 4)
            signature = (shot.height, shot.width, zlib.crc32(raw))

            now = time.perf_counter()
            changed = signature != last_signature
            # While nothing moves and no word is awaiting confirmation, skip OCR.
            # Right after typing, keep re-checking for a short while to verify
            # that the word really completed (and repair it if it did not).
            verifying_recently = pending_word is not None and (now - pending_typed_at) < 0.4
            if (
                not changed
                and gate.pending is None
                and not verifying_recently
                and (now - last_ocr_at) < self.RECHECK_INTERVAL_S
            ):
                await asyncio.sleep(self.POLL_INTERVAL_S)
                continue

            last_signature = signature
            last_ocr_at = now
            outcome = await engine.recognize(raw, mode=self.mode)
            if self._stop_event.is_set():
                return

            # Hyphenated words (air-conditioner, ...) can be skipped entirely in
            # word mode: nothing is typed and the loop waits for the next word.
            # In line mode hyphens are part of the text and get typed as-is.
            if self.mode == "word" and self.skip_hyphenated and outcome.has_dash:
                label = dash_label(outcome.raw_text, outcome.word)
                key = (outcome.word or label).lower()
                if key != last_skipped_key:
                    last_skipped_key = key
                    self.skipped.emit(label, outcome.ocr_ms, outcome.raw_text)
                pending_word = None
                pending_attempts = 0
                pending_clicked = False
                pending_restarts = 0
                stuck_notified = False
                gate.feed(None)
                await asyncio.sleep(self.POLL_INTERVAL_S)
                continue
            last_skipped_key = None

            word = outcome.word

            # ---- verify that the word we typed actually completed ----------
            # Word mode with auto-repair: games highlight typed letters in
            # green, so the green prefix tells how far typing got; we send the
            # missing letters, or refocus and retype the whole word from scratch
            # when the page still does not advance (never wait forever).
            # Line mode with auto-repair: the source text usually stays on
            # screen after typing, so a line that is still unchanged after a
            # while was probably not accepted (wrong character / lost keys) -
            # clear the input box and type it again.
            repair_enabled = self.mode == "word" and self.auto_repair
            if pending_word is not None:
                if not word:
                    await asyncio.sleep(self.POLL_INTERVAL_S)
                    continue
                same = word.lower() == pending_word.lower()
                if (
                    not same
                    and repair_enabled
                    and len(word) < len(pending_word)
                    and word.lower() in pending_word.lower()
                ):
                    # A fragment of the typed word (OCR dropped the highlighted
                    # first letter).  If green letters are visible the word is
                    # still being typed; otherwise it may be a genuinely new
                    # word that happens to be a substring.
                    same = count_progress(raw) > 0
                if same:
                    if now - pending_typed_at < self.VERIFY_SETTLE_S:
                        await asyncio.sleep(self.POLL_INTERVAL_S)
                        continue
                    if not repair_enabled:
                        # Auto-repair off: just wait for the text to change.
                        # Line mode with auto-repair on: a typing page that did
                        # not advance after the line was typed means the input
                        # was wrong; clear the input box and retype the line.
                        if (
                            self.mode == "line"
                            and self.auto_repair
                            and now - pending_typed_at >= self.LINE_STUCK_TIMEOUT_S
                        ):
                            if pending_attempts <= self.LINE_MAX_RETRIES:
                                if get_foreground_window() != self.target_hwnd:
                                    self._finish_reason = "focus"
                                    return
                                self.status_changed.emit("repairing", "正在修正")
                                send_backspace(len(pending_word) + 2)
                                await asyncio.sleep(0.02)
                                send_text(pending_word, self.char_interval_ms)
                                pending_typed_at = time.perf_counter()
                                pending_attempts += 1
                                last_signature = None
                                await asyncio.sleep(self.POLL_INTERVAL_S)
                                continue
                            if not stuck_notified:
                                stuck_notified = True
                                self.status_changed.emit("stuck", "卡住了")
                        await asyncio.sleep(self.POLL_INTERVAL_S)
                        continue
                    progress = count_progress(raw)
                    progress = max(0, min(len(pending_word), int(progress)))
                    if pending_attempts >= self.MAX_REPAIR_ATTEMPTS:
                        # Repairing the remaining letters did not move the game
                        # forward (wrong OCR reading, lost focus, ...).  Retype
                        # the whole word from scratch instead of waiting forever;
                        # on a green-progress game a word typed again completes
                        # even after a wrong letter.
                        if pending_restarts < self.MAX_STUCK_RESTARTS:
                            pending_restarts += 1
                            if get_foreground_window() != self.target_hwnd:
                                self._finish_reason = "focus"
                                return
                            if progress == 0:
                                click_at(
                                    self.region.left + self.region.width // 2,
                                    self.region.top + self.region.height // 2,
                                )
                                await asyncio.sleep(0.03)
                                if get_foreground_window() != self.target_hwnd:
                                    self._finish_reason = "focus"
                                    return
                            gate.reset_typed()
                            pending_word = None
                            last_typed_word = None
                            pending_attempts = 0
                            pending_clicked = False
                            stuck_notified = False
                            next_allowed = time.perf_counter() + self.STUCK_RESTART_S
                            last_signature = None
                            last_ocr_at = 0.0
                            self.status_changed.emit("repairing", "正在修正")
                            await asyncio.sleep(self.POLL_INTERVAL_S)
                            continue
                        if not stuck_notified:
                            stuck_notified = True
                            self.status_changed.emit("stuck", "卡住了")
                        await asyncio.sleep(self.POLL_INTERVAL_S)
                        continue
                    remaining = pending_word[progress:]
                    if not remaining:
                        await asyncio.sleep(self.POLL_INTERVAL_S)
                        continue
                    if get_foreground_window() != self.target_hwnd:
                        self._finish_reason = "focus"
                        return
                    if progress == 0 and not pending_clicked:
                        # Nothing was accepted.  The page may have lost keyboard
                        # focus (e.g. a click outside the word box): a single
                        # click on the word restores it.
                        click_at(
                            self.region.left + self.region.width // 2,
                            self.region.top + self.region.height // 2,
                        )
                        pending_clicked = True
                        await asyncio.sleep(0.03)
                        if get_foreground_window() != self.target_hwnd:
                            self._finish_reason = "focus"
                            return
                    self.status_changed.emit("repairing", "正在修正")
                    send_text(remaining, self.char_interval_ms)
                    pending_typed_at = time.perf_counter()
                    pending_attempts += 1
                    last_signature = None
                    await asyncio.sleep(self.POLL_INTERVAL_S)
                    continue
                # A different word is on screen.  If green letters are visible
                # the game is still on the pending word, so this reading is a
                # corrected spelling of it (the first reading was misread):
                # keep repairing with the corrected word.
                if repair_enabled and count_progress(raw) > 0:
                    pending_word = word
                    last_typed_word = word
                    pending_attempts = 1
                    stuck_notified = False
                    continue
                # Otherwise the typed word completed.
                pending_word = None
                pending_attempts = 0
                pending_clicked = False
                pending_restarts = 0
                stuck_notified = False
                if now < next_allowed:
                    # The interval wait ends with a fresh read of the new word.
                    last_ocr_at = 0.0
                    await asyncio.sleep(min(next_allowed - now, 0.02))
                    continue
            elif word and last_typed_word and word.lower() == gate.last_typed_key:
                # OCR flickered right after typing: the word we already typed is
                # still displayed, so resume verifying/repairing it instead of
                # ignoring it as "already typed".
                pending_word = last_typed_word
                pending_typed_at = now - self.VERIFY_SETTLE_S
                pending_attempts = 1
                pending_clicked = False
                continue

            emit_word = gate.should_emit(word)
            if emit_word:
                self.candidate.emit(emit_word, outcome.ocr_ms, outcome.raw_text)
                if gate.confirm_reads > 1 and emit_word.lower() != gate.last_typed_key:
                    self.status_changed.emit("confirming", "确认中")

            to_type = gate.feed(word)
            if to_type is None:
                await asyncio.sleep(self.POLL_INTERVAL_S)
                continue

            if get_foreground_window() != self.target_hwnd:
                self._finish_reason = "focus"
                return

            self.status_changed.emit("typing", "正在输入")
            send_text(to_type, self.char_interval_ms)
            typed_at = time.perf_counter()
            response_ms = (typed_at - capture_started) * 1000.0
            self.typed.emit(to_type, response_ms, outcome.ocr_ms, len(to_type))

            pending_word = to_type
            last_typed_word = to_type
            pending_typed_at = typed_at
            pending_attempts = 1
            pending_clicked = False
            next_allowed = typed_at + self.word_interval_ms / 1000.0
            last_signature = None
            if self.word_interval_ms > 0:
                self.status_changed.emit("waiting", f"间隔 {self.word_interval_ms} ms")
            else:
                self.status_changed.emit("scanning", "扫描中")
            await asyncio.sleep(0.002)

        self._finish_reason = "user"
