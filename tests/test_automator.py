import asyncio
import sys
import unittest
from unittest import mock

import numpy as np

from snaptype.automator import AutomatorWorker, WordGate, dash_label
from snaptype.ocr import OcrOutcome
from snaptype.region import Region


class WordGateTests(unittest.TestCase):
    def test_requires_two_readings_by_default(self):
        gate = WordGate(2)
        self.assertIsNone(gate.feed("accommodate"))
        self.assertEqual(gate.feed("accommodate"), "accommodate")
        self.assertIsNone(gate.feed("accommodate"))  # already typed

    def test_single_reading_mode_is_immediate(self):
        gate = WordGate(1)
        self.assertEqual(gate.feed("queue"), "queue")
        self.assertIsNone(gate.feed("queue"))

    def test_flicker_resets_confirmation(self):
        gate = WordGate(2)
        self.assertIsNone(gate.feed("rhythm"))
        self.assertIsNone(gate.feed("rhyth"))
        self.assertIsNone(gate.feed("rhythm"))
        self.assertEqual(gate.feed("rhythm"), "rhythm")

    def test_empty_readings_do_not_forget_last_typed(self):
        gate = WordGate(2)
        gate.feed("queue")
        self.assertEqual(gate.feed("queue"), "queue")
        self.assertIsNone(gate.feed(None))
        self.assertIsNone(gate.feed(""))
        # A blurry frame of the old word must not trigger a second typing.
        self.assertIsNone(gate.feed("queue"))
        self.assertIsNone(gate.feed("queue"))
        # A genuinely new word is confirmed normally.
        self.assertIsNone(gate.feed("rhythm"))
        self.assertEqual(gate.feed("rhythm"), "rhythm")

    def test_next_word_types_normally_after_blank_transition(self):
        gate = WordGate(1)
        self.assertEqual(gate.feed("first"), "first")
        self.assertIsNone(gate.feed(None))
        self.assertEqual(gate.feed("second"), "second")
        self.assertIsNone(gate.feed("second"))

    def test_case_insensitive_deduplication(self):
        gate = WordGate(2)
        self.assertIsNone(gate.feed("Accommodate"))
        self.assertEqual(gate.feed("accommodate"), "accommodate")
        self.assertIsNone(gate.feed("Accommodate"))

    def test_prefers_lowercase_reading_when_available(self):
        gate = WordGate(2)
        gate.feed("Accommodate")
        self.assertEqual(gate.feed("accommodate"), "accommodate")

    def test_should_emit_only_new_candidates(self):
        gate = WordGate(2)
        self.assertEqual(gate.should_emit("queue"), "queue")
        self.assertIsNone(gate.should_emit("queue"))
        self.assertIsNone(gate.feed("queue"))
        self.assertEqual(gate.feed("queue"), "queue")
        self.assertIsNone(gate.should_emit("queue"))
        self.assertEqual(gate.should_emit("rhythm"), "rhythm")
        self.assertIsNone(gate.should_emit("rhythm"))
        # Flicker back to the already-typed word must not be shown again.
        self.assertIsNone(gate.should_emit("queue"))
        self.assertIsNone(gate.should_emit("rhythm"))

    def test_pending_property_tracks_unconfirmed_candidate(self):
        gate = WordGate(2)
        self.assertIsNone(gate.pending)
        gate.feed("queue")
        self.assertEqual(gate.pending, "queue")
        gate.feed(None)
        self.assertIsNone(gate.pending)

    def test_reset_typed_allows_the_same_word_again(self):
        gate = WordGate(2)
        gate.feed("queue")
        self.assertEqual(gate.feed("queue"), "queue")
        self.assertIsNone(gate.feed("queue"))  # already typed
        gate.reset_typed()
        self.assertEqual(gate.should_emit("queue"), "queue")  # shown as candidate again
        self.assertIsNone(gate.feed("queue"))  # needs confirmation again
        self.assertEqual(gate.feed("queue"), "queue")


class DashLabelTests(unittest.TestCase):
    def test_picks_the_line_containing_the_dash(self):
        raw = "air-conditioner | air conditioner"
        self.assertEqual(dash_label(raw, "airconditioner"), "air-conditioner")

    def test_falls_back_to_word_when_no_line_has_a_dash(self):
        self.assertEqual(dash_label("airline | airline", "airline"), "airline")
        self.assertEqual(dash_label("", None), "带横杠的单词")


class _FakeShot:
    def __init__(self, payload: bytes, width: int = 8, height: int = 4) -> None:
        self.bgra = payload
        self.width = width
        self.height = height


class _FakeScreenshotter:
    def __init__(self) -> None:
        self.calls = 0

    def grab(self, rect):
        self.calls += 1
        # Every frame differs so the static-screen shortcut never skips OCR.
        frame = np.full((4, 8, 4), self.calls % 256, dtype=np.uint8)
        return _FakeShot(frame.tobytes())


class _ScriptedEngine:
    def __init__(self, outcomes, worker: AutomatorWorker) -> None:
        self.outcomes = list(outcomes)
        self.worker = worker

    async def recognize(self, frame, mode="word"):
        if not self.outcomes:
            self.worker.request_stop()
            return OcrOutcome(None, "", 1.0)
        return self.outcomes.pop(0)


class WorkerSkipTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            from PyQt6.QtWidgets import QApplication
        except Exception as exc:  # pragma: no cover
            raise unittest.SkipTest(f"PyQt6 unavailable: {exc}")
        cls.app = QApplication.instance() or QApplication(sys.argv[:1])

    def _run_worker(
        self,
        outcomes,
        skip_hyphenated: bool = True,
        progress=0,
        confirm_reads: int = 2,
        mode: str = "word",
        auto_repair: bool = True,
        configure=None,
    ):
        region = Region(left=0, top=0, width=8, height=4, screen=0)
        worker = AutomatorWorker(
            region=region,
            target_hwnd=4321,
            word_interval_ms=0,
            confirm_reads=confirm_reads,
            skip_hyphenated=skip_hyphenated,
            mode=mode,
            auto_repair=auto_repair,
        )
        worker.POLL_INTERVAL_S = 0.0
        worker.RECHECK_INTERVAL_S = 0.0
        worker.VERIFY_SETTLE_S = 0.0
        if configure is not None:
            configure(worker)
        typed, skipped, candidates, sent, events, backspaces, statuses = [], [], [], [], [], [], []
        worker.typed.connect(lambda w, r, o, c: typed.append(w))
        worker.skipped.connect(lambda label, o, raw: skipped.append(label))
        worker.candidate.connect(lambda w, o, raw: candidates.append(w))
        worker.status_changed.connect(lambda code, text: statuses.append(code))

        def fake_send(text, interval=0):
            sent.append(text)
            events.append(("send", text))

        def fake_backspace(count=1):
            backspaces.append(count)
            events.append(("backspace", count))
            return count

        def fake_click(x, y):
            events.append(("click", x, y))
            return True

        progress_calls = {"n": 0}

        def fake_progress(frame):
            # Visible progress only belongs to the stalled word's frames; a
            # different word afterwards starts fresh (0 green letters).
            progress_calls["n"] += 1
            return progress if progress_calls["n"] == 1 else 0

        engine = _ScriptedEngine(outcomes, worker)
        with mock.patch("snaptype.automator.get_foreground_window", return_value=4321), mock.patch(
            "snaptype.automator.send_text", side_effect=fake_send
        ), mock.patch(
            "snaptype.automator.send_backspace", side_effect=fake_backspace
        ), mock.patch("snaptype.automator.click_at", side_effect=fake_click), mock.patch(
            "snaptype.automator.count_progress", side_effect=fake_progress
        ):
            asyncio.run(worker._scan_loop(engine, _FakeScreenshotter(), region.as_mss()))
        return {
            "typed": typed,
            "skipped": skipped,
            "candidates": candidates,
            "sent": sent,
            "events": events,
            "backspaces": backspaces,
            "statuses": statuses,
        }

    @staticmethod
    def _dash(word="airconditioner", label="air-conditioner"):
        return OcrOutcome(word, f"{label} | {label}", 5.0, True, "preprocess", True)

    @staticmethod
    def _plain(word):
        return OcrOutcome(word, f"{word} | {word}", 4.0, True, "preprocess", False)

    def test_hyphenated_word_is_skipped_and_next_word_is_typed(self):
        outcomes = [
            self._dash(),
            self._dash(),
            self._plain("airline"),
            self._plain("airline"),
        ]
        res = self._run_worker(outcomes, skip_hyphenated=True)
        self.assertEqual(res["typed"], ["airline"])
        self.assertEqual(res["sent"], ["airline"])
        self.assertEqual(res["skipped"], ["air-conditioner"])  # reported once, not per frame
        self.assertEqual(res["candidates"], ["airline"])

    def test_hyphenated_word_is_typed_without_dash_when_switch_is_off(self):
        outcomes = [
            self._dash(),
            self._dash(),
            self._plain("queue"),
            self._plain("queue"),
        ]
        res = self._run_worker(outcomes, skip_hyphenated=False)
        self.assertEqual(res["typed"], ["airconditioner", "queue"])
        self.assertEqual(res["sent"], ["airconditioner", "queue"])
        self.assertEqual(res["skipped"], [])
        self.assertEqual(res["candidates"], ["airconditioner", "queue"])

    def test_completed_word_is_verified_and_next_word_typed(self):
        outcomes = [
            self._plain("queue"),
            self._plain("queue"),
            self._plain("rhythm"),
            self._plain("rhythm"),
        ]
        res = self._run_worker(outcomes, progress=0)
        self.assertEqual(res["typed"], ["queue", "rhythm"])
        self.assertEqual(res["sent"], ["queue", "rhythm"])
        self.assertEqual([e for e in res["events"] if e[0] == "click"], [])

    def test_stalled_word_is_repaired_with_only_the_remaining_letters(self):
        # "coherence" was typed, but the game stalled after 3 green letters
        # (c, o, h accepted; the 4th letter was misread).  Only the remaining
        # letters from index 3 ("erence") are sent.
        outcomes = [
            self._plain("coherence"),
            self._plain("coherence"),
            self._plain("coherence"),
            self._plain("queue"),
            self._plain("queue"),
        ]
        res = self._run_worker(outcomes, progress=3)
        self.assertEqual(res["typed"], ["coherence", "queue"])
        self.assertEqual(res["sent"], ["coherence", "erence", "queue"])
        self.assertEqual([e for e in res["events"] if e[0] == "click"], [])

    def test_misread_word_is_corrected_using_visible_progress(self):
        # "allege" was misread as "aliege" and typed: a, l were accepted (2
        # green letters), the rest were wrong.  The next frame reads the real
        # word; with progress visible it is treated as a corrected reading and
        # only the remaining letters "lege" are sent.
        outcomes = [
            self._plain("aliege"),
            self._plain("aliege"),
            self._plain("allege"),
            self._plain("allege"),
            self._plain("queue"),
            self._plain("queue"),
        ]
        progress_by_call = [2, 2, 0, 0, 0, 0, 0, 0, 0, 0]

        region = Region(left=0, top=0, width=8, height=4, screen=0)
        worker = AutomatorWorker(
            region=region, target_hwnd=4321, word_interval_ms=0, confirm_reads=2, skip_hyphenated=False
        )
        worker.POLL_INTERVAL_S = 0.0
        worker.RECHECK_INTERVAL_S = 0.0
        worker.VERIFY_SETTLE_S = 0.0
        typed, sent = [], []
        worker.typed.connect(lambda w, r, o, c: typed.append(w))
        engine = _ScriptedEngine(outcomes, worker)
        with mock.patch("snaptype.automator.get_foreground_window", return_value=4321), mock.patch(
            "snaptype.automator.send_text", side_effect=lambda text, interval=0: sent.append(text)
        ), mock.patch("snaptype.automator.click_at", return_value=True), mock.patch(
            "snaptype.automator.count_progress", side_effect=progress_by_call
        ):
            asyncio.run(worker._scan_loop(engine, _FakeScreenshotter(), region.as_mss()))
        self.assertEqual(typed, ["aliege", "queue"])
        self.assertEqual(sent, ["aliege", "lege", "queue"])

    def test_zero_progress_click_refocuses_then_retypes_the_word(self):
        # Nothing was accepted after typing "both" (the page lost focus inside
        # its input box): one click on the word restores focus, then retype.
        outcomes = [
            self._plain("both"),
            self._plain("both"),
            self._plain("both"),
            self._plain("coherence"),
            self._plain("coherence"),
        ]
        res = self._run_worker(outcomes, progress=0)
        self.assertEqual(res["typed"], ["both", "coherence"])
        self.assertEqual(res["sent"], ["both", "both", "coherence"])
        self.assertEqual(res["events"][:3], [("send", "both"), ("click", 4, 2), ("send", "both")])

    def test_fragment_misread_does_not_abandon_a_stalled_word(self):
        # The word "both" is still on screen but OCR flickers to "oth" (the
        # old highlighted-b misread).  The worker must come back to "both" and
        # repair it instead of treating it as already typed.
        outcomes = [
            self._plain("both"),
            self._plain("both"),
            self._plain("oth"),
            self._plain("both"),
            self._plain("both"),
            self._plain("queue"),
            self._plain("queue"),
        ]
        res = self._run_worker(outcomes, progress=0)
        self.assertEqual(res["typed"], ["both", "queue"])
        self.assertIn(("send", "both"), res["events"])
        self.assertEqual(sum(1 for e in res["events"] if e[0] == "click"), 1)
        self.assertEqual(res["sent"][-1], "queue")

    def test_stuck_word_is_retyped_from_scratch_instead_of_freezing(self):
        # The page never accepts "both" (wrong OCR reading / stuck input), so
        # the repair attempts are used up.  The worker must not just sleep
        # forever: it refocuses and types the word again from scratch (gate
        # reset so the same word can be confirmed and typed again).
        outcomes = [self._plain("both")] * 10 + [self._plain("queue")] * 2

        def configure(worker):
            worker.MAX_REPAIR_ATTEMPTS = 2
            worker.MAX_STUCK_RESTARTS = 1
            worker.STUCK_RESTART_S = 0.0

        res = self._run_worker(outcomes, progress=0, configure=configure)
        self.assertEqual(res["typed"], ["both", "both", "queue"])
        # typed, one repair, restarted from scratch, one repair, then give up
        self.assertEqual(res["sent"], ["both", "both", "both", "both", "queue"])
        self.assertEqual(sum(1 for e in res["events"] if e[0] == "click"), 3)
        self.assertEqual(res["statuses"].count("stuck"), 1)

    def test_line_mode_retries_when_text_stays_on_screen(self):
        # Line mode: the source line stays on screen after typing.  If the page
        # did not advance (wrong character), clearing the input box and typing
        # the line again beats waiting forever.
        text = "我是中国人。"
        outcomes = [self._plain(text)] * 6 + [self._plain("下一句。")] * 2

        def configure(worker):
            worker.LINE_STUCK_TIMEOUT_S = 0.0
            worker.LINE_MAX_RETRIES = 3

        res = self._run_worker(outcomes, mode="line", configure=configure)
        self.assertEqual(res["typed"], [text, "下一句。"])
        self.assertEqual(res["sent"], [text, text, text, text, "下一句。"])
        self.assertEqual(res["backspaces"], [len(text) + 2] * 3)
        self.assertEqual(res["statuses"].count("stuck"), 1)

    def test_line_mode_without_auto_repair_waits_for_text_to_change(self):
        text = "我是中国人。"
        outcomes = [self._plain(text)] * 5 + [self._plain("下一句。")] * 2

        def configure(worker):
            worker.LINE_STUCK_TIMEOUT_S = 0.0

        res = self._run_worker(outcomes, mode="line", auto_repair=False, configure=configure)
        self.assertEqual(res["typed"], [text, "下一句。"])
        self.assertEqual(res["sent"], [text, "下一句。"])
        self.assertEqual(res["backspaces"], [])
        self.assertNotIn("stuck", res["statuses"])

    def test_skip_switch_can_be_toggled_while_running(self):
        region = Region(left=0, top=0, width=8, height=4, screen=0)
        worker = AutomatorWorker(region=region, target_hwnd=4321, confirm_reads=2, skip_hyphenated=True)
        worker.POLL_INTERVAL_S = 0.0
        worker.RECHECK_INTERVAL_S = 0.0
        worker.VERIFY_SETTLE_S = 0.0
        worker.word_interval_ms = 0
        typed, skipped, sent = [], [], []

        class TogglingEngine(_ScriptedEngine):
            async def recognize(self, frame, mode="word"):
                # First frame: switch is on, the word is skipped.  Then the
                # user flips the switch off while the same word is still shown.
                if len(self.outcomes) <= 2:
                    worker.skip_hyphenated = False
                return await super().recognize(frame, mode=mode)

        worker.typed.connect(lambda w, r, o, c: typed.append(w))
        worker.skipped.connect(lambda label, o, raw: skipped.append(label))
        outcomes = [self._dash(), self._dash(), self._dash()]
        engine = TogglingEngine(outcomes, worker)
        with mock.patch("snaptype.automator.get_foreground_window", return_value=4321), mock.patch(
            "snaptype.automator.send_text", side_effect=lambda text, interval=0: sent.append(text)
        ), mock.patch("snaptype.automator.click_at", return_value=True), mock.patch(
            "snaptype.automator.count_progress", return_value=0
        ):
            asyncio.run(worker._scan_loop(engine, _FakeScreenshotter(), region.as_mss()))
        self.assertEqual(skipped, ["air-conditioner"])
        self.assertEqual(typed, ["airconditioner"])
        self.assertEqual(sent, ["airconditioner"])


if __name__ == "__main__":
    unittest.main()
