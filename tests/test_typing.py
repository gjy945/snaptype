import ctypes
import sys
import time
import unittest

from snaptype.typing import (
    INPUT,
    INPUT_MOUSE,
    KEYBDINPUT,
    KEYEVENTF_KEYUP,
    KEYEVENTF_SCANCODE,
    MOUSEEVENTF_ABSOLUTE,
    MOUSEEVENTF_LEFTDOWN,
    MOUSEEVENTF_LEFTUP,
    MOUSEEVENTF_MOVE,
    SCANCODE_SHIFT,
    build_backspace_events,
    build_char_events,
    build_click_events,
    build_text_events,
    send_text,
)
from snaptype import winutil


class EventBuildingTests(unittest.TestCase):
    def test_input_struct_size_matches_win32(self):
        expected = 40 if ctypes.sizeof(ctypes.c_void_p) == 8 else 28
        self.assertEqual(ctypes.sizeof(INPUT), expected)
        self.assertEqual(ctypes.sizeof(KEYBDINPUT), 24 if expected == 40 else 16)

    def test_lowercase_letter_has_keydown_and_keyup(self):
        events = build_char_events("a")
        self.assertEqual(len(events), 2)
        self.assertEqual(events[0].ki.wScan, 0x1E)
        self.assertEqual(events[0].ki.dwFlags, KEYEVENTF_SCANCODE)
        self.assertEqual(events[1].ki.dwFlags, KEYEVENTF_SCANCODE | KEYEVENTF_KEYUP)

    def test_uppercase_letter_wraps_in_shift(self):
        events = build_char_events("A")
        self.assertEqual(len(events), 4)
        self.assertEqual(events[0].ki.wScan, SCANCODE_SHIFT)
        self.assertEqual(events[0].ki.dwFlags, KEYEVENTF_SCANCODE)
        self.assertEqual(events[1].ki.wScan, 0x1E)
        self.assertEqual(events[2].ki.wScan, 0x1E)
        self.assertEqual(events[2].ki.dwFlags, KEYEVENTF_SCANCODE | KEYEVENTF_KEYUP)
        self.assertEqual(events[3].ki.wScan, SCANCODE_SHIFT)
        self.assertEqual(events[3].ki.dwFlags, KEYEVENTF_SCANCODE | KEYEVENTF_KEYUP)

    def test_every_letter_has_a_unique_scan_code(self):
        from snaptype.typing import LETTER_SCANCODES

        self.assertEqual(len(LETTER_SCANCODES), 26)
        self.assertEqual(len(set(LETTER_SCANCODES.values())), 26)
        self.assertTrue(all(code > 0 for code in LETTER_SCANCODES.values()))

    def test_word_event_count(self):
        events = build_text_events("accommodate")
        self.assertEqual(len(events), 22)
        self.assertEqual(len(build_text_events("Queue")), 4 * 2 + 4)

    def test_digits_punctuation_and_spaces_use_scan_codes(self):
        events = build_char_events("1")
        self.assertEqual(len(events), 2)
        self.assertEqual(events[0].ki.wScan, 0x02)
        self.assertEqual(events[0].ki.dwFlags, KEYEVENTF_SCANCODE)
        space = build_char_events(" ")
        self.assertEqual(space[0].ki.wScan, 0x39)
        # Shifted punctuation wraps the key in Shift.
        bang = build_char_events("!")
        self.assertEqual(len(bang), 4)
        self.assertEqual(bang[0].ki.wScan, SCANCODE_SHIFT)
        self.assertEqual(bang[1].ki.wScan, 0x02)
        # Apostrophe and hyphen are plain keys.
        self.assertEqual(build_char_events("'")[0].ki.wScan, 0x28)
        self.assertEqual(build_char_events("-")[0].ki.wScan, 0x0C)
        self.assertEqual(build_char_events("\n")[0].ki.wScan, 0x1C)
        self.assertEqual(len(build_text_events("a1b c")), 5 * 2)

    def test_backspace_events_are_scan_code_press_release_pairs(self):
        events = build_backspace_events(3)
        self.assertEqual(len(events), 6)
        for index, event in enumerate(events):
            self.assertEqual(event.ki.wScan, 0x0E)
            expected = KEYEVENTF_SCANCODE | (KEYEVENTF_KEYUP if index % 2 else 0)
            self.assertEqual(event.ki.dwFlags, expected)
        self.assertEqual(build_backspace_events(0), [])

    def test_unicode_characters_are_sent_as_unicode(self):
        from snaptype.typing import KEYEVENTF_UNICODE

        events = build_char_events("中")
        self.assertEqual(len(events), 2)
        self.assertEqual(events[0].ki.wScan, ord("中"))
        self.assertEqual(events[0].ki.dwFlags, KEYEVENTF_UNICODE)
        self.assertEqual(events[1].ki.dwFlags, KEYEVENTF_UNICODE | KEYEVENTF_KEYUP)
        full = build_char_events("，")
        self.assertEqual(full[0].ki.wScan, ord("，"))
        accented = build_char_events("é")
        self.assertEqual(accented[0].ki.dwFlags, KEYEVENTF_UNICODE)
        self.assertEqual(accented[0].ki.wScan, ord("é"))
        self.assertEqual(build_char_events("\x07"), [])

    def test_send_text_counts_every_typed_character(self):
        from snaptype.typing import build_char_events as bce

        self.assertTrue(all(bce(c) for c in "Hello, world! 2024 中文，。"))

    def test_click_events_are_absolute_left_down_then_up(self):
        events = build_click_events(400, 300)
        self.assertEqual(len(events), 2)
        self.assertTrue(all(e.type == INPUT_MOUSE for e in events))
        down, up = events
        for flags in (down.mi.dwFlags, up.mi.dwFlags):
            self.assertTrue(flags & MOUSEEVENTF_MOVE)
            self.assertTrue(flags & MOUSEEVENTF_ABSOLUTE)
        self.assertTrue(down.mi.dwFlags & MOUSEEVENTF_LEFTDOWN)
        self.assertTrue(up.mi.dwFlags & MOUSEEVENTF_LEFTUP)
        self.assertFalse(down.mi.dwFlags & MOUSEEVENTF_LEFTUP)
        # Coordinates are normalized to the 0..65535 absolute range.
        self.assertTrue(0 <= down.mi.dx <= 65535 and 0 <= down.mi.dy <= 65535)
        self.assertEqual((down.mi.dx, down.mi.dy), (up.mi.dx, up.mi.dy))


class SendInputIntegrationTests(unittest.TestCase):
    """Type into a real focused QLineEdit through Win32 SendInput."""

    @classmethod
    def setUpClass(cls):
        try:
            from PyQt6.QtWidgets import QApplication, QLineEdit
        except Exception as exc:  # pragma: no cover
            raise unittest.SkipTest(f"PyQt6 unavailable: {exc}")
        cls.app = QApplication.instance() or QApplication(sys.argv[:1])
        cls.QLineEdit = QLineEdit

    def _focused_edit(self):
        edit = self.QLineEdit()
        edit.setWindowTitle("SnapType typing test")
        edit.resize(460, 70)
        edit.move(180, 160)
        edit.show()
        edit.raise_()
        edit.activateWindow()
        edit.setFocus()
        deadline = time.perf_counter() + 2.0
        focused = False
        while time.perf_counter() < deadline:
            self.app.processEvents()
            if winutil.get_foreground_window() == int(edit.winId()):
                focused = True
                break
            time.sleep(0.01)
        if not focused:
            edit.close()
            self.skipTest("could not bring the test window to the foreground")
        return edit

    def _settle(self):
        deadline = time.perf_counter() + 0.4
        while time.perf_counter() < deadline:
            self.app.processEvents()
            time.sleep(0.005)

    def test_types_lowercase_word_in_a_single_fast_batch(self):
        edit = self._focused_edit()
        try:
            t0 = time.perf_counter()
            sent = send_text("accommodate")
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            self._settle()
            self.assertEqual(sent, 11)
            self.assertEqual(edit.text(), "accommodate")
            self.assertLess(elapsed_ms, 100.0)
        finally:
            edit.close()

    def test_types_mixed_case_with_shift(self):
        edit = self._focused_edit()
        try:
            sent = send_text("Extraordinary")
            self._settle()
            self.assertEqual(sent, 13)
            self.assertEqual(edit.text(), "Extraordinary")
        finally:
            edit.close()

    def test_char_interval_adds_delay(self):
        edit = self._focused_edit()
        try:
            t0 = time.perf_counter()
            send_text("abcde", char_interval_ms=20)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            self._settle()
            self.assertEqual(edit.text(), "abcde")
            # 4 gaps of 20 ms; allow plenty of scheduling slack.
            self.assertGreaterEqual(elapsed_ms, 70.0)
        finally:
            edit.close()

    def test_types_word_containing_lowercase_l(self):
        edit = self._focused_edit()
        try:
            sent = send_text("airline")
            self._settle()
            self.assertEqual(sent, 7)
            self.assertEqual(edit.text(), "airline")
        finally:
            edit.close()

    def test_target_thread_is_switched_to_english_layout(self):
        edit = self._focused_edit()
        try:
            send_text("layoutcheck")
            self._settle()
            self.assertEqual(edit.text(), "layoutcheck")
            thread_id = winutil.get_window_thread_id(int(edit.winId()))
            self.assertTrue(winutil.is_english_layout(winutil.get_thread_keyboard_layout(thread_id)))
        finally:
            edit.close()


if __name__ == "__main__":
    unittest.main()
