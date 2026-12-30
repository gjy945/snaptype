"""Ultra-fast keyboard injection through Win32 SendInput (scan-code based)."""

from __future__ import annotations

import ctypes
import time
from ctypes import wintypes

from .winutil import ensure_english_layout, get_foreground_window

user32 = ctypes.WinDLL("user32", use_last_error=True)
ULONG_PTR = ctypes.c_size_t

INPUT_KEYBOARD = 1
INPUT_MOUSE = 0
KEYEVENTF_KEYUP = 0x0002
KEYEVENTF_UNICODE = 0x0004
KEYEVENTF_SCANCODE = 0x0008
SCANCODE_SHIFT = 0x2A
SCANCODE_ENTER = 0x1C
SCANCODE_BACKSPACE = 0x0E

MOUSEEVENTF_MOVE = 0x0001
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
MOUSEEVENTF_ABSOLUTE = 0x8000
MOUSEEVENTF_VIRTUALDESK = 0x4000
SM_XVIRTUALSCREEN = 76
SM_YVIRTUALSCREEN = 77
SM_CXVIRTUALSCREEN = 78
SM_CYVIRTUALSCREEN = 79

# Set 1 scan codes for the 26 letter keys (physical US-QWERTY positions).
LETTER_SCANCODES: dict[str, int] = {
    "Q": 0x10, "W": 0x11, "E": 0x12, "R": 0x13, "T": 0x14, "Y": 0x15, "U": 0x16,
    "I": 0x17, "O": 0x18, "P": 0x19, "A": 0x1E, "S": 0x1F, "D": 0x20, "F": 0x21,
    "G": 0x22, "H": 0x23, "J": 0x24, "K": 0x25, "L": 0x26, "Z": 0x2C, "X": 0x2D,
    "C": 0x2E, "V": 0x2F, "B": 0x30, "N": 0x31, "M": 0x32,
}

# US-layout scan codes for digits, punctuation and space: char -> (scan, shift).
PUNCT_SCANCODES: dict[str, tuple[int, bool]] = {
    "1": (0x02, False), "2": (0x03, False), "3": (0x04, False), "4": (0x05, False),
    "5": (0x06, False), "6": (0x07, False), "7": (0x08, False), "8": (0x09, False),
    "9": (0x0A, False), "0": (0x0B, False),
    "!": (0x02, True), "@": (0x03, True), "#": (0x04, True), "$": (0x05, True),
    "%": (0x06, True), "^": (0x07, True), "&": (0x08, True), "*": (0x09, True),
    "(": (0x0A, True), ")": (0x0B, True),
    "-": (0x0C, False), "_": (0x0C, True), "=": (0x0D, False), "+": (0x0D, True),
    "[": (0x1A, False), "{": (0x1A, True), "]": (0x1B, False), "}": (0x1B, True),
    "\\": (0x2B, False), "|": (0x2B, True),
    ";": (0x27, False), ":": (0x27, True), "'": (0x28, False), '"': (0x28, True),
    "`": (0x29, False), "~": (0x29, True),
    ",": (0x33, False), "<": (0x33, True), ".": (0x34, False), ">": (0x34, True),
    "/": (0x35, False), "?": (0x35, True),
    " ": (0x39, False),
}


class InputBlockedError(RuntimeError):
    """Raised when Windows refuses to inject keyboard input."""


class KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", wintypes.WORD),
        ("wScan", wintypes.WORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ULONG_PTR),
    ]


class MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ULONG_PTR),
    ]


class _INPUTUNION(ctypes.Union):
    _fields_ = [("ki", KEYBDINPUT), ("mi", MOUSEINPUT)]


class INPUT(ctypes.Structure):
    _anonymous_ = ("u",)
    _fields_ = [("type", wintypes.DWORD), ("u", _INPUTUNION)]


class POINT(ctypes.Structure):
    _fields_ = [("x", wintypes.LONG), ("y", wintypes.LONG)]


user32.SendInput.argtypes = [wintypes.UINT, ctypes.POINTER(INPUT), ctypes.c_int]
user32.SendInput.restype = wintypes.UINT
user32.GetSystemMetrics.argtypes = [ctypes.c_int]
user32.GetSystemMetrics.restype = ctypes.c_int
user32.GetCursorPos.argtypes = [ctypes.POINTER(POINT)]
user32.GetCursorPos.restype = wintypes.BOOL
user32.SetCursorPos.argtypes = [ctypes.c_int, ctypes.c_int]
user32.SetCursorPos.restype = wintypes.BOOL


def _key_event(scan_code: int, key_up: bool) -> INPUT:
    flags = KEYEVENTF_SCANCODE | (KEYEVENTF_KEYUP if key_up else 0)
    event = INPUT()
    event.type = INPUT_KEYBOARD
    event.ki = KEYBDINPUT(wVk=0, wScan=scan_code, dwFlags=flags, time=0, dwExtraInfo=0)
    return event


def _unicode_event(code_unit: int, key_up: bool) -> INPUT:
    flags = KEYEVENTF_UNICODE | (KEYEVENTF_KEYUP if key_up else 0)
    event = INPUT()
    event.type = INPUT_KEYBOARD
    event.ki = KEYBDINPUT(wVk=0, wScan=code_unit, dwFlags=flags, time=0, dwExtraInfo=0)
    return event


def _unicode_events(char: str) -> list[INPUT]:
    """Send any character (中文、全角标点、带重音的字母) as a UTF-16 code unit."""
    data = char.encode("utf-16-le")
    units = [int.from_bytes(data[i : i + 2], "little") for i in range(0, len(data), 2)]
    events = [_unicode_event(unit, False) for unit in units]
    events.extend(_unicode_event(unit, True) for unit in reversed(units))
    return events


def build_char_events(char: str) -> list[INPUT]:
    """Build keydown/keyup events for one character.

    Letters, digits, punctuation and space use physical scan codes (US layout,
    Shift where needed); any other character (CJK, full-width punctuation,
    accented letters) is injected directly as Unicode.
    """
    if len(char) != 1:
        return []
    if char.isascii() and char.isalpha():
        upper = char.upper()
        scan = LETTER_SCANCODES[upper]
        if char.isupper():
            return [
                _key_event(SCANCODE_SHIFT, False),
                _key_event(scan, False),
                _key_event(scan, True),
                _key_event(SCANCODE_SHIFT, True),
            ]
        return [_key_event(scan, False), _key_event(scan, True)]
    if char in PUNCT_SCANCODES:
        scan, shift = PUNCT_SCANCODES[char]
        if shift:
            return [
                _key_event(SCANCODE_SHIFT, False),
                _key_event(scan, False),
                _key_event(scan, True),
                _key_event(SCANCODE_SHIFT, True),
            ]
        return [_key_event(scan, False), _key_event(scan, True)]
    if char in ("\n", "\r"):
        return [_key_event(SCANCODE_ENTER, False), _key_event(SCANCODE_ENTER, True)]
    if ord(char) < 32 or ord(char) == 127:
        return []
    return _unicode_events(char)


def build_text_events(text: str) -> list[INPUT]:
    events: list[INPUT] = []
    for char in text:
        events.extend(build_char_events(char))
    return events


def _send_events(events: list[INPUT]) -> None:
    if not events:
        return
    array = (INPUT * len(events))(*events)
    sent = int(user32.SendInput(len(events), array, ctypes.sizeof(INPUT)))
    if sent != len(events):
        error = ctypes.get_last_error()
        raise InputBlockedError(
            "键盘输入被系统拦截。若目标窗口以管理员身份运行，请以管理员身份运行 SnapType 后重试。"
            + (f"（WinError {error}）" if error else "")
        )


def _mouse_event(flags: int, ax: int, ay: int) -> INPUT:
    event = INPUT()
    event.type = INPUT_MOUSE
    event.mi = MOUSEINPUT(dx=ax, dy=ay, mouseData=0, dwFlags=flags, time=0, dwExtraInfo=0)
    return event


def build_click_events(x: int, y: int) -> list[INPUT]:
    """Build a left-button click at physical screen coordinates (x, y)."""
    vx = int(user32.GetSystemMetrics(SM_XVIRTUALSCREEN))
    vy = int(user32.GetSystemMetrics(SM_YVIRTUALSCREEN))
    vw = int(user32.GetSystemMetrics(SM_CXVIRTUALSCREEN))
    vh = int(user32.GetSystemMetrics(SM_CYVIRTUALSCREEN))
    if vw <= 1 or vh <= 1:
        return []
    ax = int(round((x - vx) * 65535.0 / (vw - 1)))
    ay = int(round((y - vy) * 65535.0 / (vh - 1)))
    flags = MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK
    return [
        _mouse_event(flags | MOUSEEVENTF_LEFTDOWN, ax, ay),
        _mouse_event(flags | MOUSEEVENTF_LEFTUP, ax, ay),
    ]


def click_at(x: int, y: int, restore_cursor: bool = True) -> bool:
    """Click at physical screen coordinates (x, y) without moving the user's
    cursor permanently.

    Used as a recovery step: some typing pages only accept keys while their
    input box is focused, and a single click on the word restores focus.
    """
    events = build_click_events(x, y)
    if not events:
        return False
    original = POINT()
    has_original = bool(user32.GetCursorPos(ctypes.byref(original)))
    _send_events(events)
    if restore_cursor and has_original:
        time.sleep(0.02)
        user32.SetCursorPos(original.x, original.y)
    return True


def build_backspace_events(count: int = 1) -> list[INPUT]:
    """Build ``count`` Backspace press/release pairs."""
    events: list[INPUT] = []
    for _ in range(max(0, int(count))):
        events.append(_key_event(SCANCODE_BACKSPACE, False))
        events.append(_key_event(SCANCODE_BACKSPACE, True))
    return events


def send_backspace(count: int = 1) -> int:
    """Press Backspace ``count`` times (clear a stuck input box before retyping)."""
    if count <= 0:
        return 0
    _send_events(build_backspace_events(count))
    return int(count)


def send_text(text: str, char_interval_ms: float = 0.0, hwnd: int | None = None) -> int:
    """Type text into the foreground window (or ``hwnd``'s thread).

    Letters, digits, punctuation and spaces are sent as physical scan codes;
    CJK and other characters are injected as Unicode.  If the target window is
    using an IME layout (e.g. Chinese Pinyin) and the text contains ASCII, the
    window's thread is first switched to an English keyboard layout so the
    simulated keys arrive as letters instead of being eaten as composition.

    With ``char_interval_ms`` at 0 the whole text is submitted in a single
    SendInput call (all keydown/keyup events are processed in order), which is
    the fastest and most reliable option for browser typing games.
    Returns the number of characters sent.
    """
    chars = [c for c in text if build_char_events(c)]
    if not chars:
        return 0
    target_hwnd = hwnd if hwnd is not None else get_foreground_window()
    if any(c.isascii() for c in chars):
        ensure_english_layout(target_hwnd)
    if char_interval_ms <= 0:
        _send_events(build_text_events("".join(chars)))
        return len(chars)
    delay = float(char_interval_ms) / 1000.0
    for index, char in enumerate(chars):
        _send_events(build_char_events(char))
        if index != len(chars) - 1:
            time.sleep(delay)
    return len(chars)
