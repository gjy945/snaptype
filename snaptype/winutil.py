"""Small Win32 helpers: monitors, DPI mapping, global hotkeys and window focus."""

from __future__ import annotations

import ctypes
import os
import time
from ctypes import wintypes
from dataclasses import dataclass

from .region import Region

user32 = ctypes.WinDLL("user32", use_last_error=True)

WM_HOTKEY = 0x0312
WM_INPUTLANGCHANGEREQUEST = 0x0050
MOD_NOREPEAT = 0x4000
VK_F8 = 0x77
VK_F9 = 0x78
VK_MENU = 0x12
KEYEVENTF_KEYUP = 0x0002
SW_SHOW = 5
SW_RESTORE = 9
GA_ROOT = 2
KLF_ACTIVATE = 0x0001


class _RECT(ctypes.Structure):
    _fields_ = [
        ("left", wintypes.LONG),
        ("top", wintypes.LONG),
        ("right", wintypes.LONG),
        ("bottom", wintypes.LONG),
    ]


class _MONITORINFOEXW(ctypes.Structure):
    _fields_ = [
        ("cbSize", wintypes.DWORD),
        ("rcMonitor", _RECT),
        ("rcWork", _RECT),
        ("dwFlags", wintypes.DWORD),
        ("szDevice", wintypes.WCHAR * 32),
    ]


_MONITORENUMPROC = ctypes.WINFUNCTYPE(
    wintypes.BOOL, wintypes.HANDLE, wintypes.HDC, ctypes.POINTER(_RECT), wintypes.LPARAM
)


class MSG(ctypes.Structure):
    _fields_ = [
        ("hwnd", wintypes.HWND),
        ("message", wintypes.UINT),
        ("wParam", wintypes.WPARAM),
        ("lParam", wintypes.LPARAM),
        ("time", wintypes.DWORD),
        ("pt", wintypes.POINT),
    ]


@dataclass(frozen=True)
class PhysicalMonitor:
    name: str
    left: int
    top: int
    width: int
    height: int


# --------------------------------------------------------------------------- DPI


def ensure_dpi_awareness() -> None:
    """Opt into per-monitor DPI awareness before QApplication is created."""
    try:
        fn = user32.SetProcessDpiAwarenessContext
        fn.argtypes = [ctypes.c_void_p]
        fn.restype = wintypes.BOOL
        if fn(ctypes.c_void_p(-4)):  # DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2
            return
    except Exception:
        pass
    try:
        shcore = ctypes.WinDLL("shcore")
        shcore.SetProcessDpiAwareness(2)
    except Exception:
        try:
            user32.SetProcessDPIAware()
        except Exception:
            pass


# ---------------------------------------------------------------------- monitors


def list_physical_monitors() -> list[PhysicalMonitor]:
    """Return physical monitor rectangles keyed by device name (e.g. \\\\.\\DISPLAY1)."""
    monitors: list[PhysicalMonitor] = []

    def _callback(hmon, _hdc, _rect, _lparam):
        info = _MONITORINFOEXW()
        info.cbSize = ctypes.sizeof(_MONITORINFOEXW)
        if user32.GetMonitorInfoW(hmon, ctypes.byref(info)):
            r = info.rcMonitor
            monitors.append(
                PhysicalMonitor(
                    name=str(info.szDevice),
                    left=int(r.left),
                    top=int(r.top),
                    width=int(r.right - r.left),
                    height=int(r.bottom - r.top),
                )
            )
        return True

    user32.EnumDisplayMonitors.argtypes = [
        wintypes.HDC,
        ctypes.c_void_p,
        _MONITORENUMPROC,
        wintypes.LPARAM,
    ]
    user32.EnumDisplayMonitors.restype = wintypes.BOOL
    user32.GetMonitorInfoW.argtypes = [wintypes.HANDLE, ctypes.c_void_p]
    user32.GetMonitorInfoW.restype = wintypes.BOOL
    callback = _MONITORENUMPROC(_callback)
    user32.EnumDisplayMonitors(None, None, callback, 0)
    return monitors


def logical_rect_to_region(
    screen_name: str,
    monitor: PhysicalMonitor,
    logical_rect: tuple[float, float, float, float],
    dpr: float,
    screen_logical_size: tuple[int, int],
) -> Region | None:
    """Map a screen-local logical rectangle (from Qt) to physical screen pixels."""
    lx, ly, lw, lh = logical_rect
    sw, sh = screen_logical_size
    x1 = max(0.0, min(float(sw), lx))
    y1 = max(0.0, min(float(sh), ly))
    x2 = max(0.0, min(float(sw), lx + lw))
    y2 = max(0.0, min(float(sh), ly + lh))
    if x2 - x1 < 1 or y2 - y1 < 1:
        return None
    dpr = dpr or 1.0
    left = monitor.left + int(x1 * dpr + 0.5)
    top = monitor.top + int(y1 * dpr + 0.5)
    right = monitor.left + int(x2 * dpr + 0.5)
    bottom = monitor.top + int(y2 * dpr + 0.5)
    # Never let rounding push the capture outside the physical monitor.
    left = max(monitor.left, min(left, monitor.left + monitor.width))
    top = max(monitor.top, min(top, monitor.top + monitor.height))
    right = max(left, min(right, monitor.left + monitor.width))
    bottom = max(top, min(bottom, monitor.top + monitor.height))
    if right - left < 2 or bottom - top < 2:
        return None
    return Region(left=left, top=top, width=right - left, height=bottom - top, screen=screen_name)


# ----------------------------------------------------------------------- hotkeys


def register_hotkey(hwnd: int, hotkey_id: int, vk: int) -> bool:
    user32.RegisterHotKey.argtypes = [wintypes.HWND, ctypes.c_int, wintypes.UINT, wintypes.UINT]
    user32.RegisterHotKey.restype = wintypes.BOOL
    return bool(user32.RegisterHotKey(wintypes.HWND(hwnd), hotkey_id, MOD_NOREPEAT, vk))


def unregister_hotkey(hwnd: int, hotkey_id: int) -> None:
    user32.UnregisterHotKey.argtypes = [wintypes.HWND, ctypes.c_int]
    user32.UnregisterHotKey.restype = wintypes.BOOL
    user32.UnregisterHotKey(wintypes.HWND(hwnd), hotkey_id)


def hotkey_id_from_message(event_type, message) -> int | None:
    """Extract the hotkey id from a Qt nativeEvent, or None for other messages."""
    if event_type not in (b"windows_generic_MSG", b"windows_dispatcher_MSG"):
        return None
    if message is None:
        return None
    try:
        msg = MSG.from_address(int(message))
    except Exception:
        return None
    if msg.message != WM_HOTKEY:
        return None
    return int(msg.wParam)


# ------------------------------------------------------------------------ focus


def get_foreground_window() -> int:
    user32.GetForegroundWindow.restype = wintypes.HWND
    hwnd = user32.GetForegroundWindow()
    return int(hwnd) if hwnd else 0


def get_window_pid(hwnd: int) -> int:
    if not hwnd:
        return 0
    pid = wintypes.DWORD(0)
    user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
    user32.GetWindowThreadProcessId.restype = wintypes.DWORD
    user32.GetWindowThreadProcessId(wintypes.HWND(hwnd), ctypes.byref(pid))
    return int(pid.value)


def is_own_window(hwnd: int, pid: int | None = None) -> bool:
    if not hwnd:
        return False
    return get_window_pid(hwnd) == (os.getpid() if pid is None else pid)


def is_window(hwnd: int) -> bool:
    if not hwnd:
        return False
    user32.IsWindow.argtypes = [wintypes.HWND]
    user32.IsWindow.restype = wintypes.BOOL
    return bool(user32.IsWindow(wintypes.HWND(hwnd)))


def get_window_title(hwnd: int) -> str:
    if not hwnd:
        return ""
    user32.GetWindowTextLengthW.argtypes = [wintypes.HWND]
    user32.GetWindowTextLengthW.restype = ctypes.c_int
    length = user32.GetWindowTextLengthW(wintypes.HWND(hwnd))
    if length <= 0:
        return ""
    buf = ctypes.create_unicode_buffer(length + 1)
    user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    user32.GetWindowTextW.restype = ctypes.c_int
    user32.GetWindowTextW(wintypes.HWND(hwnd), buf, length + 1)
    return buf.value


def focus_window(hwnd: int) -> bool:
    """Bring an existing top-level window to the foreground and verify it worked."""
    if not is_window(hwnd):
        return False
    if get_foreground_window() == hwnd:
        return True
    user32.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
    user32.ShowWindow.restype = wintypes.BOOL
    user32.SetForegroundWindow.argtypes = [wintypes.HWND]
    user32.SetForegroundWindow.restype = wintypes.BOOL
    user32.IsIconic.argtypes = [wintypes.HWND]
    user32.IsIconic.restype = wintypes.BOOL
    user32.keybd_event.argtypes = [wintypes.BYTE, wintypes.BYTE, wintypes.DWORD, ctypes.c_size_t]
    user32.keybd_event.restype = None

    if user32.IsIconic(wintypes.HWND(hwnd)):
        user32.ShowWindow(wintypes.HWND(hwnd), SW_RESTORE)
    else:
        user32.ShowWindow(wintypes.HWND(hwnd), SW_SHOW)
    user32.SetForegroundWindow(wintypes.HWND(hwnd))
    if get_foreground_window() == hwnd:
        return True
    # Windows can refuse foreground changes; a synthetic Alt tap unlocks it.
    user32.keybd_event(VK_MENU, 0, 0, 0)
    try:
        user32.SetForegroundWindow(wintypes.HWND(hwnd))
    finally:
        user32.keybd_event(VK_MENU, 0, KEYEVENTF_KEYUP, 0)
    return get_foreground_window() == hwnd


# -------------------------------------------------------------- input language


def get_window_thread_id(hwnd: int) -> int:
    if not hwnd:
        return 0
    user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
    user32.GetWindowThreadProcessId.restype = wintypes.DWORD
    return int(user32.GetWindowThreadProcessId(wintypes.HWND(hwnd), None))


def get_root_window(hwnd: int) -> int:
    if not hwnd:
        return 0
    user32.GetAncestor.argtypes = [wintypes.HWND, wintypes.UINT]
    user32.GetAncestor.restype = wintypes.HWND
    root = user32.GetAncestor(wintypes.HWND(hwnd), GA_ROOT)
    return int(root) if root else hwnd


def window_at_point(x: int, y: int) -> int:
    """Return the top-level window visible at a physical screen point."""
    user32.WindowFromPoint.argtypes = [wintypes.POINT]
    user32.WindowFromPoint.restype = wintypes.HWND
    hwnd = user32.WindowFromPoint(wintypes.POINT(int(x), int(y)))
    if not hwnd:
        return 0
    return get_root_window(int(hwnd))


def region_target_window(region: Region) -> int:
    """Top-level window under the centre of a selected region."""
    return window_at_point(region.left + region.width // 2, region.top + region.height // 2)


def get_thread_keyboard_layout(thread_id: int) -> int:
    if not thread_id:
        return 0
    user32.GetKeyboardLayout.argtypes = [wintypes.DWORD]
    user32.GetKeyboardLayout.restype = wintypes.HANDLE
    hkl = user32.GetKeyboardLayout(thread_id)
    return int(hkl) & 0xFFFFFFFF if hkl else 0


def is_english_layout(hkl: int) -> bool:
    """True for English keyboard layouts (primary language id 0x09)."""
    return bool(hkl) and ((int(hkl) & 0x3FF) == 0x09)


def _installed_keyboard_layouts() -> list[int]:
    user32.GetKeyboardLayoutList.argtypes = [ctypes.c_int, ctypes.POINTER(wintypes.HANDLE)]
    user32.GetKeyboardLayoutList.restype = ctypes.c_int
    count = int(user32.GetKeyboardLayoutList(0, None))
    if count <= 0:
        return []
    array = (wintypes.HANDLE * count)()
    got = int(user32.GetKeyboardLayoutList(count, array))
    return [int(h) & 0xFFFFFFFF for h in array[:got] if h]


def find_english_layout() -> int:
    layouts = _installed_keyboard_layouts()
    english = [h for h in layouts if is_english_layout(h)]
    if english:
        # Prefer en-US (0x0409), then any other English layout.
        for h in english:
            if (h & 0xFFFF) == 0x0409:
                return h
        return english[0]
    # Last resort: ask Windows to load the standard US layout.
    try:
        user32.LoadKeyboardLayoutW.argtypes = [wintypes.LPCWSTR, wintypes.UINT]
        user32.LoadKeyboardLayoutW.restype = wintypes.HANDLE
        hkl = user32.LoadKeyboardLayoutW("00000409", KLF_ACTIVATE)
        return int(hkl) & 0xFFFFFFFF if hkl else 0
    except Exception:
        return 0


def ensure_english_layout(hwnd: int, timeout_s: float = 0.30) -> bool:
    """Switch the window's thread to an English layout so an active IME does
    not swallow simulated keystrokes as pinyin composition.

    The change applies to the target window/thread only; it does not change
    the system-wide default input method.  Returns True when the target thread
    already uses (or successfully switched to) an English layout.
    """
    if not hwnd:
        return False
    root = get_root_window(hwnd)
    thread_id = get_window_thread_id(root)
    if not thread_id:
        return False
    if is_english_layout(get_thread_keyboard_layout(thread_id)):
        return True
    target_hkl = find_english_layout()
    if not target_hkl:
        return False
    user32.PostMessageW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
    user32.PostMessageW.restype = wintypes.BOOL
    try:
        user32.PostMessageW(
            wintypes.HWND(root), WM_INPUTLANGCHANGEREQUEST, 0, wintypes.LPARAM(target_hkl)
        )
    except Exception:
        return False
    deadline = time.perf_counter() + timeout_s
    while time.perf_counter() < deadline:
        if is_english_layout(get_thread_keyboard_layout(thread_id)):
            return True
        time.sleep(0.004)
    return is_english_layout(get_thread_keyboard_layout(thread_id))

