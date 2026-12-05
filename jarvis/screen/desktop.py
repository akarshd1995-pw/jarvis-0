"""The hands: the window you were in, its picture, the mouse, the keyboard and the clipboard (Windows, ctypes only).

Everything runs per-monitor DPI aware on its thread, so window positions, the screenshot and the mouse all use the
same real pixels at 125% / 150% scaling. FakeDesktop stands in for tests and the self-test.
"""
from __future__ import annotations

import logging
import sys
import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

log = logging.getLogger(__name__)
IS_WINDOWS = sys.platform == "win32"
HOOKS: dict[str, Callable] = {}          # set by the daemon: "aside"(bool) hides the command bar, "highlight"(box)
KEYS = {"enter": 0x0D, "tab": 0x09, "escape": 0x1B, "space": 0x20, "backspace": 0x08, "up": 0x26, "down": 0x28,
        "left": 0x25, "right": 0x27, "home": 0x24, "end": 0x23, "page_down": 0x22, "page_up": 0x21}


@dataclass
class Window:
    hwnd: int
    title: str
    app: str
    rect: tuple                          # (x0, y0, x1, y1) screen pixels


class NoWindow(LookupError):
    pass


class Desktop:
    """The real thing (Windows)."""

    def __init__(self):
        if not IS_WINDOWS:
            raise NoWindow("I can only see and click on Windows")
        import ctypes
        from ctypes import wintypes
        self.ct, self.wt = ctypes, wintypes
        self.u, self.k = ctypes.windll.user32, ctypes.windll.kernel32
        u = self.u
        u.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
        u.IsWindow.argtypes = [wintypes.HWND]
        u.IsWindowVisible.argtypes = [wintypes.HWND]
        u.IsIconic.argtypes = [wintypes.HWND]
        u.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
        u.SetForegroundWindow.argtypes = [wintypes.HWND]
        u.GetForegroundWindow.restype = wintypes.HWND
        u.GetWindowTextLengthW.argtypes = [wintypes.HWND]
        u.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
        try:                                                     # real pixels on this thread
            u.SetThreadDpiAwarenessContext.restype = ctypes.c_void_p
            u.SetThreadDpiAwarenessContext.argtypes = [ctypes.c_void_p]
            u.SetThreadDpiAwarenessContext(ctypes.c_void_p(-4))  # PER_MONITOR_AWARE_V2
        except (AttributeError, OSError):
            pass

    # ---------------------------------------------------------- the window
    def window(self) -> Window:
        from ..collectors.focus import LAST_EXTERNAL
        from ..winlayout import _exe_of
        hwnd = LAST_EXTERNAL.get("hwnd")
        if not hwnd or not self.u.IsWindow(hwnd) or not self.u.IsWindowVisible(hwnd):
            from ..winlayout import windows                       # else the app window nearest the top
            top = [w for w in windows() if w.state != "min"]
            if not top:
                raise NoWindow("I don't know which window you mean; click on it, then ask me again")
            hwnd = top[0].hwnd
        n = self.u.GetWindowTextLengthW(hwnd)
        buf = self.ct.create_unicode_buffer(n + 1)
        self.u.GetWindowTextW(hwnd, buf, n + 1)
        import os
        return Window(int(hwnd), buf.value, os.path.basename(_exe_of(hwnd)).lower(), self._rect(hwnd))

    def _rect(self, hwnd: int) -> tuple:
        r = self.wt.RECT()
        try:                                                     # without the invisible resize border
            ok = self.ct.windll.dwmapi.DwmGetWindowAttribute(self.wt.HWND(hwnd), 9, self.ct.byref(r), self.ct.sizeof(r))
            if ok != 0:
                raise OSError
        except (OSError, AttributeError):
            self.u.GetWindowRect(hwnd, self.ct.byref(r))
        return (r.left, r.top, r.right, r.bottom)

    def focus(self, w: Window) -> Window:
        if self.u.IsIconic(w.hwnd):
            self.u.ShowWindow(w.hwnd, 9)                          # SW_RESTORE
            time.sleep(0.25)
        self.u.keybd_event(0x12, 0, 0, 0)                         # a tap of Alt lets us bring it to the front
        self.u.keybd_event(0x12, 0, 2, 0)
        self.u.SetForegroundWindow(w.hwnd)
        time.sleep(0.15)
        w.rect = self._rect(w.hwnd)
        return w

    # ---------------------------------------------------------- seeing
    def capture(self, rect: tuple) -> np.ndarray:
        from PIL import ImageGrab
        img = ImageGrab.grab(bbox=tuple(int(v) for v in rect), all_screens=True)
        return np.asarray(img.convert("RGB"), dtype=np.uint8)

    def settle(self, rect: tuple, timeout: float = 2.5) -> None:
        """Wait until the window stops changing (a menu opened, a page loaded), at most timeout seconds."""
        prev, t0 = None, time.time()
        time.sleep(0.12)
        while time.time() - t0 < timeout:
            small = self.capture(rect)[::8, ::8].astype(np.int16)
            if prev is not None and prev.shape == small.shape and np.abs(small - prev).mean() < 0.6:
                return
            prev = small
            time.sleep(0.15)

    # ---------------------------------------------------------- hands
    def click(self, x: int, y: int, button: str = "left", double: bool = False) -> None:
        self.u.SetCursorPos(int(x), int(y))
        time.sleep(0.04)
        down, up = {"left": (0x2, 0x4), "right": (0x8, 0x10)}[button]
        for _ in range(2 if double else 1):
            self.u.mouse_event(down, 0, 0, 0, 0)
            time.sleep(0.02)
            self.u.mouse_event(up, 0, 0, 0, 0)
            time.sleep(0.06)

    def type(self, text: str) -> None:
        ct, wt = self.ct, self.wt

        class KEYBDINPUT(ct.Structure):
            _fields_ = [("wVk", wt.WORD), ("wScan", wt.WORD), ("dwFlags", wt.DWORD), ("time", wt.DWORD),
                        ("dwExtraInfo", ct.c_void_p)]

        class INPUT(ct.Structure):
            class _U(ct.Union):
                _fields_ = [("ki", KEYBDINPUT), ("pad", ct.c_byte * 32)]
            _anonymous_ = ("u",)
            _fields_ = [("type", wt.DWORD), ("u", _U)]

        self.u.SendInput.argtypes = [wt.UINT, ct.POINTER(INPUT), ct.c_int]
        for ch in text:
            if ch == "\n":
                self.press("enter")
                continue
            units = ch.encode("utf-16-le")
            for i in range(0, len(units), 2):
                code = int.from_bytes(units[i:i + 2], "little")
                arr = (INPUT * 2)()
                for j, flags in enumerate((0x4, 0x4 | 0x2)):           # KEYEVENTF_UNICODE, then key up
                    arr[j].type = 1
                    arr[j].ki = KEYBDINPUT(0, code, flags, 0, None)
                self.u.SendInput(2, arr, ct.sizeof(INPUT))
            time.sleep(0.008)

    def press(self, key: str) -> None:
        vk = KEYS[key]
        ext = 0x1 if vk in (0x25, 0x26, 0x27, 0x28, 0x24, 0x23, 0x21, 0x22) else 0
        self.u.keybd_event(vk, 0, ext, 0)
        time.sleep(0.02)
        self.u.keybd_event(vk, 0, ext | 0x2, 0)
        time.sleep(0.05)

    def copy(self, text: str) -> None:
        ct, wt, u, k = self.ct, self.wt, self.u, self.k
        u.OpenClipboard.argtypes = [wt.HWND]
        u.SetClipboardData.argtypes = [wt.UINT, wt.HANDLE]
        u.SetClipboardData.restype = wt.HANDLE
        k.GlobalAlloc.argtypes = [wt.UINT, ct.c_size_t]
        k.GlobalAlloc.restype = wt.HGLOBAL
        k.GlobalLock.argtypes = [wt.HGLOBAL]
        k.GlobalLock.restype = ct.c_void_p
        k.GlobalUnlock.argtypes = [wt.HGLOBAL]
        data = text.encode("utf-16-le") + b"\0\0"
        for _ in range(10):
            if u.OpenClipboard(None):
                break
            time.sleep(0.05)
        else:
            raise OSError("the clipboard is busy")
        try:
            u.EmptyClipboard()
            h = k.GlobalAlloc(0x0002, len(data))                       # GMEM_MOVEABLE
            p = k.GlobalLock(h)
            ct.memmove(p, data, len(data))
            k.GlobalUnlock(h)
            u.SetClipboardData(13, h)                                  # CF_UNICODETEXT
        finally:
            u.CloseClipboard()

    # ---------------------------------------------------------- staying out of the way
    def aside(self, away: bool) -> None:
        """Hide the command bar while looking and clicking (it would be in the picture and in the way)."""
        f = HOOKS.get("aside")
        if f:
            f(away)

    def highlight(self, box: tuple) -> None:
        f = HOOKS.get("highlight")
        if f:
            f(box)


@dataclass
class FakeDesktop:
    """A pretend window for tests: a picture, what the OCR reads in it, and a record of what was done."""
    image: np.ndarray
    lines: list = field(default_factory=list)            # [(box, text)] in window pixels
    detections: list | None = None
    title: str = "Test window"
    app: str = "test.exe"
    origin: tuple = (100, 50)
    clicks: list = field(default_factory=list)
    typed: list = field(default_factory=list)
    pressed: list = field(default_factory=list)
    clipboard: str = ""
    after_click: Callable | None = None                   # change the screen after a click (menus opening)

    def window(self) -> Window:
        h, w = self.image.shape[:2]
        x, y = self.origin
        return Window(1, self.title, self.app, (x, y, x + w, y + h))

    def focus(self, w: Window) -> Window:
        return w

    def capture(self, rect) -> np.ndarray:
        return self.image

    def settle(self, rect, timeout: float = 0) -> None:
        pass

    def click(self, x, y, button="left", double=False) -> None:
        self.clicks.append((int(x), int(y), button, double))
        if self.after_click:
            self.after_click(self, x, y)

    def type(self, text) -> None:
        self.typed.append(text)

    def press(self, key) -> None:
        self.pressed.append(key)

    def copy(self, text) -> None:
        self.clipboard = text

    def aside(self, away) -> None:
        pass

    def highlight(self, box) -> None:
        pass
