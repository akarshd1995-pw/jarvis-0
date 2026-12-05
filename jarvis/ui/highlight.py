"""Phase 13: a brief outline around the thing Jarvis is about to click, so you can see what it picked.

Click-through (the click lands on the app, not on the outline) and created per-monitor DPI aware, so the outline
uses the same real pixels as the screenshot at 125% / 150% scaling.
"""
from __future__ import annotations

import sys
import tkinter as tk

from . import theme as T

KEY = "#ff00fe"                      # drawn as see-through


def show(root: tk.Misc, box: tuple, ms: int = 650, color: str | None = None) -> None:
    x0, y0, x1, y1 = (int(v) for v in box)
    pad = 4
    u = old = None
    if sys.platform == "win32":
        try:
            import ctypes
            u = ctypes.windll.user32
            u.SetThreadDpiAwarenessContext.restype = ctypes.c_void_p
            u.SetThreadDpiAwarenessContext.argtypes = [ctypes.c_void_p]
            old = u.SetThreadDpiAwarenessContext(ctypes.c_void_p(-4))
        except (AttributeError, OSError):
            u = None
    try:
        w = tk.Toplevel(root)
        w.overrideredirect(True)
        w.attributes("-topmost", True)
        w.configure(bg=KEY)
        try:
            w.attributes("-transparentcolor", KEY)
        except tk.TclError:
            pass
        W, H = x1 - x0 + 2 * pad, y1 - y0 + 2 * pad
        w.geometry(f"{W}x{H}+{x0 - pad}+{y0 - pad}")
        c = tk.Canvas(w, width=W, height=H, bg=KEY, highlightthickness=0)
        c.pack()
        c.create_rectangle(2, 2, W - 2, H - 2, outline=color or T.ACCENT, width=3)
        w.update_idletasks()
        if u is not None:
            try:
                hwnd = u.GetParent(w.winfo_id()) or w.winfo_id()
                style = u.GetWindowLongW(hwnd, -20)
                u.SetWindowLongW(hwnd, -20, style | 0x80000 | 0x20 | 0x80)   # layered, click-through, no taskbar
            except Exception:
                pass
        w.after(ms, w.destroy)
    finally:
        if u is not None and old:
            import ctypes
            u.SetThreadDpiAwarenessContext(ctypes.c_void_p(old))
