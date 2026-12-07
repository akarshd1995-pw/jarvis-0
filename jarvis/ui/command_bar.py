"""Spotlight-style command bar (tkinter, ships with Python on Windows).

Ctrl+Alt+J (configurable) toggles it. Type, press Enter. Esc hides it. Up/Down walk through history.

  ┌──────────────────────────────────────────────────────────────┐
  │ (orb) JARVIS                                   New chat   —  │  drag the header to move it
  │       Ready                                                  │
  │                                    ╭──────────────────────╮  │
  │                                    │ move pdfs to archive │  │  you
  │ ● JARVIS · 10:42                   ╰──────────────────────╯  │
  │ ╭────────────────────────────────────────────╮               │
  │ │ Right away, sir. Moved 12 PDFs to Archive. │               │  Jarvis (types itself out)
  │ ╰────────────────────────────────────────────╯               │
  │ ╭────────────────────────────────────────────────────── (↑)╮ │
  │ │ Message Jarvis…                                          │ │
  │ ╰──────────────────────────────────────────────────────────╯ │
  └──────────────────────────────────────────────────────────────┘
Empty, it greets you by the time of day and offers suggestions. Text size: Settings -> General.

Commands run on a worker thread, so the orb keeps animating and the bar never freezes. Confirmations
appear inside the bar (Enter = yes, Esc = no) instead of a grey Windows dialog; reminders arrive as toasts.
"""
from __future__ import annotations

import datetime as dt
import math
import queue
import random
import re
import threading
import time
import tkinter as tk
import tkinter.font  # noqa: F401  (tk.font)
from tkinter import messagebox
from typing import Callable

from ..safety import Tier
from . import theme as T

W = 760
MAX_H = 640
SUGGESTIONS = [
    "good morning", "brief me", "play lofi girl live", "i'm feeling low", "show pdfs in downloads",
    "play 301 diaries latest video", "take a screenshot", "remind me in 20 mins to stretch", "how was my day",
    "volume 40", "snap this to the left", "is training done?", "search react hooks on stackoverflow",
    "yes theory ki latest video chalao", "open my downloads folder", "tell me a joke",
]


class Orb:
    """Small animated status orb (our own design): breathing core inside two counter-rotating arcs."""

    def __init__(self, parent: tk.Misc, size: int = 40, bg: str = T.SURFACE):
        self.c = tk.Canvas(parent, width=size, height=size, bg=bg, highlightthickness=0, bd=0)
        self.size, self.bg, self.state, self.angle = size, bg, "idle", 0.0
        self.halo = self.c.create_oval(0, 0, 1, 1, outline="", fill=bg)
        self.ring1 = self.c.create_arc(0, 0, 1, 1, style="arc", width=2, extent=120)
        self.ring2 = self.c.create_arc(0, 0, 1, 1, style="arc", width=2, extent=70)
        self.core = self.c.create_oval(0, 0, 1, 1, outline="")
        self._tick()

    def set(self, state: str):
        self.state = state if state in T.STATE else "idle"

    def _tick(self):
        s, col = self.size, T.STATE[self.state]
        fast = self.state == "thinking"
        self.angle = (self.angle + (9 if fast else 2.2)) % 360
        b = (math.sin(time.time() * (5 if fast else 1.7)) + 1) / 2
        m = s / 2
        self.c.coords(self.halo, 2, 2, s - 2, s - 2)
        self.c.itemconfigure(self.halo, fill=T.blend(self.bg, col, 0.06 + 0.06 * b))
        r1, r2 = m - 4, m - 9
        self.c.coords(self.ring1, m - r1, m - r1, m + r1, m + r1)
        self.c.coords(self.ring2, m - r2, m - r2, m + r2, m + r2)
        self.c.itemconfigure(self.ring1, start=self.angle, outline=T.blend(self.bg, col, 0.95))
        self.c.itemconfigure(self.ring2, start=-self.angle * 1.4, outline=T.blend(self.bg, col, 0.55))
        cr = 3.5 + 2 * b
        self.c.coords(self.core, m - cr, m - cr, m + cr, m + cr)
        self.c.itemconfigure(self.core, fill=T.blend(self.bg, col, 0.75 + 0.25 * b))
        self.c.after(33, self._tick)


class Chip:
    """A rounded suggestion pill. Click runs it."""

    def __init__(self, parent, text: str, command: Callable[[str], None]):
        f = T.F(T.S(10.5))
        try:                                     # measured in this window's own Tk (never a closed one)
            w = tk.font.Font(root=parent, font=f).measure(text)
        except Exception:
            w = 7 * len(text)
        self.w, self.h = int(w) + 2 * T.S(13), T.S(30)
        self.c = c = tk.Canvas(parent, width=self.w, height=self.h, bg=T.SURFACE, highlightthickness=0, bd=0,
                               cursor="hand2")
        self.pill = T.round_rect(c, 1, 1, self.w - 1, self.h - 1, self.h // 2, fill=T.RAISED, outline=T.BORDER)
        self.label = c.create_text(self.w // 2, self.h // 2, text=text, font=f, fill=T.MUTED)
        c.bind("<Enter>", lambda e: self._hover(True))
        c.bind("<Leave>", lambda e: self._hover(False))
        c.bind("<Button-1>", lambda e: command(text))

    def _hover(self, on: bool):
        self.c.itemconfigure(self.pill, fill=T.blend(T.RAISED, T.ACCENT, 0.16) if on else T.RAISED,
                             outline=T.ACCENT_DIM if on else T.BORDER)
        self.c.itemconfigure(self.label, fill=T.TEXT if on else T.MUTED)

    def pack(self, **kw):
        self.c.pack(**kw)
        return self


class Toast:
    """Card that slides in at the bottom-right (reminders), fades away on its own or on click."""
    _stack: list["Toast"] = []

    def __init__(self, root: tk.Misc, title: str, body: str, color: str = T.ACCENT, seconds: float = 20):
        self.win = w = tk.Toplevel(root)
        w.overrideredirect(True)
        w.attributes("-topmost", True)
        try:
            w.attributes("-alpha", 0.0)
        except tk.TclError:
            pass
        outer = tk.Frame(w, bg=T.BORDER_HI)
        outer.pack(fill="both", expand=True)
        card = tk.Frame(outer, bg=T.SURFACE)
        card.pack(fill="both", expand=True, padx=1, pady=1)
        tk.Frame(card, bg=color, width=4).pack(side="left", fill="y")
        inner = tk.Frame(card, bg=T.SURFACE, padx=14, pady=12)
        inner.pack(side="left", fill="both", expand=True)
        head = tk.Frame(inner, bg=T.SURFACE)
        head.pack(fill="x")
        tk.Label(head, text=title.upper(), bg=T.SURFACE, fg=color, font=T.F(T.S(9), "bold")).pack(side="left")
        tk.Label(head, text=dt.datetime.now().strftime("%H:%M"), bg=T.SURFACE, fg=T.FAINT,
                 font=T.F(T.S(9))).pack(side="right")
        tk.Label(inner, text=body, bg=T.SURFACE, fg=T.TEXT, font=T.F(T.S(11)), wraplength=330, justify="left",
                 anchor="w").pack(fill="x", pady=(6, 8))
        tk.Label(inner, text="Dismiss", bg=T.SURFACE, fg=T.MUTED, font=T.F(9, "underline"),
                 cursor="hand2").pack(anchor="e")
        for wid in (w, outer, card, inner, head) + tuple(inner.winfo_children()):
            wid.bind("<Button-1>", lambda e: self.close())
        w.update_idletasks()
        self.h = w.winfo_reqheight()
        Toast._stack.append(self)
        self._place()
        T.win11_style(w)
        T.fade(w, 0.97)
        w.after(int(seconds * 1000), self.close)

    def _place(self):
        from .. import machine                        # bottom-right of the monitor you're on, above the taskbar
        x, bottom = machine.place(380, 0, "toast", fallback=(self.win.winfo_screenwidth(),
                                                             self.win.winfo_screenheight() - 44))
        y = bottom
        for t in Toast._stack:
            y -= t.h + 10
            if t is self:
                break
        self.win.geometry(f"380x{self.h}+{x}+{y}")

    def close(self):
        if self not in Toast._stack:
            return
        Toast._stack.remove(self)

        def gone():
            try:
                self.win.destroy()
            except tk.TclError:
                pass
            for t in Toast._stack:
                t._place()
        T.fade(self.win, 0.0, done=gone)


class MiniOrb:
    """The minimized command bar: a small floating orb. Click it to bring the bar back; drag it anywhere."""

    SIZE = 52
    KEY = "#010203"                                   # see-through colour (Windows), so the orb looks round

    def __init__(self, parent: tk.Misc, on_open: Callable[[], None], on_moved: Callable[[int, int], None]):
        self.on_open, self.on_moved = on_open, on_moved
        self.win = w = tk.Toplevel(parent)
        w.overrideredirect(True)
        w.attributes("-topmost", True)
        bg = T.SURFACE
        try:
            w.configure(bg=self.KEY)
            w.attributes("-transparentcolor", self.KEY)
            bg = self.KEY
        except tk.TclError:
            w.configure(bg=T.SURFACE)
        self.orb = Orb(w, self.SIZE, bg=bg)
        self.orb.c.pack()
        self.orb.c.configure(cursor="hand2")
        self._drag = None
        self.orb.c.bind("<ButtonPress-1>", self._press)
        self.orb.c.bind("<B1-Motion>", self._move)
        self.orb.c.bind("<ButtonRelease-1>", self._release)
        w.withdraw()

    def show_at(self, x: int, y: int):
        self.win.geometry(f"{self.SIZE}x{self.SIZE}+{x}+{y}")
        self.win.deiconify()
        self.win.lift()

    def hide(self):
        self.win.withdraw()

    @property
    def visible(self) -> bool:
        return self.win.state() == "normal"

    def _press(self, e):
        self._drag = (e.x_root, e.y_root, self.win.winfo_x(), self.win.winfo_y(), False)

    def _move(self, e):
        if not self._drag:
            return
        sx, sy, wx, wy, moved = self._drag
        dx, dy = e.x_root - sx, e.y_root - sy
        if moved or abs(dx) + abs(dy) > 4:
            self._drag = (sx, sy, wx, wy, True)
            self.win.geometry(f"+{wx + dx}+{wy + dy}")

    def _release(self, e):
        d, self._drag = self._drag, None
        if d and d[4]:
            self.on_moved(self.win.winfo_x(), self.win.winfo_y())
        else:
            self.on_open()                            # a click, not a drag


class CommandBar:
    """The chat bar: a header (orb, name, status), the conversation as bubbles, and a rounded input pill."""

    KEEP = 12                    # messages remembered in the bar
    FRESH_AFTER = 15 * 60        # a new conversation if the bar sat unused this long

    def __init__(self, on_submit: Callable[[str], str]):
        self.on_submit = on_submit
        self.events: "queue.Queue[tuple[str, object]]" = queue.Queue()  # thread-safe inbox
        self.history: list[str] = []
        self.hist_i = 0
        self.busy = False
        self.results_provider: Callable[[], list[dict]] | None = None   # memory search rows (phase 7)
        self._rows: list[dict] = []
        self._pending_confirm = None
        self._ui_thread = threading.current_thread()
        self.saved_pos: tuple[int, int] | None = None        # where you dragged it (Settings keeps it)
        self.mini_pos: tuple[int, int] | None = None         # where the minimized orb sits
        self.on_position: Callable[[str, tuple[int, int] | None], None] = lambda which, pos: None
        self._drag = None
        self.name, self.address = "Jarvis", "sir"            # set from your persona by the daemon
        self.msgs: list[dict] = []                           # {"who": you|jarvis, "text", "at", ...}
        self._typing = 0                                     # bumps to cancel a reply still typing out
        self._phase = 0.0
        self.W = int(W * (1 + (T.SCALE - 1) * 0.6))          # a little wider when the text is bigger

        self.root = r = tk.Tk()
        r.title("Jarvis-0")
        r.overrideredirect(True)
        r.attributes("-topmost", True)
        r.configure(bg=T.BORDER_HI)
        try:
            r.attributes("-alpha", 0.0)
        except tk.TclError:
            pass
        self.x = (r.winfo_screenwidth() - self.W) // 2
        self.y = int(r.winfo_screenheight() * 0.18)

        self.frame = tk.Frame(r, bg=T.SURFACE)
        self.frame.pack(fill="both", expand=True, padx=1, pady=1)
        self.glow = tk.Canvas(self.frame, height=3, bg=T.SURFACE, highlightthickness=0, bd=0)
        self.glow.pack(fill="x")
        self._glow_bars = [self.glow.create_rectangle(0, 0, 1, 3, outline="", fill=T.SURFACE) for _ in range(48)]

        # header: orb, name, status, clear, minimize (drag it to move the bar)
        head = tk.Frame(self.frame, bg=T.SURFACE)
        head.pack(fill="x", padx=16, pady=(10, 6))
        self.orb = Orb(head, T.S(34))
        self.orb.c.pack(side="left")
        names = tk.Frame(head, bg=T.SURFACE)
        names.pack(side="left", padx=(10, 0))
        self.title = tk.Label(names, text=self.name.upper(), bg=T.SURFACE, fg=T.TEXT,
                              font=T.F(T.S(12), "bold", "display"))
        self.title.pack(anchor="w")
        self.status = tk.Label(names, text="Ready", bg=T.SURFACE, fg=T.ACCENT, font=T.F(T.S(9)))
        self.status.pack(anchor="w")
        self.min_btn = tk.Label(head, text="—", bg=T.SURFACE, fg=T.MUTED, font=T.F(T.S(12), "bold"), padx=6,
                                cursor="hand2")
        self.min_btn.pack(side="right")
        self.min_btn.bind("<Button-1>", lambda e: self.minimize())
        self.clear_btn = tk.Label(head, text="New chat", bg=T.SURFACE, fg=T.FAINT, font=T.F(T.S(9)), padx=8,
                                  cursor="hand2")
        self.clear_btn.pack(side="right")
        self.clear_btn.bind("<Button-1>", lambda e: self.new_chat())
        for b in (self.min_btn, self.clear_btn):
            b.bind("<Enter>", lambda e, b=b: b.configure(fg=T.TEXT))
            b.bind("<Leave>", lambda e, b=b, c=(T.MUTED if b is self.min_btn else T.FAINT): b.configure(fg=c))

        # conversation
        self.body = tk.Frame(self.frame, bg=T.SURFACE)
        self.body.pack(fill="both", expand=True, padx=18, pady=(4, 8))

        # input pill with a send button
        self.pill_h = T.S(50)
        pw = self.W - 32
        self.pill = tk.Canvas(self.frame, width=pw, height=self.pill_h + 2, bg=T.SURFACE, highlightthickness=0, bd=0)
        self.pill.pack(padx=16, pady=(4, 14))
        self.pill_bg = T.round_rect(self.pill, 1, 1, pw - 1, self.pill_h, self.pill_h // 2, fill=T.RAISED,
                                    outline=T.BORDER, width=1)
        d = self.pill_h - 14
        sx = pw - d - 8
        self.send_bg = self.pill.create_oval(sx, 7, sx + d, 7 + d, fill=T.ACCENT_DIM, outline="")
        self.send_ic = self.pill.create_text(sx + d / 2, 7 + d / 2, text="↑", fill=T.TEXT,
                                             font=T.F(T.S(14), "bold"))
        for item in (self.send_bg, self.send_ic):
            self.pill.tag_bind(item, "<Button-1>", lambda e: self._submit())
            self.pill.tag_bind(item, "<Enter>", lambda e: self.pill.itemconfigure(self.send_bg, fill=T.ACCENT))
            self.pill.tag_bind(item, "<Leave>", lambda e: self._send_idle())
        self.entry = tk.Entry(self.pill, font=T.F(T.S(15)), bg=T.RAISED, fg=T.TEXT, insertbackground=T.ACCENT,
                              relief="flat", bd=0, highlightthickness=0, disabledbackground=T.RAISED,
                              disabledforeground=T.MUTED, selectbackground=T.ACCENT_DIM, selectforeground=T.TEXT)
        self.pill.create_window(22, self.pill_h // 2 + 1, window=self.entry, anchor="w", width=sx - 34)
        self.placeholder = tk.Label(self.pill, text=f"Message {self.name}…", bg=T.RAISED, fg=T.FAINT,
                                    font=T.F(T.S(15)))
        self.placeholder_item = self.pill.create_window(23, self.pill_h // 2 + 1, window=self.placeholder, anchor="w")
        self.placeholder.bind("<Button-1>", lambda e: self.entry.focus_set())
        self.entry.bind("<FocusIn>", lambda e: self.pill.itemconfigure(self.pill_bg, outline=T.ACCENT_DIM))
        self.entry.bind("<FocusOut>", lambda e: self.pill.itemconfigure(self.pill_bg, outline=T.BORDER))

        self.entry.bind("<Return>", self._submit)
        self.entry.bind("<Escape>", lambda e: self.hide())
        self.entry.bind("<Up>", lambda e: self._history(-1))
        self.entry.bind("<Down>", lambda e: self._history(1))
        self.entry.bind("<KeyRelease>", lambda e: self._sync_placeholder())
        self.entry.bind("<Control-l>", lambda e: self.new_chat())
        for n in range(1, 10):
            r.bind(f"<Control-Key-{n}>", lambda e, i=n - 1: self._open_row(i))
        r.bind("<Return>", self._key_yes, add="+")
        r.bind("<Escape>", self._key_no, add="+")

        # drag to move: the header (not the text box)
        for wdg in (self.orb.c, self.glow, head, names, self.title, self.status):
            wdg.bind("<ButtonPress-1>", self._drag_start, add="+")
            wdg.bind("<B1-Motion>", self._drag_move, add="+")
            wdg.bind("<ButtonRelease-1>", self._drag_end, add="+")
            wdg.configure(cursor="fleur")
        self.orb.c.bind("<Double-Button-1>", lambda e: self.reset_position())     # back to the default spot
        self.mini = MiniOrb(r, self.restore, lambda x, y: self._moved("mini", (x, y)))

        self._render()
        r.after(100, self._pump)
        r.after(60, self._animate_glow)
        r.withdraw()
        r.after(50, lambda: T.win11_style(r))

    def set_persona(self, name: str, address: str) -> None:
        self.name, self.address = (name or "Jarvis"), (address or "")
        self.title.configure(text=self.name.upper())
        self.placeholder.configure(text=f"Message {self.name}…")
        if not self.msgs:
            self._render()

    # ---------------------------------------------------------- thread-safe API
    def post(self, kind: str, payload: object = "") -> None:
        """Called from any thread: toggle | open | reminder | message | call | quit."""
        self.events.put((kind, payload))

    def _pump(self):
        try:
            while True:
                kind, payload = self.events.get_nowait()
                if kind == "toggle":
                    self.hide() if self.root.state() == "normal" else self.show()
                elif kind == "open":
                    self.show()
                elif kind == "reminder":
                    Toast(self.root, "Reminder", str(payload), T.ACCENT, seconds=30)
                elif kind == "message":
                    self.show()
                    self._show_reply(str(payload))
                elif kind == "result":
                    self._finish(str(payload))
                elif kind == "confirm_ui":
                    self._show_confirm(*payload)
                elif kind == "call":           # run a function on the UI thread (payload = callable)
                    payload()
                elif kind == "quit":
                    self.root.destroy()
                    return
        except queue.Empty:
            pass
        self.root.after(60, self._pump)

    # ---------------------------------------------------------- window
    def show(self):
        r = self.root
        visible = r.state() == "normal"
        if self.mini.visible:
            self.mini.hide()
        if not visible:
            if self.msgs and time.time() - self.msgs[-1]["at"] > self.FRESH_AFTER and not self.busy:
                self.msgs = []                            # it's been a while: start a fresh conversation
                self._render()
            if self.saved_pos and self._on_screen(*self.saved_pos):
                self.x, self.y = self.saved_pos           # where you put it last
            else:                                         # phase 44: on the monitor your mouse is on
                from .. import machine
                pos = machine.place(self.W, 0, "center", fallback=(r.winfo_screenwidth(), r.winfo_screenheight()))
                self.x, self.y = pos
        r.deiconify()
        self._resize()
        r.lift()
        r.focus_force()
        self.entry.focus_set()
        self.entry.select_range(0, "end")
        if not visible:
            T.fade(r, 0.97)

    def step_aside(self, away: bool) -> None:
        """Phase 13: out of the way while Jarvis looks at and clicks in your window; back for a question."""
        if away:
            self.away = True
            self.root.withdraw()
        else:
            self.away = False
            self.show()

    def hide(self):
        if self._pending_confirm is not None:
            self._answer(False)
            return
        T.fade(self.root, 0.0, step=0.2, done=self.root.withdraw)

    # ---------------------------------------------------------- moving and minimizing
    def _on_screen(self, x: int, y: int) -> bool:
        """Is that spot still on a monitor (one may have been unplugged since)?"""
        from .. import machine
        area = machine.work_area(x + 40, y + 20)
        if area is None:
            sw, sh = self.root.winfo_screenwidth(), self.root.winfo_screenheight()
            return -self.W + 80 <= x <= sw - 80 and 0 <= y <= sh - 60
        l, t, r_, b = area
        return l - self.W + 80 <= x <= r_ - 80 and t <= y <= b - 60

    def _drag_start(self, e):
        self._drag = (e.x_root, e.y_root, self.x, self.y)

    def _drag_move(self, e):
        if not self._drag:
            return
        sx, sy, wx, wy = self._drag
        self.x, self.y = wx + e.x_root - sx, wy + e.y_root - sy
        self.root.geometry(f"+{self.x}+{self.y}")

    def _drag_end(self, e):
        if self._drag and (self.x, self.y) != self._drag[2:]:
            self._moved("bar", (self.x, self.y))
        self._drag = None

    def _moved(self, which: str, pos: tuple[int, int] | None):
        if which == "bar":
            self.saved_pos = pos
        else:
            self.mini_pos = pos
        try:
            self.on_position(which, pos)
        except Exception:
            pass

    def reset_position(self):
        """Double-click the orb: back to the default place (centre of the monitor you're on)."""
        self._moved("bar", None)
        from .. import machine
        self.x, self.y = machine.place(self.W, 0, "center", fallback=(self.root.winfo_screenwidth(),
                                                                      self.root.winfo_screenheight()))
        self._resize()

    def minimize(self):
        """Shrink to a small floating orb: click it to bring the bar back."""
        if self._pending_confirm is not None:
            return                                    # answer the question first
        x, y = self.mini_pos if self.mini_pos and self._on_screen(*self.mini_pos) else \
            (self.x + self.W - MiniOrb.SIZE - 8, self.y)
        T.fade(self.root, 0.0, step=0.25, done=lambda: (self.root.withdraw(), self.mini.show_at(x, y)))

    def restore(self):
        self.mini.hide()
        self.show()

    @property
    def minimized(self) -> bool:
        return self.mini.visible

    def _resize(self):
        self.root.update_idletasks()
        h = min(MAX_H, self.frame.winfo_reqheight() + 2)
        self.root.geometry(f"{self.W}x{h}+{self.x}+{self.y}")

    # ---------------------------------------------------------- live touches
    def _animate_glow(self):
        """The strip along the top drifts between cyan and violet; faster while thinking."""
        try:
            visible = self.root.state() == "normal"
        except tk.TclError:
            return
        if visible:
            self._phase = (self._phase + (0.035 if self.busy else 0.008)) % 1.0
            n = len(self._glow_bars)
            for i, item in enumerate(self._glow_bars):
                t = i / (n - 1)
                hue = (math.sin(2 * math.pi * (t + self._phase)) + 1) / 2
                col = T.blend(T.ACCENT, T.VIOLET, hue)
                a = 0.35 + 0.65 * math.sin(math.pi * t)          # brightest in the middle
                self.glow.coords(item, self.W * i / n, 0, self.W * (i + 1) / n + 1, 3)
                self.glow.itemconfigure(item, fill=T.blend(T.SURFACE, col, a))
        self.root.after(50 if visible else 400, self._animate_glow)

    def _set_status(self, text: str, color: str = T.ACCENT):
        self.status.configure(text=text, fg=color)

    def _send_idle(self):
        self.pill.itemconfigure(self.send_bg, fill=T.ACCENT if self.entry.get() else T.ACCENT_DIM)

    def _sync_placeholder(self):
        if self.entry.get():
            self.pill.itemconfigure(self.placeholder_item, state="hidden")
        else:
            self.pill.itemconfigure(self.placeholder_item, state="normal")
        self._send_idle()

    def _clear_body(self):
        for wdg in self.body.winfo_children():
            wdg.destroy()

    def new_chat(self):
        """Ctrl+L or "New chat": clear the conversation shown in the bar."""
        if self.busy or self._pending_confirm is not None:
            return
        self.msgs, self._rows = [], []
        self._render()
        self._resize()

    def _greeting(self) -> tuple[str, str]:
        h = dt.datetime.now().hour
        a = f", {self.address}" if self.address else ""
        if h >= 22 or h < 5:
            return f"Burning the midnight oil{a}?", "I'm here. What do you need?"
        part = "morning" if h < 12 else "afternoon" if h < 17 else "evening"
        return f"Good {part}{a}.", "What can I do for you?"

    # ---------------------------------------------------------- the conversation
    def _render(self, typing: bool = False, animate_last: bool = False):
        """Draw the conversation: welcome + suggestions when empty, otherwise the latest messages."""
        self._typing += 1
        self._clear_body()
        if not self.msgs and not typing:
            self._show_welcome()
            return
        msgs = self.msgs[-self.KEEP:]
        for m in msgs[:-1]:
            self._message(m)
        if msgs:
            self._message(msgs[-1], animate=animate_last and msgs[-1]["who"] == "jarvis", last=True)
        if typing:
            self._typing_bubble()
        self._trim()

    def _trim(self):
        """Older messages make room when the bar would grow past its height."""
        try:
            self.root.update_idletasks()
            kids = self.body.winfo_children()
            while len(kids) > 2 and self.frame.winfo_reqheight() > MAX_H:
                kids[0].destroy()
                kids = kids[1:]
                self.root.update_idletasks()
        except tk.TclError:
            pass

    def _show_welcome(self):
        big, small = self._greeting()
        tk.Label(self.body, text=big, bg=T.SURFACE, fg=T.TEXT, font=T.F(T.S(19), "bold", "display"),
                 anchor="w").pack(fill="x", pady=(6, 0))
        tk.Label(self.body, text=small, bg=T.SURFACE, fg=T.MUTED, font=T.F(T.S(12)), anchor="w").pack(fill="x")
        tk.Label(self.body, text="TRY", bg=T.SURFACE, fg=T.FAINT, font=T.F(T.S(8), "bold")).pack(anchor="w",
                                                                                                 pady=(14, 6))
        wrap = tk.Frame(self.body, bg=T.SURFACE)
        wrap.pack(fill="x")
        rows, used, limit = [tk.Frame(wrap, bg=T.SURFACE)], 0, self.W - 50
        rows[0].pack(fill="x", pady=3)
        for s in random.sample(SUGGESTIONS, 8):
            chip = Chip(rows[-1], s, self._run_suggestion)
            if used + chip.w + 8 > limit:
                chip.c.destroy()
                if len(rows) == 2:                             # at most two rows
                    break
                rows.append(tk.Frame(wrap, bg=T.SURFACE))
                rows[-1].pack(fill="x", pady=3)
                used = 0
                chip = Chip(rows[-1], s, self._run_suggestion)
            chip.pack(side="left", padx=(0, 8))
            used += chip.w + 8

    def _message(self, m: dict, animate: bool = False, last: bool = False):
        box = tk.Frame(self.body, bg=T.SURFACE)
        box.pack(fill="x", pady=(6, 2))
        if m["who"] == "you":
            self._bubble(box, m["text"], mine=True)
            return
        head = tk.Frame(box, bg=T.SURFACE)
        head.pack(fill="x", pady=(0, 3))
        col = {"error": T.AMBER, "alert": T.RED}.get(m.get("tone"), T.ACCENT)
        tk.Label(head, text="●", bg=T.SURFACE, fg=col, font=T.F(T.S(8))).pack(side="left")
        tk.Label(head, text=f" {self.name.upper()}", bg=T.SURFACE, fg=T.MUTED, font=T.F(T.S(9), "bold")).pack(side="left")
        tk.Label(head, text=f"  ·  {time.strftime('%H:%M', time.localtime(m['at']))}", bg=T.SURFACE,
                 fg=T.FAINT, font=T.F(T.S(9))).pack(side="left")
        if last and m.get("badge"):
            tk.Label(head, text=m["badge"].upper(), bg=T.blend(T.SURFACE, T.ACCENT, 0.14), fg=T.ACCENT,
                     font=T.F(T.S(8), "bold"), padx=7, pady=1).pack(side="right")
        self._bubble(box, m["text"] or "Done.", mine=False, edge=col if m.get("tone") else None, animate=animate)
        if last and m.get("rows"):
            self._draw_rows(m["rows"], box)
        if last and m.get("detail"):
            tk.Label(box, text=m["detail"], bg=T.SURFACE, fg=T.FAINT, font=T.F(T.S(9), kind="mono"), justify="left",
                     anchor="w", wraplength=self.W - 60).pack(fill="x", pady=(5, 0))

    def _bubble(self, parent, text: str, mine: bool, edge: str | None = None, animate: bool = False):
        """A rounded message bubble: yours on the right in accent, Jarvis's on the left. Right-click copies it."""
        cw = self.W - 36
        maxw = int(cw * (0.78 if mine else 0.9))
        px, py = T.S(15), T.S(10)
        fnt = T.F(T.S(13))
        fg = T.TEXT
        c = tk.Canvas(parent, width=cw, height=20, bg=T.SURFACE, highlightthickness=0, bd=0)
        c.pack(fill="x")
        tid = c.create_text(0, 0, text=text, font=fnt, width=maxw - 2 * px, anchor="nw", fill=fg)
        bb = None
        try:
            bb = c.bbox(tid)
        except tk.TclError:
            pass
        if bb and len(bb) == 4:
            tw, th = bb[2] - bb[0], bb[3] - bb[1]
        else:                                       # no measurement available (tests): a safe estimate
            per_line = max(1, (maxw - 2 * px) // 8)
            lines = sum(max(1, -(-len(part) // per_line)) for part in text.split("\n"))
            tw, th = min(maxw - 2 * px, 8 * max(len(p) for p in text.split("\n"))), lines * T.S(20)
        bw, bh = tw + 2 * px, th + 2 * py
        x1 = cw - bw - 1 if mine else 1
        fill = T.blend(T.SURFACE, T.ACCENT, 0.22) if mine else T.RAISED
        line = T.blend(T.SURFACE, T.ACCENT, 0.4) if mine else (edge or T.BORDER)
        bg = T.round_rect(c, x1, 1, x1 + bw, bh, T.S(16), fill=fill, outline=line)
        c.coords(tid, x1 + px, py)
        c.tag_raise(tid)
        c.configure(height=bh + 2)
        c.bind("<Button-3>", lambda e: self._copy(text))
        if animate and len(text) > 1:
            self._type_on(c, tid, text)
        return c, bg

    def _type_on(self, c, tid, text: str):
        """Reveal a reply quickly, a few letters at a time (about a third of a second in all)."""
        token = self._typing
        step = max(2, len(text) // 22)
        c.itemconfigure(tid, text="")

        def tick(n=0):
            try:
                if token != self._typing:                  # redrawn meanwhile: just show it all
                    if c.winfo_exists():
                        c.itemconfigure(tid, text=text)
                    return
                if not c.winfo_exists():
                    return
                n = min(len(text), n + step)
                c.itemconfigure(tid, text=text[:n])
                if n < len(text):
                    c.after(15, lambda: tick(n))
            except tk.TclError:
                pass
        tick()

    def _typing_bubble(self):
        """Three pulsing dots while Jarvis works."""
        box = tk.Frame(self.body, bg=T.SURFACE)
        box.pack(fill="x", pady=(6, 2))
        h = T.S(36)
        c = tk.Canvas(box, width=T.S(78), height=h + 2, bg=T.SURFACE, highlightthickness=0, bd=0)
        c.pack(anchor="w")
        T.round_rect(c, 1, 1, T.S(76), h, h // 2, fill=T.RAISED, outline=T.BORDER)
        r = T.S(4)
        dots = [c.create_oval(0, 0, 1, 1, outline="", fill=T.MUTED) for _ in range(3)]
        token = self._typing

        def pulse(t=0):
            if token != self._typing or not self.busy:
                return
            try:
                for i, d in enumerate(dots):
                    b = (math.sin(t / 3 - i * 0.9) + 1) / 2
                    cx, cy = T.S(22) + i * T.S(16), h / 2 + 1 - 3 * b
                    c.coords(d, cx - r, cy - r, cx + r, cy + r)
                    c.itemconfigure(d, fill=T.blend(T.FAINT, T.VIOLET, b))
                c.after(40, lambda: pulse(t + 1))
            except tk.TclError:
                pass
        pulse()

    def _copy(self, text: str):
        try:
            self.root.clipboard_clear()
            self.root.clipboard_append(text)
            self._set_status("Copied", T.GREEN)
            self.root.after(1500, lambda: self._set_status("Ready") if not self.busy else None)
        except tk.TclError:
            pass

    def _add(self, who: str, text: str, **extra):
        self.msgs.append({"who": who, "text": text, "at": time.time(), **extra})
        del self.msgs[:-self.KEEP]

    def _run_suggestion(self, text: str):
        self.entry.delete(0, "end")
        self.entry.insert(0, text)
        self._sync_placeholder()
        self._submit()

    def _show_thinking(self):
        self._set_status("Thinking…", T.VIOLET)
        self._render(typing=True)
        self._resize()

    @staticmethod
    def _split(result: str) -> tuple[str, str, str]:
        """'reply\\n\\n[model 92%] prog · reply: x' -> (reply, badge, technical line)."""
        reply, detail = result, ""
        if "\n\n" in result:
            head, tail = result.rsplit("\n\n", 1)
            if tail.startswith("["):
                reply, detail = head, tail
        badge = ""
        m = re.match(r"\[([^\]]+)\]\s*(.*)", detail, re.S)
        if m:
            badge, detail = m.group(1), m.group(2)
            detail = re.sub(r"\s*·\s*reply:\s*\S+\s*$", "", detail).strip()
        return reply.strip(), badge, detail

    def _show_reply(self, result: str, rows: list[dict] | None = None, tone: str | None = None):
        self._rows = rows or []
        reply, badge, detail = self._split(result)
        self._add("jarvis", reply or "Done.", badge=badge, detail=detail, rows=self._rows, tone=tone)
        self._render(animate_last=True)
        self._resize()

    # ---------------------------------------------------------- memory search results
    ICONS = {"web": "◍", "image": "▣", "video": "▶", "audio": "♪", "document": "▤", "archive": "▦",
             "installer": "⬢", "code": "‹›", "screenshot": "▣"}

    def _icon(self, row: dict) -> str:
        if row["source"] == "note":
            return "✎"
        if row["source"] == "task":
            return "☐"
        if row["source"] == "web":
            return self.ICONS["web"]
        if row.get("screenshot"):
            return self.ICONS["screenshot"]
        from .. import filetypes
        for cat, exts in filetypes.CATEGORIES.items():
            if (row.get("ext") or "") in exts:
                return self.ICONS.get(cat, "•")
        return "•"

    @staticmethod
    def _age(ts: float) -> str:
        s = max(0, time.time() - (ts or 0))
        for unit, sec in (("y", 31536000), ("mo", 2592000), ("d", 86400), ("h", 3600), ("m", 60)):
            if s >= sec:
                return f"{int(s // sec)}{unit} ago"
        return "now"

    def _draw_rows(self, rows: list[dict], parent=None):
        import os
        parent = parent or self.body
        box = tk.Frame(parent, bg=T.SURFACE)
        box.pack(fill="x", pady=(8, 0))
        for i, row in enumerate(rows[:6]):
            line = tk.Frame(box, bg=T.RAISED, padx=12, pady=7, cursor="hand2", highlightthickness=1,
                            highlightbackground=T.BORDER)
            line.pack(fill="x", pady=2)
            icon = tk.Label(line, text=self._icon(row), bg=T.RAISED, fg=T.ACCENT, font=T.F(T.S(13)), width=2)
            icon.pack(side="left")
            mid = tk.Frame(line, bg=T.RAISED)
            mid.pack(side="left", fill="x", expand=True, padx=(6, 0))
            title = tk.Label(mid, text=row["title"][:80], bg=T.RAISED, fg=T.TEXT, font=T.F(T.S(11), "bold"),
                             anchor="w")
            title.pack(fill="x")
            if row["source"] == "task":
                where = ("overdue · " if row.get("overdue") else "") + (row.get("due") or "no deadline")
            elif row["source"] == "note":
                where = "your journal" if row.get("kind") == "journal" else "your notes"
            elif row["source"] == "web":
                where = row["path"].split("//")[-1].split("/")[0]
            else:
                where = os.path.dirname(row["path"])
            sub_text = f"{where}  ·  {self._age(row.get('mtime', 0))}"
            if row.get("snippet"):
                sub_text += "  ·  " + row["snippet"].replace("[", "").replace("]", "")[:70]
            sub = tk.Label(mid, text=sub_text, bg=T.RAISED, fg=T.FAINT, font=T.F(T.S(9)), anchor="w")
            sub.pack(fill="x")
            key = tk.Label(line, text=f"Ctrl+{i + 1}", bg=T.RAISED, fg=T.FAINT, font=T.F(T.S(9)))
            key.pack(side="right")
            for w in (line, icon, mid, title, sub, key):
                w.bind("<Button-1>", lambda e, k=i: self._open_row(k))
                w.bind("<Button-3>", lambda e, k=i: self._open_row(k, reveal=True))
                w.bind("<Enter>", lambda e, l=line: l.configure(highlightbackground=T.ACCENT_DIM))
                w.bind("<Leave>", lambda e, l=line: l.configure(highlightbackground=T.BORDER))
        tk.Label(parent, text="Click to open  ·  right-click to show in folder  ·  Esc closes", bg=T.SURFACE,
                 fg=T.FAINT, font=T.F(T.S(9))).pack(anchor="w", pady=(4, 0))

    def _open_row(self, i: int, reveal: bool = False):
        """Open a search result (or show it in its folder). Says what it's doing, then gets out of the way."""
        if i >= len(self._rows):
            return
        row = self._rows[i]
        rows = self._rows
        if row["source"] in ("note", "task"):         # a note or task opens right here, in full
            self._show_reply(row.get("text") or row["title"], rows)
            return
        verb = "Showing" if reveal and row["source"] != "web" else "Opening"
        self._set_status(f"{verb} {row['title'][:40]}…", T.ACCENT)
        self.orb.set("success")
        self.root.update_idletasks()
        try:
            if row["source"] == "web":
                import webbrowser
                webbrowser.open(row["path"])
            elif reveal:
                import subprocess
                subprocess.Popen(["explorer", "/select,", row["path"]])
            else:
                import os
                if not os.path.exists(row["path"]):
                    raise FileNotFoundError("it was moved or deleted since it was indexed")
                os.startfile(row["path"])                 # noqa: Windows
        except (OSError, AttributeError) as e:
            self.orb.set("error")
            self._set_status("Ready")
            self._show_reply(f"I couldn't open {row['title']}: {e}", rows, tone="error")
            return
        # stay open on top with the same results, so you can open another one (Esc closes the bar)
        self.root.after(400, lambda: (self._set_status("Ready"), self._show_reply(
            f"Opened {row['title']}. Pick another, or press Esc to close.", rows)))

    def _show_confirm(self, tier: Tier, summary: str, items: list[str]):
        self._typing += 1
        self._clear_body()
        danger = tier >= Tier.DESTRUCTIVE
        col = T.RED if danger else T.AMBER
        self.orb.set("alert" if danger else "error")
        self._set_status("Waiting for your answer", col)
        cbg = T.blend(T.SURFACE, col, 0.06)
        card = tk.Frame(self.body, bg=cbg, padx=16, pady=14, highlightthickness=1,
                        highlightbackground=T.blend(T.SURFACE, col, 0.45))
        card.pack(fill="x", pady=(6, 4))
        head = tk.Frame(card, bg=cbg)
        head.pack(fill="x")
        tk.Label(head, text="●", bg=cbg, fg=col, font=T.F(T.S(11))).pack(side="left")
        tk.Label(head, text="  " + ("This can't be undone easily" if danger else "Please confirm").upper(),
                 bg=cbg, fg=col, font=T.F(T.S(9), "bold")).pack(side="left")
        tk.Label(card, text=summary, bg=cbg, fg=T.TEXT, font=T.F(T.S(13)), justify="left", anchor="w",
                 wraplength=self.W - 80).pack(fill="x", pady=(8, 6))
        if items:
            box = tk.Frame(card, bg=T.RAISED, padx=12, pady=8, highlightthickness=1, highlightbackground=T.BORDER)
            box.pack(fill="x", pady=(0, 10))
            for it in items[:8]:
                tk.Label(box, text="·  " + str(it), bg=T.RAISED, fg=T.MUTED, font=T.F(T.S(10), kind="mono"),
                         anchor="w").pack(fill="x")
            if len(items) > 8:
                tk.Label(box, text=f"   …and {len(items) - 8} more", bg=T.RAISED, fg=T.FAINT,
                         font=T.F(T.S(10)), anchor="w").pack(fill="x")
        btns = tk.Frame(card, bg=cbg)
        btns.pack(anchor="e", pady=(4, 0))
        self._button(btns, "Cancel   Esc", T.RAISED, T.TEXT, lambda: self._answer(False)).pack(side="left", padx=(0, 8))
        self._button(btns, ("Yes, delete" if danger else "Yes, do it") + "   ⏎", col, T.BG,
                     lambda: self._answer(True)).pack(side="left")
        self.show()
        self._resize()

    @staticmethod
    def _button(parent, text, bg, fg, cmd) -> tk.Label:
        b = tk.Label(parent, text=text, bg=bg, fg=fg, font=T.F(T.S(11), "bold"), padx=16, pady=7, cursor="hand2")
        b.bind("<Button-1>", lambda e: cmd())
        b.bind("<Enter>", lambda e: b.configure(bg=T.blend(bg, "#ffffff", 0.12)))
        b.bind("<Leave>", lambda e: b.configure(bg=bg))
        return b

    # ---------------------------------------------------------- input
    def _history(self, step: int):
        if not self.history or self.busy:
            return
        self.hist_i = max(0, min(len(self.history) - 1, self.hist_i + step))
        self.entry.delete(0, "end")
        self.entry.insert(0, self.history[self.hist_i])
        self._sync_placeholder()

    def _submit(self, _event=None):
        if self._pending_confirm is not None:          # Enter while a confirmation is showing = yes
            self._answer(True)
            return "break"
        if self.busy:
            return "break"
        text = self.entry.get().strip()
        if not text:
            return "break"
        self.history.append(text)
        self.hist_i = len(self.history)
        self.busy = True
        self.orb.set("thinking")
        self._add("you", text)
        self.entry.delete(0, "end")
        self._sync_placeholder()
        self.entry.configure(state="disabled")
        self._show_thinking()

        def work():
            try:
                result = self.on_submit(text)
            except Exception as e:                         # never leave the bar stuck in "working"
                result = f"Something went wrong: {e}"
            self.post("result", result)
        threading.Thread(target=work, daemon=True, name="command").start()
        return "break"

    def voice_submit(self, text: str, on_reply=None) -> bool:
        """Phase 15: a command you said. Shown like a typed one; on_reply(result) gets the answer (to speak it)."""
        if self.busy or self._pending_confirm is not None:
            return False
        try:
            self.show()
        except Exception:
            pass
        self.history.append(text)
        self.hist_i = len(self.history)
        self.busy = True
        self.orb.set("thinking")
        self._add("you", "🎙 " + text)
        self.entry.configure(state="disabled")
        self._show_thinking()

        def work():
            try:
                result = self.on_submit(text)
            except Exception as e:
                result = f"Something went wrong: {e}"
            self.post("result", result)
            if on_reply:
                try:
                    on_reply(result)
                except Exception:
                    pass
        threading.Thread(target=work, daemon=True, name="voice-command").start()
        return True

    def _finish(self, result: str):
        if getattr(self, "away", False):            # it stepped aside to click: answer with a note, keep focus where it is
            self.away = False
            reply = self._split(result)[0] or result
            Toast(self.root, self.name, reply[:400], T.ACCENT, seconds=8)
        self.busy = False
        self.entry.configure(state="normal")
        self.entry.delete(0, "end")
        self._sync_placeholder()
        self.entry.focus_set()
        low = result.lower()
        bad = low.startswith(("something went wrong", "sorry", "i couldn't", "couldn't")) or "failed" in low[:80]
        self.orb.set("error" if bad else "success")
        self._set_status("Ready")
        self.root.after(1800, lambda: self.orb.set("idle") if not self.busy else None)
        rows = self.results_provider() if self.results_provider else []
        self._show_reply(result, rows, tone="error" if bad else None)

    # ---------------------------------------------------------- confirmations (called from the worker thread)
    def confirm(self, tier: Tier, summary: str, items: list[str]) -> bool:
        if threading.current_thread() is self._ui_thread:          # not on a worker: plain dialog
            body = summary + ("\n\n" + "\n".join(f"  - {i}" for i in items[:15]) if items else "")
            return messagebox.askyesno("Confirm", body + "\n\nProceed?", parent=self.root)
        done, answer = threading.Event(), [False]
        self._pending_confirm = (done, answer)
        self.post("confirm_ui", (tier, summary, items))
        done.wait()
        return answer[0]

    def _answer(self, yes: bool):
        if self._pending_confirm is None:
            return
        done, answer = self._pending_confirm
        self._pending_confirm = None
        answer[0] = yes
        self.orb.set("thinking")
        self._show_thinking()
        done.set()

    def _key_yes(self, _e=None):
        if self._pending_confirm is not None:
            self._answer(True)
            return "break"

    def _key_no(self, _e=None):
        if self._pending_confirm is not None:
            self._answer(False)
            return "break"

    def mainloop(self):
        self.root.mainloop()
