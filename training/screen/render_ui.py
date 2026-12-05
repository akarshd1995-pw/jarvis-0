"""Fake app screens for training the UI element detector (phase 13), drawn with PIL, with every element labelled.

    img, items = render_ui(random.Random(1), FontBank(find_fonts()), 640, 384)
    items: [{"cls": "button", "box": (x0, y0, x1, y1), "text": "Save"}, ...]

Each screen is a window (sometimes with a title bar), maybe a sidebar, and rows of widgets in a random theme (light,
dark or coloured; flat or rounded; any accent colour) at a random UI scale. On top, sometimes a menu, a dialog over a
dimmed window, or alert banners. Plain text, headings, cards and pictures are drawn too, unlabelled, so the detector
learns that not every word is something to click.
Fonts are split: every fifth font is kept for the test screens, so grading uses lettering it never trained on.
"""
from __future__ import annotations

import colorsys
import io
import math
import random

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

ICONS = ["close", "minimize", "maximize", "search", "menu", "back", "more", "settings", "plus", "refresh"]
CLASSES = ["button", "input", "checkbox", "toggle", "link", "tab", "dropdown", "menu_item", "dialog", "alert"] + \
          [f"icon_{n}" for n in ICONS]
CLICKABLE = ["button", "input", "checkbox", "toggle", "link", "tab", "dropdown", "menu_item"]

BUTTONS = ["Submit", "Save", "Cancel", "OK", "Sign in", "Log in", "Next", "Continue", "Download", "Upload", "Apply",
           "Delete", "Send", "Search", "Add to cart", "Buy now", "Learn more", "Install", "Update now", "Close", "Yes",
           "No", "Retry", "Browse", "Create account", "Get started", "Subscribe", "Share", "Edit", "Export", "Import",
           "Open", "Run", "Confirm", "Back", "Done", "Allow", "Block", "Accept", "Decline", "Reply", "Forward",
           "Join meeting", "Start", "Stop", "Pause", "Resume", "Restart now", "Skip", "Save changes", "Discard",
           "Don't save", "Sign up", "Pay now", "Place order", "Check out", "Try again", "Upgrade", "Remove", "Rename",
           "New folder", "Clear", "Reset", "Generate", "Publish", "Post", "Follow", "Message", "Book now", "Verify"]
PLACEHOLDERS = ["Search", "Email", "Password", "Username", "Full name", "Phone number", "Type a message",
                "Search or type a URL", "Enter amount", "Search files", "Address", "City", "Enter OTP", "Comment",
                "Write a reply...", "Search settings", "First name", "Last name", "Card number", "Coupon code",
                "Search YouTube", "Ask anything", "Filter", "Find in page", "Company", "Subject", "To"]
VALUES = ["akarsh", "hello world", "Bengaluru", "9876543210", "rent agreement", "lofi beats", "report.pdf",
          "jarvis", "500", "test@example.com", "MG Road", "2026-12-05", "Downloads", "python tutorial"]
CHECKS = ["Remember me", "I agree to the terms", "Keep me signed in", "Show password", "Enable notifications",
          "Dark mode", "Auto-save", "Send me updates", "Start on login", "Use location", "Select all",
          "Don't ask again", "Wi-Fi", "Bluetooth", "Sync", "Hide extensions", "Open after download", "Subtitles",
          "Night light", "Do not disturb", "Airplane mode", "Shuffle", "Repeat", "Private", "Mute"]
LINKS = ["Forgot password?", "Terms of service", "Privacy policy", "Help", "Learn more", "View all", "Sign up",
         "Back to home", "See details", "Contact us", "Need help?", "Show more", "Read more", "Unsubscribe",
         "Create an account", "Manage settings", "Open in browser", "Edit profile", "Report a problem", "FAQ"]
TABS = ["Home", "Settings", "Profile", "General", "Advanced", "Overview", "Files", "Activity", "Downloads", "History",
        "Explore", "Library", "Inbox", "Sent", "Drafts", "Videos", "Shorts", "Playlists", "About", "Security",
        "Privacy", "Display", "Sound", "Network", "Apps", "Accounts", "Updates", "All", "Images", "News", "Maps"]
DROPDOWNS = ["English", "India", "Select an option", "All files", "Newest first", "100%", "Medium", "Default",
             "1080p", "Light", "Automatic", "This week", "Hindi", "Everyone", "Public", "Sort by", "Last 7 days",
             "Speaker", "Microphone", "Never", "5 minutes", "Indian Rupee", "Bengaluru"]
MENU = ["New", "Open", "Save", "Save As", "Print", "Exit", "Undo", "Redo", "Cut", "Copy", "Paste", "Find",
        "Replace", "Preferences", "Select All", "Zoom in", "Zoom out", "Full screen", "Rename", "Properties",
        "Open with", "Send to", "Delete", "Refresh", "Sort by", "View", "Share", "Copy link", "Download",
        "Open in new tab", "Inspect", "Add to playlist", "Pin", "Move to", "Archive", "Mark as read", "Settings"]
ALERTS_ERR = ["Error: file not found", "Something went wrong. Please try again.", "Connection failed",
              "Invalid email address", "Access denied", "Payment declined", "Password is incorrect",
              "Unable to connect to the server", "This field is required", "Upload failed: file too large",
              "The installer has encountered an unexpected error", "Network error. Check your connection.",
              "Couldn't save the file", "Your session has expired", "404 - Page not found",
              "Failed to load resource", "Sign-in failed. Try again later.", "Error 0x80070005: Access is denied"]
ALERTS_OK = ["Your changes were saved", "Update available", "Warning: low disk space", "Download complete",
             "You're offline", "New version available", "Copied to clipboard", "Message sent",
             "Your password expires in 3 days", "Syncing paused", "Battery saver is on", "Backup complete"]
TITLES = ["Error", "Confirm", "Save changes?", "Delete file?", "Warning", "Update", "Are you sure?", "Sign in",
          "Something went wrong", "Permission needed", "Replace file?", "Unsaved changes", "Install update",
          "Allow notifications?", "Network error", "Settings"]
APP_TITLES = ["Settings", "File Explorer", "Untitled - Notepad", "Inbox - Mail", "Jarvis", "Downloads",
              "Visual Studio Code", "Google Chrome", "Spotify", "Discord", "Steam", "Calculator", "Photos",
              "Microsoft Store", "YouTube", "Gmail", "WhatsApp", "Task Manager", "Control Panel", "Zoom"]
PARAGRAPH = ("the quick summary of your account shows recent activity and saved items you can manage from here "
             "choose what to sync and how often files are backed up to the cloud while you work on other things "
             "meeting notes for monday include the budget review and the release plan for next week").split()


# ------------------------------------------------------------------ colours
def _rgb(h: float, s: float, v: float) -> tuple[int, int, int]:
    r, g, b = colorsys.hsv_to_rgb(h % 1.0, max(0, min(1, s)), max(0, min(1, v)))
    return int(r * 255), int(g * 255), int(b * 255)


def _mix(a, b, t: float) -> tuple[int, int, int]:
    return tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(3))


def _lum(c) -> float:
    return 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]


def theme(r: random.Random) -> dict:
    dark = r.random() < 0.38
    hue = r.random()
    tint = r.uniform(0, 0.12)
    if dark:
        bg = _rgb(hue, tint, r.uniform(0.07, 0.2))
        fg = _rgb(hue, 0.04, r.uniform(0.85, 1.0))
    else:
        bg = _rgb(hue, tint * 0.5, r.uniform(0.93, 1.0))
        fg = _rgb(hue, 0.05, r.uniform(0.05, 0.25))
    accent = _rgb(r.random(), r.uniform(0.45, 0.95), r.uniform(0.55, 0.9) if dark else r.uniform(0.45, 0.8))
    panel = _mix(bg, fg, r.uniform(0.03, 0.09))
    return {"dark": dark, "bg": bg, "fg": fg, "muted": _mix(bg, fg, r.uniform(0.45, 0.6)),
            "border": _mix(bg, fg, r.uniform(0.18, 0.35)), "panel": panel, "accent": accent,
            "on_accent": (255, 255, 255) if _lum(accent) < 165 else (10, 10, 10),
            "input": _mix(bg, (0, 0, 0) if dark else (255, 255, 255), r.uniform(0.2, 0.8)),
            "radius": r.choice([0, 2, 3, 4, 6, 8, 12, 99]), "stroke": r.choice([1, 1, 1, 2]),
            "danger": _rgb(r.uniform(-0.02, 0.03), r.uniform(0.6, 0.9), r.uniform(0.6, 0.9)),
            "warn": _rgb(r.uniform(0.09, 0.14), r.uniform(0.6, 0.95), r.uniform(0.75, 0.98)),
            "ok": _rgb(r.uniform(0.28, 0.4), r.uniform(0.4, 0.8), r.uniform(0.5, 0.8)),
            "info": _rgb(r.uniform(0.55, 0.62), r.uniform(0.4, 0.8), r.uniform(0.6, 0.9))}


# ------------------------------------------------------------------ the canvas
class Canvas:
    def __init__(self, r: random.Random, fonts, W: int, H: int, t: dict, scale: float):
        self.r, self.fonts, self.W, self.H, self.t, self.s = r, fonts, W, H, t, scale
        self.img = Image.new("RGB", (W, H), t["bg"])
        self.d = ImageDraw.Draw(self.img)
        self.items: list[dict] = []
        self.taken = np.zeros((H, W), dtype=bool)

    def font(self, size: float):
        return self.fonts.get(self.r, max(8, int(round(size * self.s))))

    def text_size(self, text: str, font) -> tuple[int, int, int, int]:
        x0, y0, x1, y1 = font.getbbox(text)
        return x0, y0, x1 - x0, y1 - y0

    def text(self, x: int, y: int, text: str, font, fill) -> tuple[int, int, int, int]:
        ox, oy, w, h = self.text_size(text, font)
        self.d.text((x - ox, y - oy), text, font=font, fill=fill)
        return x, y, x + w, y + h

    def rect(self, box, fill=None, outline=None, radius: int | None = None, width: int | None = None):
        rad = self.t["radius"] if radius is None else radius
        x0, y0, x1, y1 = box
        rad = min(rad, (y1 - y0) // 2, (x1 - x0) // 2)
        w = self.t["stroke"] if width is None else width
        if rad > 0:
            self.d.rounded_rectangle(box, radius=rad, fill=fill, outline=outline, width=w)
        else:
            self.d.rectangle(box, fill=fill, outline=outline, width=w)

    def free(self, box, pad: int = 2) -> bool:
        x0, y0, x1, y1 = box
        if x0 < 0 or y0 < 0 or x1 > self.W or y1 > self.H:
            return False
        return not self.taken[max(0, y0 - pad):y1 + pad, max(0, x0 - pad):x1 + pad].any()

    def take(self, box) -> None:
        x0, y0, x1, y1 = box
        self.taken[max(0, y0):y1, max(0, x0):x1] = True

    def label(self, cls: str, box, text: str = "") -> None:
        x0, y0, x1, y1 = (int(v) for v in box)
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(self.W, x1), min(self.H, y1)
        if x1 - x0 >= 3 and y1 - y0 >= 3:
            self.items.append({"cls": cls, "box": (x0, y0, x1, y1), "text": text})


# ------------------------------------------------------------------ widgets: each returns its box or None
def icon(c: Canvas, name: str, x: int, y: int, size: int, color, label: bool = True) -> tuple:
    d, s = c.d, size
    w = max(1, int(round(s / 9)))
    cx, cy = x + s / 2, y + s / 2
    if name == "close":
        m = s * 0.22
        d.line([(x + m, y + m), (x + s - m, y + s - m)], fill=color, width=w)
        d.line([(x + s - m, y + m), (x + m, y + s - m)], fill=color, width=w)
    elif name == "minimize":
        d.line([(x + s * 0.2, cy), (x + s * 0.8, cy)], fill=color, width=w)
    elif name == "maximize":
        m = s * 0.22
        d.rectangle([x + m, y + m, x + s - m, y + s - m], outline=color, width=w)
    elif name == "search":
        rr = s * 0.28
        d.ellipse([cx - rr - s * 0.08, cy - rr - s * 0.08, cx + rr - s * 0.08, cy + rr - s * 0.08], outline=color, width=w)
        d.line([(cx + rr * 0.55, cy + rr * 0.55), (x + s * 0.85, y + s * 0.85)], fill=color, width=w + 1)
    elif name == "menu":
        for k in (0.3, 0.5, 0.7):
            d.line([(x + s * 0.2, y + s * k), (x + s * 0.8, y + s * k)], fill=color, width=w)
    elif name == "back":
        d.line([(x + s * 0.2, cy), (x + s * 0.8, cy)], fill=color, width=w)
        d.line([(x + s * 0.2, cy), (x + s * 0.45, y + s * 0.25)], fill=color, width=w)
        d.line([(x + s * 0.2, cy), (x + s * 0.45, y + s * 0.75)], fill=color, width=w)
    elif name == "more":
        rr = max(1, s * 0.07)
        horiz = c.r.random() < 0.6
        for k in (0.25, 0.5, 0.75):
            px, py = (x + s * k, cy) if horiz else (cx, y + s * k)
            d.ellipse([px - rr, py - rr, px + rr, py + rr], fill=color)
    elif name == "settings":
        rr = s * 0.24
        for k in range(8):
            a = k * math.pi / 4
            d.line([(cx + math.cos(a) * rr, cy + math.sin(a) * rr), (cx + math.cos(a) * s * 0.4, cy + math.sin(a) * s * 0.4)],
                   fill=color, width=w + 1)
        d.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], outline=color, width=w)
        d.ellipse([cx - rr * 0.4, cy - rr * 0.4, cx + rr * 0.4, cy + rr * 0.4], outline=color, width=1)
    elif name == "plus":
        d.line([(x + s * 0.2, cy), (x + s * 0.8, cy)], fill=color, width=w)
        d.line([(cx, y + s * 0.2), (cx, y + s * 0.8)], fill=color, width=w)
    elif name == "refresh":
        rr = s * 0.3
        d.arc([cx - rr, cy - rr, cx + rr, cy + rr], 40, 330, fill=color, width=w)
        ax, ay = cx + rr * math.cos(math.radians(40)), cy + rr * math.sin(math.radians(40))
        d.polygon([(ax, ay - s * 0.14), (ax + s * 0.12, ay + s * 0.02), (ax - s * 0.1, ay + s * 0.04)], fill=color)
    box = (x, y, x + s, y + s)
    if label:
        c.label(f"icon_{name}", box)
    return box


def button(c: Canvas, x: int, y: int, text: str | None = None, kind: str | None = None) -> tuple | None:
    r, t = c.r, c.t
    text = text or r.choice(BUTTONS)
    f = c.font(r.choice([11, 12, 13, 14, 15]))
    _, _, tw, th = c.text_size(text, f)
    px, py = int(r.uniform(10, 22) * c.s), int(r.uniform(5, 10) * c.s)
    lead = r.random() < 0.15
    isz = th + 2
    w, h = tw + 2 * px + (isz + 6 if lead else 0), th + 2 * py
    box = (x, y, x + w, y + h)
    if not c.free(box):
        return None
    kind = kind or r.choice(["filled", "filled", "outline", "subtle", "danger"])
    if kind == "filled":
        c.rect(box, fill=t["accent"]); fg = t["on_accent"]
    elif kind == "danger":
        c.rect(box, fill=t["danger"]); fg = (255, 255, 255)
    elif kind == "outline":
        c.rect(box, outline=t["accent"] if r.random() < 0.5 else t["border"]); fg = t["accent"] if r.random() < 0.5 else t["fg"]
    else:
        c.rect(box, fill=_mix(t["bg"], t["fg"], 0.12)); fg = t["fg"]
    tx = x + px
    if lead:
        icon(c, r.choice(["plus", "search", "refresh", "back"]), tx, y + (h - isz) // 2, isz, fg, label=False)
        tx += isz + 6
    c.text(tx, y + py, text, f, fg)
    c.take(box)
    c.label("button", box, text)
    return box


def text_input(c: Canvas, x: int, y: int, width: int | None = None) -> tuple | None:
    r, t = c.r, c.t
    f = c.font(r.choice([11, 12, 13, 14]))
    filled = r.random() < 0.3
    text = r.choice(VALUES) if filled else r.choice(PLACEHOLDERS)
    _, _, tw, th = c.text_size("Ag", f)
    h = th + int(r.uniform(12, 20) * c.s)
    w = width or int(r.uniform(140, 320) * c.s)
    label_above = r.random() < 0.45
    lab = None
    if label_above:
        lf = c.font(r.choice([10, 11, 12]))
        lab_text = r.choice(["Email", "Name", "Password", "Search", "Phone", "Address", "Amount", "Username", "Message"])
        _, _, lw, lh = c.text_size(lab_text, lf)
        lab = (x, y, x + lw, y + lh)
        y = y + lh + int(5 * c.s)
    box = (x, y, x + w, y + h)
    if not c.free(box) or (lab and not c.free(lab)):
        return None
    if lab:
        c.text(lab[0], lab[1], lab_text, lf, t["fg"])
        c.take(lab)
    style = r.random()
    if style < 0.75:
        c.rect(box, fill=t["input"], outline=t["border"])
    else:                                            # underline only
        c.d.line([(x, y + h - 1), (x + w, y + h - 1)], fill=t["border"], width=max(1, t["stroke"]))
    tx = x + int(10 * c.s)
    if r.random() < 0.25:                            # a search icon inside
        isz = th + 2
        icon(c, "search", tx, y + (h - isz) // 2, isz, t["muted"], label=False)
        tx += isz + 6
    shown = text if c.text_size(text, f)[2] < w - (tx - x) - 8 else text[:8]
    c.text(tx, y + (h - th) // 2, shown, f, t["fg"] if filled else t["muted"])
    c.take(box)
    c.label("input", box, shown)
    return box


def checkbox(c: Canvas, x: int, y: int, kind: str | None = None) -> tuple | None:
    r, t = c.r, c.t
    text = r.choice(CHECKS)
    f = c.font(r.choice([11, 12, 13, 14]))
    _, _, tw, th = c.text_size(text, f)
    kind = kind or r.choice(["box", "box", "radio"])
    s = max(10, th + int(r.uniform(0, 4)))
    gap = int(8 * c.s)
    box = (x, y, x + s + gap + tw, y + max(s, th))
    if not c.free(box):
        return None
    on = r.random() < 0.5
    bx = (x, y, x + s, y + s)
    if kind == "radio":
        c.d.ellipse(bx, outline=t["accent"] if on else t["border"], width=max(1, t["stroke"]))
        if on:
            m = s * 0.28
            c.d.ellipse((x + m, y + m, x + s - m, y + s - m), fill=t["accent"])
    else:
        c.rect(bx, fill=t["accent"] if on else t["input"], outline=t["accent"] if on else t["border"],
               radius=min(4, t["radius"]))
        if on:
            col = t["on_accent"]
            c.d.line([(x + s * 0.22, y + s * 0.52), (x + s * 0.42, y + s * 0.72), (x + s * 0.78, y + s * 0.3)],
                     fill=col, width=max(1, s // 7))
    c.text(x + s + gap, y + (s - th) // 2, text, f, t["fg"])
    c.take(box)
    c.label("checkbox", box, text)
    return box


def toggle(c: Canvas, x: int, y: int) -> tuple | None:
    r, t = c.r, c.t
    text = r.choice(CHECKS)
    f = c.font(r.choice([11, 12, 13, 14]))
    _, _, tw, th = c.text_size(text, f)
    h = max(12, th + int(r.uniform(2, 6)))
    w = int(h * r.uniform(1.7, 2.1))
    gap = int(10 * c.s)
    left = r.random() < 0.6                          # label first, switch after (Windows settings style)
    total = tw + gap + w
    if left and r.random() < 0.5:
        gap = int(r.uniform(30, 120) * c.s)
        total = tw + gap + w
    box = (x, y, x + total, y + max(h, th))
    if not c.free(box):
        return None
    on = r.random() < 0.5
    sx = x + tw + gap if left else x
    tx = x if left else x + w + gap
    c.rect((sx, y, sx + w, y + h), fill=t["accent"] if on else t["input"], outline=t["accent"] if on else t["border"], radius=99)
    k = h - 6
    kx = sx + w - k - 3 if on else sx + 3
    c.d.ellipse((kx, y + 3, kx + k, y + 3 + k), fill=t["on_accent"] if on else t["muted"])
    c.text(tx, y + (h - th) // 2, text, f, t["fg"])
    c.take(box)
    c.label("toggle", box, text)
    return box


def link(c: Canvas, x: int, y: int) -> tuple | None:
    r, t = c.r, c.t
    text = r.choice(LINKS)
    f = c.font(r.choice([11, 12, 13, 14]))
    _, _, tw, th = c.text_size(text, f)
    box = (x, y, x + tw, y + th + 2)
    if not c.free(box):
        return None
    col = t["accent"] if r.random() < 0.85 else _rgb(0.6, 0.8, 0.9 if t["dark"] else 0.75)
    c.text(x, y, text, f, col)
    if r.random() < 0.5:
        c.d.line([(x, y + th + 1), (x + tw, y + th + 1)], fill=col, width=1)
    c.take(box)
    c.label("link", box, text)
    return box


def tabs(c: Canvas, x: int, y: int) -> tuple | None:
    r, t = c.r, c.t
    names = r.sample(TABS, r.randint(2, 6))
    f = c.font(r.choice([12, 13, 14, 15]))
    pad = int(r.uniform(10, 20) * c.s)
    _, _, _, th = c.text_size("Ag", f)
    h = th + int(r.uniform(12, 20) * c.s)
    widths = [c.text_size(n, f)[2] + 2 * pad for n in names]
    box = (x, y, x + sum(widths), y + h)
    if not c.free(box):
        return None
    style = r.choice(["underline", "pill", "boxed"])
    sel = r.randrange(len(names))
    cx = x
    for i, (n, w) in enumerate(zip(names, widths)):
        b = (cx, y, cx + w, y + h)
        if i == sel:
            if style == "underline":
                c.d.rectangle((cx + 4, y + h - 3, cx + w - 4, y + h), fill=t["accent"])
            elif style == "pill":
                c.rect((cx + 2, y + 2, cx + w - 2, y + h - 2), fill=_mix(t["bg"], t["accent"], 0.25), radius=99)
            else:
                c.rect(b, fill=t["panel"], outline=t["border"], radius=min(6, t["radius"]))
        c.text(cx + pad, y + (h - th) // 2, n, f, t["accent"] if i == sel and style == "underline" else
               (t["fg"] if i == sel else t["muted"]))
        c.label("tab", b, n)
        cx += w
    if style == "underline" and r.random() < 0.6:
        c.d.line([(x, y + h), (box[2], y + h)], fill=t["border"])
    c.take(box)
    return box


def dropdown(c: Canvas, x: int, y: int) -> tuple | None:
    r, t = c.r, c.t
    text = r.choice(DROPDOWNS)
    f = c.font(r.choice([11, 12, 13, 14]))
    _, _, tw, th = c.text_size(text, f)
    h = th + int(r.uniform(12, 18) * c.s)
    w = max(tw + int(48 * c.s), int(r.uniform(110, 220) * c.s))
    box = (x, y, x + w, y + h)
    if not c.free(box):
        return None
    c.rect(box, fill=t["input"], outline=t["border"])
    c.text(x + int(10 * c.s), y + (h - th) // 2, text, f, t["fg"])
    a = max(4, th // 3)
    ax, ay = x + w - int(14 * c.s) - a, y + h // 2 - a // 2
    c.d.line([(ax, ay), (ax + a, ay + a), (ax + 2 * a, ay)], fill=t["fg"], width=max(1, a // 3))
    c.take(box)
    c.label("dropdown", box, text)
    return box


def alert(c: Canvas, x: int, y: int, width: int | None = None, inline: bool = False) -> tuple | None:
    r, t = c.r, c.t
    err = r.random() < 0.65
    text = r.choice(ALERTS_ERR if err else ALERTS_OK)
    f = c.font(r.choice([11, 12, 13, 14]))
    _, _, tw, th = c.text_size(text, f)
    if inline:                                       # red text under a field
        box = (x, y, x + tw, y + th)
        if not c.free(box):
            return None
        c.text(x, y, text, f, t["danger"])
        c.take(box)
        c.label("alert", box, text)
        return box
    col = t["danger"] if err else r.choice([t["warn"], t["ok"], t["info"]])
    pad = int(r.uniform(8, 14) * c.s)
    isz = th + 4
    w = width or (tw + 2 * pad + isz + 10 + (int(30 * c.s) if r.random() < 0.4 else 0))
    h = max(th, isz) + 2 * pad
    box = (x, y, x + w, y + h)
    if not c.free(box) or w < tw + isz + 2 * pad:
        return None
    fill = _mix(t["bg"], col, r.uniform(0.12, 0.25))
    c.rect(box, fill=fill, outline=col if r.random() < 0.6 else None)
    if r.random() < 0.4:
        c.d.rectangle((x, y, x + int(4 * c.s), y + h), fill=col)
    ix, iy = x + pad, y + (h - isz) // 2
    c.d.ellipse((ix, iy, ix + isz, iy + isz), fill=col)
    c.text(ix + isz // 2 - 2, iy + 2, "!" if err else "i", c.font(9), (255, 255, 255))
    c.text(ix + isz + 10, y + (h - th) // 2, text, f, t["fg"])
    c.take(box)
    c.label("alert", box, text)
    return box


def plain(c: Canvas, x: int, y: int, heading: bool = False) -> tuple | None:
    r, t = c.r, c.t
    f = c.font(r.choice([18, 20, 24, 28]) if heading else r.choice([10, 11, 12, 13]))
    if heading:
        text = r.choice(APP_TITLES + TITLES + ["Welcome back", "Your account", "Recent files", "Notifications"])
    else:
        k = r.randint(3, 9)
        i = r.randrange(len(PARAGRAPH) - k)
        text = " ".join(PARAGRAPH[i:i + k]).capitalize()
    _, _, tw, th = c.text_size(text, f)
    box = (x, y, x + tw, y + th)
    if not c.free(box):
        return None
    c.text(x, y, text, f, t["fg"] if heading or r.random() < 0.5 else t["muted"])
    c.take(box)
    return box


def picture(c: Canvas, x: int, y: int) -> tuple | None:
    r = c.r
    w, h = int(r.uniform(40, 160) * c.s), int(r.uniform(30, 100) * c.s)
    box = (x, y, x + w, y + h)
    if not c.free(box):
        return None
    a, b = _rgb(r.random(), r.uniform(0.2, 0.8), r.uniform(0.3, 0.9)), _rgb(r.random(), r.uniform(0.2, 0.8), r.uniform(0.3, 0.9))
    for i in range(h):
        c.d.line([(x, y + i), (x + w, y + i)], fill=_mix(a, b, i / max(1, h)))
    for _ in range(r.randint(0, 4)):
        px, py, s = r.randint(x, x + w), r.randint(y, y + h), r.randint(4, 20)
        c.d.ellipse((px, py, px + s, py + s), fill=_rgb(r.random(), 0.5, 0.8))
    c.take(box)
    return box


WIDGETS = [(button, 6), (text_input, 4), (checkbox, 3), (toggle, 2), (link, 3), (dropdown, 2), (plain, 6),
           (picture, 1.5)]


# ------------------------------------------------------------------ overlays
def menu(c: Canvas, x: int, y: int) -> None:
    r, t = c.r, c.t
    names = r.sample(MENU, r.randint(3, 9))
    f = c.font(r.choice([11, 12, 13]))
    _, _, _, th = c.text_size("Ag", f)
    row = th + int(r.uniform(10, 16) * c.s)
    w = max(c.text_size(n, f)[2] for n in names) + int(r.uniform(50, 110) * c.s)
    h = row * len(names) + 8
    x, y = min(x, c.W - w - 2), min(y, c.H - h - 2)
    if x < 0 or y < 0:
        return
    sh = _mix(t["bg"], (0, 0, 0), 0.35)
    c.rect((x + 3, y + 3, x + w + 3, y + h + 3), fill=sh, radius=min(8, t["radius"]))
    c.rect((x, y, x + w, y + h), fill=_mix(t["bg"], t["fg"], 0.06) if t["dark"] else (255, 255, 255),
           outline=t["border"], radius=min(8, t["radius"]))
    hover = r.randrange(len(names)) if r.random() < 0.5 else -1
    for i, n in enumerate(names):
        b = (x + 4, y + 4 + i * row, x + w - 4, y + 4 + (i + 1) * row)
        if i == hover:
            c.rect(b, fill=_mix(t["bg"], t["accent"], 0.2), radius=min(4, t["radius"]))
        c.text(b[0] + int(10 * c.s), b[1] + (row - th) // 2, n, f, t["fg"])
        if r.random() < 0.15:
            c.text(b[2] - int(50 * c.s), b[1] + (row - th) // 2, r.choice(["Ctrl+S", "Ctrl+C", "F2", "Del", "Ctrl+N"]),
                   c.font(10), t["muted"])
        c.label("menu_item", b, n)
    c.items = [it for it in c.items if not _covered(it["box"], (x, y, x + w, y + h)) or it["cls"] == "menu_item"]


def dialog(c: Canvas) -> None:
    r, t = c.r, c.t
    if r.random() < 0.7:                                     # dim what's behind
        dim = Image.new("RGB", (c.W, c.H), (0, 0, 0))
        c.img = Image.blend(c.img, dim, r.uniform(0.3, 0.6))
        c.d = ImageDraw.Draw(c.img)
    c.items = []                                             # the window behind no longer takes clicks
    w, h = int(r.uniform(240, 420) * c.s), int(r.uniform(130, 230) * c.s)
    w, h = min(w, c.W - 20), min(h, c.H - 20)
    x, y = (c.W - w) // 2 + r.randint(-30, 30), (c.H - h) // 2 + r.randint(-20, 20)
    x, y = max(4, min(x, c.W - w - 4)), max(4, min(y, c.H - h - 4))
    c.taken[:] = True
    c.taken[y:y + h, x:x + w] = False
    c.rect((x, y, x + w, y + h), fill=t["bg"] if not t["dark"] else _mix(t["bg"], t["fg"], 0.08), outline=t["border"],
           radius=min(10, t["radius"]))
    c.take((x, y, x + w, y + 1))
    title = r.choice(TITLES)
    tf = c.font(r.choice([14, 15, 16, 18]))
    pad = int(16 * c.s)
    tb = c.text(x + pad, y + pad, title, tf, t["fg"])
    c.take(tb)
    if r.random() < 0.8:
        isz = int(14 * c.s)
        icon(c, "close", x + w - pad - isz, y + pad - 2, isz, t["muted"])
        c.take((x + w - pad - isz, y + pad - 2, x + w - pad, y + pad - 2 + isz))
    msg = r.choice(ALERTS_ERR + ALERTS_OK + ["Do you want to save changes to Untitled?", "This can't be undone.",
                                            "The file already exists. Replace it?", "Restart now to finish updating?"])
    mf = c.font(r.choice([11, 12, 13]))
    mb = c.text(x + pad, tb[3] + int(12 * c.s), msg[: max(10, (w - 2 * pad) // max(5, int(6 * c.s)))], mf, t["fg"])
    c.take(mb)
    if title in ("Error", "Something went wrong", "Network error") or msg in ALERTS_ERR:
        c.label("alert", mb, msg)
    choices = r.choice([["OK"], ["Cancel", "OK"], ["No", "Yes"], ["Don't save", "Cancel", "Save"], ["Cancel", "Delete"],
                        ["Later", "Restart now"], ["Retry", "Cancel"], ["Close"], ["Block", "Allow"]])
    bx = x + w - pad
    by = y + h - pad - int(30 * c.s)
    for i, ch in enumerate(reversed(choices)):
        f = c.font(13)
        bw = c.text_size(ch, f)[2] + int(30 * c.s)
        b = button(c, bx - bw, by, ch, "filled" if i == 0 else "subtle")
        if b is None:
            break
        bx = b[0] - int(8 * c.s)
    c.label("dialog", (x, y, x + w, y + h), title)


def _covered(box, over) -> bool:
    x0, y0, x1, y1 = box
    return not (x1 <= over[0] or x0 >= over[2] or y1 <= over[1] or y0 >= over[3])


# ------------------------------------------------------------------ a whole screen
def render_ui(r: random.Random, fonts, W: int = 640, H: int = 384, scale: float | None = None):
    """(RGB uint8 array H x W x 3, labelled items)."""
    t = theme(r)
    c = Canvas(r, fonts, W, H, t, scale if scale is not None else r.choice([0.8, 0.9, 1.0, 1.0, 1.1, 1.25, 1.4, 1.6]))
    top = 0
    if r.random() < 0.55:                                    # title bar with the window buttons
        th = int(r.uniform(26, 34) * c.s)
        c.d.rectangle((0, 0, W, th), fill=_mix(t["bg"], t["fg"], r.uniform(0.0, 0.08)))
        c.text(int(12 * c.s), (th - int(12 * c.s)) // 2, r.choice(APP_TITLES), c.font(11), t["fg"])
        bw = int(th * 1.5)
        for k, name in enumerate(["close", "maximize", "minimize"]):
            x = W - (k + 1) * bw
            isz = int(th * 0.42)
            b = icon(c, name, x + (bw - isz) // 2, (th - isz) // 2, isz, t["fg"])
            c.take((x, 0, x + bw, th))
        c.take((0, 0, W, th))
        top = th
    left = 0
    if r.random() < 0.4:                                     # sidebar of tabs/links with icons
        sw = int(r.uniform(110, 190) * c.s)
        c.d.rectangle((0, top, sw, H), fill=t["panel"])
        y = top + int(10 * c.s)
        if r.random() < 0.5:
            isz = int(16 * c.s)
            icon(c, r.choice(["menu", "back"]), int(10 * c.s), y, isz, t["fg"])
            y += isz + int(12 * c.s)
        f = c.font(r.choice([11, 12, 13]))
        for n in r.sample(TABS, r.randint(3, 8)):
            _, _, tw, th2 = c.text_size(n, f)
            rowh = th2 + int(16 * c.s)
            if y + rowh > H:
                break
            b = (int(6 * c.s), y, sw - int(6 * c.s), y + rowh)
            if r.random() < 0.2:
                c.rect(b, fill=_mix(t["panel"], t["accent"], 0.25), radius=min(6, t["radius"]))
            c.text(b[0] + int(10 * c.s), y + (rowh - th2) // 2, n, f, t["fg"])
            c.label("tab", b, n)
            y += rowh
        c.take((0, top, sw, H))
        left = sw
    # cards behind some content
    for _ in range(r.randint(0, 2)):
        x0, y0 = r.randint(left, W - 60), r.randint(top, H - 40)
        c.rect((x0, y0, min(W - 4, x0 + r.randint(120, 360)), min(H - 4, y0 + r.randint(60, 200))), fill=t["panel"],
               outline=t["border"] if r.random() < 0.5 else None, radius=min(12, t["radius"]))
    y = top + int(r.uniform(8, 18) * c.s)
    if r.random() < 0.4:                                     # a toolbar with icons and a search box
        x = left + int(10 * c.s)
        isz = int(r.uniform(14, 20) * c.s)
        for name in r.sample(ICONS[3:], r.randint(1, 4)):
            if c.free((x, y, x + isz, y + isz)):
                if r.random() < 0.3:
                    c.rect((x - 4, y - 4, x + isz + 4, y + isz + 4), fill=_mix(t["bg"], t["fg"], 0.1))
                icon(c, name, x, y, isz, t["fg"])
                c.take((x - 4, y - 4, x + isz + 4, y + isz + 4))
            x += isz + int(r.uniform(12, 24) * c.s)
        if r.random() < 0.5:
            text_input(c, x + 10, y - 4, int(r.uniform(140, 260) * c.s))
        y += isz + int(16 * c.s)
    if r.random() < 0.35:
        tabs(c, left + int(10 * c.s), y)
        y += int(44 * c.s)
    if r.random() < 0.25:
        alert(c, left + int(12 * c.s), y, width=int((W - left) * r.uniform(0.5, 0.95)))
        y += int(44 * c.s)
    # rows of widgets, left to right
    names, weights = zip(*WIDGETS)
    while y < H - 14:
        x = left + int(r.uniform(8, 30) * c.s)
        row_h = 0
        for _ in range(r.randint(1, 4)):
            fn = r.choices(names, weights)[0]
            b = fn(c, x, y)
            if b is None:
                b2 = None
                for _try in range(2):
                    b2 = fn(c, x + r.randint(0, 40), y + r.randint(0, 6))
                    if b2:
                        break
                b = b2
            if b is None:
                continue
            if fn is text_input and r.random() < 0.2:
                alert(c, b[0], b[3] + 3, inline=True)
            row_h = max(row_h, b[3] - y)
            x = b[2] + int(r.uniform(10, 40) * c.s)
            if x > W - 40:
                break
        y += max(row_h, int(14 * c.s)) + int(r.uniform(8, 22) * c.s)
    k = r.random()
    if k < 0.15:
        menu(c, r.randint(left, W - 120), r.randint(top, H - 100))
    elif k < 0.3:
        dialog(c)
    img = c.img
    if r.random() < 0.2:
        img = img.filter(ImageFilter.GaussianBlur(r.uniform(0.2, 0.7)))
    if r.random() < 0.3:
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=r.randint(45, 92))
        img = Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
    if r.random() < 0.05:
        img = img.convert("L").convert("RGB")
    return np.asarray(img, dtype=np.uint8), c.items


def split_fonts(paths: list[str], split: str) -> list[str]:
    """Every fifth font is kept for the test screens."""
    test = [p for i, p in enumerate(paths) if i % 5 == 4]
    train = [p for i, p in enumerate(paths) if i % 5 != 4]
    return (test or paths) if split == "test" else (train or paths)
