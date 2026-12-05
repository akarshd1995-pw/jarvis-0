"""What's on the window, and which thing you mean.

look(): the UI element detector's boxes (buttons, boxes, tabs, errors, icons...) get their words from our OCR; text
that isn't inside any element stays as plain text. Without a trained detector, every line of text is a candidate on
its own (that already covers "click Submit" in most apps).
find(): the element you named: by its words (allowing OCR slips), the kind you said ("the search box", "the close
button"), which one ("the second Download button"), preferring what's in front (a dialog over the window behind it).
"""
from __future__ import annotations

import difflib
import re
from dataclasses import dataclass, field

CLICKABLE = {"button", "input", "checkbox", "toggle", "link", "tab", "dropdown", "menu_item"} | \
    {f"icon_{n}" for n in ("close", "minimize", "maximize", "search", "menu", "back", "more", "settings", "plus",
                           "refresh")}

# words in a target that say what kind of thing it is
KIND_WORDS = [
    (r"\b(?:text ?box|text field|input(?: box| field)?|field|box|bar)\b", "input"),
    (r"\b(?:check ?box|tick ?box|radio(?: button)?|option)\b", "checkbox"),
    (r"\b(?:toggle|switch)\b", "toggle"),
    (r"\blink\b", "link"),
    (r"\btab\b", "tab"),
    (r"\b(?:drop ?-?down|select box|combo ?box|picker)\b", "dropdown"),
    (r"\b(?:menu item|menu option)\b", "menu_item"),
    (r"\b(?:button|btn)\b", "button"),
    (r"\b(?:error|warning|alert|message|notification|banner)\b", "alert"),
    (r"\b(?:dialog|popup|pop-up|pop up|window)\b", "dialog"),
]
ICON_WORDS = [
    (r"^(?:x|cross|close(?: button| icon| window)?|the x)$", "icon_close"),
    (r"^(?:minimi[sz]e(?: button| icon)?)$", "icon_minimize"),
    (r"^(?:maximi[sz]e(?: button| icon)?|restore(?: button)?)$", "icon_maximize"),
    (r"^(?:search icon|magnifier|magnifying glass|search button)$", "icon_search"),
    (r"^(?:hamburger(?: menu| icon)?|menu(?: button| icon)?|three lines|main menu)$", "icon_menu"),
    (r"^(?:back(?: arrow| button| icon)?|arrow back|go back)$", "icon_back"),
    (r"^(?:three dots|dots|more(?: options| button| icon)?|kebab(?: menu)?|overflow(?: menu)?|\.\.\.)$", "icon_more"),
    (r"^(?:gear(?: icon)?|cog(?: icon)?|settings icon|settings gear)$", "icon_settings"),
    (r"^(?:plus(?: button| icon| sign)?|\+|add button|new button)$", "icon_plus"),
    (r"^(?:refresh(?: button| icon)?|reload(?: button| icon)?)$", "icon_refresh"),
]
ICON_FALLBACK = {"settings": "icon_settings", "close": "icon_close", "search": "icon_search", "menu": "icon_menu",
                 "back": "icon_back", "more": "icon_more", "refresh": "icon_refresh", "add": "icon_plus",
                 "new": "icon_plus", "minimize": "icon_minimize", "maximize": "icon_maximize"}
ERROR_RE = re.compile(r"\b(?:error|errors|failed|failure|fail|exception|traceback|denied|cannot|can't|couldn't|unable|"
                      r"invalid|incorrect|not found|wrong|warning|fatal|refused|timed out|expired|declined|required|"
                      r"problem|crash(?:ed)?|0x[0-9a-f]{4,})\b", re.I)
_FILLER = re.compile(r"\b(?:the|a|an|on|that|this|it|please|labelled|labeled|called|named|saying|which says|that says|"
                     r"marked|option|on screen|on the screen|here|there|in the window)\b", re.I)


@dataclass
class Element:
    kind: str                         # button, input, ..., icon_close, dialog, alert, or text (a line of words)
    box: tuple                        # (x0, y0, x1, y1) in screen pixels
    text: str = ""
    score: float = 1.0
    source: str = "ocr"               # ocr | detector
    label: str = ""                   # a box's caption (the word above or left of it)
    in_dialog: bool = False
    parts: list = field(default_factory=list)     # the text lines inside (for where to click)

    @property
    def center(self) -> tuple[int, int]:
        return int((self.box[0] + self.box[2]) / 2), int((self.box[1] + self.box[3]) / 2)

    def click_point(self) -> tuple[int, int]:
        """Where a person would click: the middle, except a checkbox or switch, whose control sits beside the words."""
        x0, y0, x1, y1 = self.box
        cy = int((y0 + y1) / 2)
        if self.kind in ("checkbox", "toggle") and self.parts:
            tx0 = min(b[0] for b, _ in self.parts)
            tx1 = max(b[2] for b, _ in self.parts)
            h = max(4, y1 - y0)
            if tx0 - x0 > x1 - tx1:                    # control on the left
                return int(x0 + min(h, tx0 - x0) / 2), cy
            return int(x1 - min(h, x1 - tx1) / 2), cy
        return self.center


@dataclass
class View:
    title: str
    app: str
    rect: tuple                       # the window on screen
    elements: list[Element]
    lines: list[tuple[tuple, str]]    # every line of text, reading order

    def text(self, limit: int = 4000) -> str:
        return "\n".join(t for _, t in self.lines)[:limit]


def _inside(box, outer, slack: int = 3) -> bool:
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    return outer[0] - slack <= cx <= outer[2] + slack and outer[1] - slack <= cy <= outer[3] + slack


def reading_order(lines):
    return sorted(lines, key=lambda l: (round(((l[0][1] + l[0][3]) / 2) / 12), l[0][0]))


def understand(lines: list[tuple[tuple, str]], detections: list[tuple[str, float, tuple]] | None,
               offset: tuple[int, int] = (0, 0), title: str = "", app: str = "", rect: tuple = (0, 0, 0, 0)) -> View:
    """OCR lines + detector boxes (window pixels) -> elements in screen pixels."""
    ox, oy = offset
    shift = lambda b: (b[0] + ox, b[1] + oy, b[2] + ox, b[3] + oy)       # noqa: E731
    lines = reading_order([(tuple(int(v) for v in shift(b)), t.strip()) for b, t in lines if t.strip()])
    els: list[Element] = []
    used: set[int] = set()
    dets = [(c, s, shift(b)) for c, s, b in (detections or [])]
    dialogs = [b for c, _, b in dets if c == "dialog"]
    for c, s, b in sorted(dets, key=lambda d: (d[0] == "dialog", (d[2][2] - d[2][0]) * (d[2][3] - d[2][1]))):
        inner = [(i, l) for i, l in enumerate(lines) if _inside(l[0], b) and (c in ("dialog", "alert") or i not in used)]
        if c not in ("dialog", "alert"):
            used.update(i for i, _ in inner)
        text = " ".join(t for _, (_, t) in inner)
        if c.startswith("icon_"):
            text = c[5:]
        el = Element(c, b, text, s, "detector", parts=[l for _, l in inner])
        if c == "dialog" and inner:
            el.text = inner[0][1][1]                                   # its title
        if c == "input":
            el.label = _caption(b, lines)
        els.append(el)
    for i, (b, t) in enumerate(lines):
        if i not in used:
            els.append(Element("text", b, t, 0.5, "ocr", parts=[(b, t)]))
    for el in els:
        el.in_dialog = el.kind != "dialog" and any(_inside(el.box, d, 0) for d in dialogs)
    return View(title, app, rect, els, lines)


def _caption(box, lines) -> str:
    """The words just above a box or just left of it on the same row."""
    best, dist = "", 1e9
    h = box[3] - box[1]
    for b, t in lines:
        above = b[3] <= box[1] + 2 and box[1] - b[3] < 1.6 * h and b[0] < box[2] and b[2] > box[0] - 10
        left = b[2] <= box[0] + 2 and abs((b[1] + b[3]) / 2 - (box[1] + box[3]) / 2) < h / 2 and box[0] - b[2] < 200
        if above or left:
            d = (box[1] - b[3]) if above else (box[0] - b[2]) / 4
            if d < dist:
                best, dist = t, d
    return best


# ------------------------------------------------------------------ finding what you mean
def norm(s: str) -> str:
    s = s.lower().replace("’", "'")
    s = re.sub(r"[^\w\s'+.]", " ", s)
    return " ".join(s.split()).strip(" .")


def kind_of(target: str) -> tuple[str, str | None]:
    """("search", "input") from "the search box"; ("", "icon_close") from "the X"."""
    t = norm(target)
    t = _FILLER.sub(" ", t)
    t = " ".join(t.split())
    for pat, icon in ICON_WORDS:
        if re.match(pat, t):
            return "", icon
    for pat, kind in KIND_WORDS:
        m = re.search(pat, t)
        if m:
            rest = " ".join((t[:m.start()] + " " + t[m.end():]).split())
            return rest, kind
    return t, None


def similarity(want: str, text: str) -> float:
    """1.0 exact; high when your words are the start of or inside the element's words; OCR slips are forgiven."""
    a, b = norm(want), norm(text)
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    aw, bw = a.split(), b.split()
    if " ".join(bw[:len(aw)]) == a:
        return 0.93 - 0.02 * min(5, len(bw) - len(aw))
    if f" {a} " in f" {b} ":
        return 0.86 - 0.015 * min(10, len(bw) - len(aw))
    r = difflib.SequenceMatcher(None, a, b).ratio()
    if len(bw) > len(aw) + 1:                                  # compare with the same number of words too
        r = max(r, max(difflib.SequenceMatcher(None, a, " ".join(bw[i:i + len(aw)])).ratio()
                       for i in range(len(bw) - len(aw) + 1)) - 0.08)
    return r * 0.9


def find(view: View, target: str, kind: str | None = None, n: int | None = None) -> tuple[list[Element], list[Element]]:
    """(best matches, in reading order; close but not good enough ones, for "did you mean"). More than one best
    match and no n means "which one?"."""
    words, said_kind = kind_of(target or "")
    kind = kind or said_kind
    if kind and kind.startswith("icon_") and not words:
        hits = [e for e in view.elements if e.kind == kind]
        if not hits:                                           # no icon found: a button with that word will do
            word = kind[5:].replace("plus", "add")
            words, kind = word, None
        else:
            return _pick(hits, n), []
    if kind == "alert" and not words:
        hits = [e for e in view.elements if e.kind == "alert"] or \
               [e for e in view.elements if e.kind == "text" and ERROR_RE.search(e.text)]
        return _pick(hits, n), []
    dialog_up = any(e.kind == "dialog" for e in view.elements)
    scored = []
    for e in view.elements:
        if e.kind == "dialog":
            continue
        cands = [e.text, e.label] if e.kind == "input" else [e.text]
        sim = max(similarity(words, c) for c in cands if c) if any(cands) else 0.0
        if words == "" and kind:                               # "the search box" with nothing else said
            sim = 0.8 if e.kind == kind else 0.0
        if sim < 0.55:
            continue
        s = sim
        if kind:
            s += 0.15 if e.kind == kind or (kind == "button" and e.kind in ("menu_item", "link", "tab")) else -0.25
            if kind == "input" and e.kind == "text":
                s -= 0.2
        elif e.kind in CLICKABLE:
            s += 0.05
        if dialog_up:
            s += 0.1 if e.in_dialog else -0.15
        scored.append((s, e))
    if not scored:
        return [], []
    scored.sort(key=lambda x: -x[0])
    top = scored[0][0]
    if top < 0.72:
        return [], [e for _, e in scored[:3]]
    best = [e for s, e in scored if s >= top - 0.06 and s >= 0.72]
    best = _dedupe(best)
    return _pick(best, n), [e for s, e in scored if s < top - 0.06][:3]


def _dedupe(els: list[Element]) -> list[Element]:
    out: list[Element] = []
    for e in sorted(els, key=lambda e: e.source != "detector"):
        if not any(_inside(e.box, o.box, 2) or _inside(o.box, e.box, 2) for o in out):
            out.append(e)
    return out


def _pick(els: list[Element], n: int | None) -> list[Element]:
    els = sorted(els, key=lambda e: (round(e.center[1] / 12), e.center[0]))
    if n is None:
        return els
    if n == 0:                                                  # "the last one"
        return els[-1:]
    return els[n - 1:n] if 0 < n <= len(els) else []


def error_text(view: View) -> str:
    """The error on screen: the detector's alert boxes, else lines that read like an error plus the lines that
    continue it (a traceback, a dialog's message)."""
    alerts = [e for e in view.elements if e.kind == "alert"]
    if alerts:
        alerts.sort(key=lambda e: (not e.in_dialog, e.box[1]))
        return "\n".join(dict.fromkeys(e.text for e in alerts if e.text))
    lines = view.lines
    for i, (b, t) in enumerate(lines):
        if ERROR_RE.search(t):
            out, last = [t], b
            for b2, t2 in lines[i + 1:i + 14]:
                h = max(6, last[3] - last[1])
                if 0 <= b2[1] - last[3] < 1.2 * h and abs(b2[0] - b[0]) < 6 * h:
                    out.append(t2)
                    last = b2
                else:
                    break
            return "\n".join(out)
    return ""


def where(el: Element, view: View) -> str:
    """"top right", "bottom left", "middle" of the window."""
    x0, y0, x1, y1 = view.rect
    if x1 <= x0 or y1 <= y0:
        return ""
    cx, cy = el.center
    fx, fy = (cx - x0) / (x1 - x0), (cy - y0) / (y1 - y0)
    v = "top" if fy < 0.33 else "bottom" if fy > 0.67 else ""
    h = "left" if fx < 0.33 else "right" if fx > 0.67 else ""
    return f"{v} {h}".strip() or "middle"
