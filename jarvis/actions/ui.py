"""Phase 13: act on what's on screen, one step at a time.

    ui(action=click, target="Submit")                  "click Submit", "press the Save button"
    ui(action=click, target="Download", n=2)           "click the second Download button"
    ui(action=type, text="lofi beats", target="search") "type lofi beats in the search box"
    ui(action=press, key=enter)                        "press enter"
    ui(action=copy, target="error")                    "copy the error on screen"
    ui(action=read)                                    "what's on my screen", "read the error"
    ui(action=find, target="Settings")                 "where is the settings button"

Every step looks again (the screen changed after the last click), finds the thing in the window you were in, shows
where it is, then acts. A click on something that sends, pays, deletes, removes, signs out or grants permission asks
first ("Click 'Delete account' in Chrome?"). Typing never presses Enter unless you say so.
"""
from __future__ import annotations

import re
import threading
import time
from pathlib import Path

from .base import ActionResult, Ctx

CHECKPOINTS = Path(__file__).resolve().parents[2] / "checkpoints"
DESKTOP = None                     # tests and the self-test put a FakeDesktop here
RISKY = re.compile(r"\b(?:delete|remove|uninstall|erase|format|reset|wipe|send|pay|buy|purchase|order|checkout|"
                   r"check out|confirm|transfer|publish|post|sign out|log ?out|discard|don'?t save|unsubscribe|"
                   r"deactivate|close account|empty|clear|overwrite|replace|revoke|allow|grant|install|update now|"
                   r"restart|shut ?down|leave|end call|withdraw|book now|place order)\b", re.I)
KIND_NAMES = {"button": "button", "input": "box", "checkbox": "checkbox", "toggle": "switch", "link": "link",
              "tab": "tab", "dropdown": "drop-down", "menu_item": "menu item", "alert": "message", "text": "",
              "dialog": "dialog"}
_LOCK = threading.Lock()
_OCR: dict = {}


def _desktop():
    if DESKTOP is not None:
        return DESKTOP
    from ..screen.desktop import Desktop
    return Desktop()


def _ocr():
    with _LOCK:
        if "ocr" not in _OCR:
            from ..memory.ocr import OCR
            _OCR["ocr"] = OCR.load(CHECKPOINTS)
        return _OCR["ocr"]


def look(desk):
    """Bring the window forward, take its picture, and work out what's on it."""
    import numpy as np
    from ..screen.see import understand
    w = desk.focus(desk.window())
    rgb = desk.capture(w.rect)
    if hasattr(desk, "lines"):                                   # a pretend window knows its own words
        lines, dets = desk.lines, desk.detections
    else:
        ocr = _ocr()
        if ocr is None:
            raise LookupError("no_eyes")
        lines = ocr.lines(np.asarray(rgb, np.float32).mean(axis=2) / 255.0)
        from ..screen.detector import get_detector
        det = get_detector(CHECKPOINTS)
        dets = det.detect(rgb) if det is not None else None
    return w, understand(lines, dets, offset=(w.rect[0], w.rect[1]), title=w.title, app=w.app, rect=w.rect)


def _name(el) -> str:
    kind = KIND_NAMES.get(el.kind, "button" if el.kind.startswith("icon_") else "")
    text = ((el.label or el.text) if el.kind == "input" else (el.text or el.label) or "").strip()
    if el.kind.startswith("icon_"):
        return f"the {el.kind[5:]} button"
    if len(text) > 40:
        text = text[:37].rsplit(" ", 1)[0] + "..."
    return f"{text} {kind}".strip() if kind and kind.lower() not in text.lower() else text


def _app(w) -> str:
    from ..persona.persona import app_name
    try:
        return app_name(w.app.rsplit(".", 1)[0]) if w.app else (w.title or "that window")
    except Exception:
        return w.title or "that window"


def ui(args: dict, ctx: Ctx, dry_run: bool) -> ActionResult:
    action = str(args.get("action", "click"))
    target = str(args.get("target", "") or "").strip()
    text = str(args.get("text", "") or "")
    kind = str(args["kind"]) if "kind" in args else None
    n = int(args["n"]) if "n" in args else None
    key = str(args.get("key", "") or "")
    base = {"op": action, "target": target, "text": text, "key": key, "n": n}
    if dry_run:
        return ActionResult(f"Will {action} {target or text or key}".strip(), kind="ui", data={**base, "dry": True})
    from ..screen import see
    from ..screen.desktop import NoWindow
    desk = _desktop()
    desk.aside(True)                     # the command bar steps aside; it shows the reply as a note when done
    try:
        w, view = look(desk)
    except NoWindow as e:
        return ActionResult(str(e), kind="ui", data={**base, "op": "no_window", "why": str(e)})
    except LookupError as e:
        if str(e) == "no_eyes":
            return ActionResult("OCR isn't trained", kind="ui", data={**base, "op": "no_eyes"})
        raise
    app = _app(w)
    base.update(app=app, title=w.title)
    if action == "press" and not target:
        desk.press(key)
        return ActionResult(f"pressed {key}", kind="ui", data={**base, "op": "pressed"})
    if action == "type" and not target:
        desk.type(text)
        return ActionResult(f"typed {len(text)} characters", kind="ui", data={**base, "op": "typed", "into": ""})
    if action == "read":
        if target and see.kind_of(target)[1] in ("alert", "dialog"):
            said = see.error_text(view)
            if not said:
                return ActionResult("no error on screen", kind="ui", data={**base, "op": "no_error"})
        else:
            said = view.text(1500)
        return ActionResult(said[:200], kind="ui", data={**base, "op": "read", "said": said,
                                                         "lines": len(said.splitlines())})
    if action == "copy":
        words, k = see.kind_of(target) if target else ("", None)
        if not target or words in ("all", "everything", "all the text", "text", "screen", "the text"):
            said, what = view.text(20000), "text"
        elif k == "alert" and not words:
            said, what = see.error_text(view), "error"
            if not said:
                return ActionResult("no error on screen", kind="ui", data={**base, "op": "no_error"})
        else:
            hits, _ = see.find(view, target, kind, n)
            if not hits:
                return ActionResult(f"can't see {target}", kind="ui", data={**base, "op": "not_found", "close": []})
            said, what = "\n".join(h.text for h in hits[:1]), "text"
        if not said:
            return ActionResult("nothing to copy", kind="ui", data={**base, "op": "nothing"})
        desk.copy(said)
        return ActionResult(f"copied {len(said)} characters", kind="ui",
                            data={**base, "op": "copied", "what": what, "said": said, "chars": len(said)})
    # click / double_click / right_click / type into / press in / find: one element
    hits, close = see.find(view, target, kind or ("input" if action == "type" else None), n)
    if not hits:
        return ActionResult(f"can't see {target}", kind="ui",
                            data={**base, "op": "not_found", "close": [_name(c) for c in close if c.text]})
    if len(hits) > 1 and n is None:
        return ActionResult(f"{len(hits)} matches for {target}", kind="ui",
                            data={**base, "op": "ambiguous", "count": len(hits), "name": _name(hits[0])})
    el = hits[0]
    name = _name(el)
    base.update(name=name, where=see.where(el, view), kind=el.kind)
    desk.highlight(el.box)
    if action == "find":
        return ActionResult(f"{name} is at the {base['where']}", kind="ui", data={**base, "op": "found"})
    context = " ".join(e.text for e in view.elements if e.kind == "dialog" and el.in_dialog)
    risky = action in ("click", "double_click") and (RISKY.search(el.text or "") or
                                                      (el.in_dialog and RISKY.search(context) and
                                                       re.match(r"^(?:yes|ok|okay|continue|proceed)\b", el.text or "", re.I)))
    if (risky or getattr(ctx.config, "ui_ask_every_click", False)) and action != "type":
        ask = getattr(ctx, "ask", None)
        desk.aside(False)
        ok = bool(ask and ask(f'Click "{name}" in {app}?'))
        if not ok:
            return ActionResult(f"didn't click {name}", kind="ui", data={**base, "op": "declined"})
        desk.aside(True)
        w = desk.focus(w)
    x, y = el.click_point()
    if action == "right_click":
        desk.click(x, y, "right")
    else:
        desk.click(x, y, "left", double=action == "double_click")
    if action == "type":
        time.sleep(0.1)
        desk.type(text)
        if key:
            desk.press(key)
        return ActionResult(f"typed into {name}", kind="ui", data={**base, "op": "typed", "into": name})
    if action == "press" and key:
        desk.press(key)
    desk.settle(w.rect)
    return ActionResult(f"clicked {name}", kind="ui", data={**base, "op": "clicked"})
