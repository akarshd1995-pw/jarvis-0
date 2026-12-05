"""Jarvis action DSL.

A program is a sequence of calls separated by ';':

    move_files(src=Downloads, ext=pdf, older_than=30d, dest=Archive) ; remind(text="check archive", at=18:00)

This is the target language the intent model learns to emit. Keeping it tiny,
typed and canonical (args sorted) makes it easy to learn and safe to execute.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

# ---------------------------------------------------------------- value types

@dataclass(frozen=True)
class Duration:
    amount: int
    unit: str  # m h d w

    def seconds(self) -> int:
        return self.amount * {"m": 60, "h": 3600, "d": 86400, "w": 604800}[self.unit]

    def __str__(self) -> str:
        return f"{self.amount}{self.unit}"


@dataclass(frozen=True)
class ClockTime:
    hour: int
    minute: int

    def __str__(self) -> str:
        return f"{self.hour:02d}:{self.minute:02d}"


@dataclass(frozen=True)
class Ident:
    name: str

    def __str__(self) -> str:
        return self.name


Value = str | int | Duration | ClockTime | Ident

# ---------------------------------------------------------------- schema
# arg -> type; types: str, int, dur, time, ident, ident|str, str|ref
# Phase 38 references, filled in by Jarvis from what's on screen (jarvis/context.py):
#   this  - the files selected in File Explorer, else the last results, else what you copied;
#           as text ("google this"): the text or link you copied
#   here  - the folder open in File Explorer (src/dest of file actions)
REFS = ("this", "here")
TEXT_REFS = ("this",)
SCHEMA: dict[str, dict] = {
    "open_app":      {"args": {"name": "ident|str"}, "required": ["name"]},
    "open_url":      {"args": {"url": "str|ref"}, "required": ["url"]},
    "open_folder":   {"args": {"path": "ident|str"}, "required": ["path"]},
    "list_files":    {"args": {"src": "ident|str", "ext": "ident", "older_than": "dur",
                               "newer_than": "dur", "name_contains": "str"}, "required": ["src"]},
    "move_files":    {"args": {"src": "ident|str", "dest": "ident|str", "new_folder": "str", "ext": "ident",
                               "older_than": "dur", "newer_than": "dur", "name_contains": "str"},
                      "required": ["src"], "one_of": [["dest", "new_folder"]]},   # new_folder: made inside src
    "copy_files":    {"args": {"src": "ident|str", "dest": "ident|str", "new_folder": "str", "ext": "ident",
                               "older_than": "dur", "newer_than": "dur", "name_contains": "str"},
                      "required": ["src"], "one_of": [["dest", "new_folder"]]},   # new_folder: made inside src
    "delete_files":  {"args": {"src": "ident|str", "ext": "ident", "older_than": "dur",
                               "newer_than": "dur", "name_contains": "str"}, "required": ["src"]},
    "remind":        {"args": {"text": "str|ref", "at": "time", "after": "dur"}, "required": ["text"],
                      "one_of": [["at", "after"]]},
    "system":        {"args": {"action": "ident"}, "required": ["action"],
                      "enum": {"action": ["lock", "mute", "volume_up", "volume_down", "sleep_display"]}},
    "search_memory": {"args": {"query": "str|ref", "ext": "ident", "newer_than": "dur", "older_than": "dur",
                               "where": "ident"}, "required": [],                  # phase 7
                      "enum": {"where": ["files", "web", "screenshots"]}},
    "search_web":    {"args": {"query": "str|ref", "site": "ident"}, "required": ["query"],
                      "enum": {"site": ["google", "youtube", "amazon", "flipkart", "swiggy", "zomato", "github",
                                        "stackoverflow", "wikipedia", "spotify", "maps", "reddit", "linkedin"]}},
    "unsupported":   {"args": {"request": "str"}, "required": ["request"]},
    "play_media":    {"args": {"query": "str|ref", "site": "ident", "mode": "ident"}, "required": ["query"],
                      "enum": {"site": ["youtube", "spotify"],     # play, not just search
                               "mode": ["top", "latest", "playlist", "live", "channel"]}},
    # ---- phase 5: full system control
    "window":        {"args": {"action": "ident", "app": "ident|str"}, "required": ["action"],
                      "enum": {"action": ["snap_left", "snap_right", "maximize", "minimize", "restore", "close",
                                          "minimize_all"]}},
    "desktop":       {"args": {"action": "ident"}, "required": ["action"],
                      "enum": {"action": ["new", "next", "previous", "close"]}},
    "media":         {"args": {"action": "ident"}, "required": ["action"],
                      "enum": {"action": ["play_pause", "next", "previous", "stop"]}},
    "brightness":    {"args": {"level": "int", "action": "ident"}, "required": [], "one_of": [["level", "action"]],
                      "enum": {"action": ["up", "down"]}},
    "set_volume":    {"args": {"level": "int"}, "required": ["level"]},
    "radio":         {"args": {"kind": "ident", "state": "ident"}, "required": ["kind", "state"],
                      "enum": {"kind": ["wifi", "bluetooth"], "state": ["on", "off"]}},
    "screenshot":    {"args": {"mode": "ident"}, "required": [], "enum": {"mode": ["full", "window", "region"]}},
    "screen_record": {"args": {"action": "ident"}, "required": ["action"], "enum": {"action": ["start", "stop"]}},
    "directions":    {"args": {"destination": "str|ref", "origin": "str", "mode": "ident"},   # routes / travel time
                      "required": ["destination"],
                      "enum": {"mode": ["driving", "two_wheeler", "walking", "transit", "bicycling"]}},
    "maintenance":   {"args": {"action": "ident"}, "required": ["action"],              # phase 29
                      "enum": {"action": ["health_check", "backup"]}},
    "briefing":      {"args": {"kind": "ident"}, "required": [],                         # morning / evening summary
                      "enum": {"kind": ["morning", "evening"]}},
    "mood":          {"args": {"kind": "ident", "music": "ident"}, "required": ["kind"],   # how the user feels
                      "enum": {"kind": ["low", "stressed", "tired", "bored", "angry", "lonely", "happy", "focus", "sleep"],
                               "music": ["yes", "no"]}},
    "training":      {"args": {"action": "ident"}, "required": ["action"],          # phase 23
                      "enum": {"action": ["pause", "resume", "status", "improve", "rollback", "review"]}},
    "power":         {"args": {"action": "ident", "after": "dur"}, "required": ["action"],
                      "enum": {"action": ["shutdown", "restart", "sleep", "sign_out", "cancel"]}},  # part of a command Jarvis can't do
    "undo":          {"args": {}, "required": []},
    "open_result":   {"args": {"n": "int"}, "required": ["n"]},
    "note":          {"args": {"text": "str|ref", "kind": "ident"}, "required": ["text"],        # phase 30
                      "enum": {"kind": ["note", "journal"]}},
    "find_notes":    {"args": {"query": "str|ref", "kind": "ident", "when": "ident"}, "required": [],
                      "enum": {"kind": ["note", "journal"], "when": ["today", "yesterday", "week", "month"]}},
    "delete_note":   {"args": {"query": "str"}, "required": ["query"]},
    "organize":      {"args": {"action": "ident", "src": "ident|str"}, "required": ["action"],          # phase 9
                      "enum": {"action": ["sort", "duplicates", "large", "learn"]}},
    "automate":      {"args": {"when": "str", "do": "str"}, "required": ["when", "do"]},                 # phase 12
    "ask_docs":      {"args": {"question": "str"}, "required": ["question"]},                            # phase 36
    "ui":            {"args": {"action": "ident", "target": "str", "text": "str", "kind": "ident", "n": "int",   # phase 13
                               "key": "ident"}, "required": ["action"],
                      "enum": {"action": ["click", "double_click", "right_click", "type", "press", "copy", "read", "find"],
                               "kind": ["button", "input", "checkbox", "toggle", "link", "tab", "dropdown", "menu_item",
                                        "alert", "text"],
                               "key": ["enter", "tab", "escape", "space", "backspace", "up", "down", "left", "right",
                                       "home", "end", "page_down", "page_up"]}},
    "automation":    {"args": {"action": "ident", "name": "str"}, "required": ["action"],
                      "enum": {"action": ["list", "pause", "resume", "delete", "run", "history"]}},
    "care":          {"args": {"action": "ident", "what": "ident", "name": "str"}, "required": ["action"],   # phase 37
                      "enum": {"action": ["disk", "cleanup", "empty_trash", "temps", "startup_list", "startup_off",
                                          "startup_on"], "what": ["temp", "installers", "duplicates", "downloads", "all"]}},
    "screen_time":   {"args": {"action": "ident", "app": "str", "minutes": "int"}, "required": ["action"],   # phase 34
                      "enum": {"action": ["report", "limit", "unlimit"]}},
    "breaks":        {"args": {"action": "ident", "kind": "ident", "minutes": "int"}, "required": ["action"],
                      "enum": {"action": ["on", "off", "snooze", "status"], "kind": ["eyes", "stretch", "all"]}},
    "vocab":         {"args": {"action": "ident", "word": "str", "means": "str"}, "required": ["action"],  # phase 43
                      "enum": {"action": ["teach", "forget", "list"]}},
    "task":          {"args": {"action": "ident", "text": "str|ref", "due": "str", "every": "ident",        # phase 33
                               "priority": "ident", "when": "ident"}, "required": ["action"],
                      "enum": {"action": ["add", "done", "list", "delete", "move"],
                               "every": ["daily", "weekdays", "weekly", "monthly"], "priority": ["high", "normal"],
                               "when": ["today", "week", "overdue", "all", "done"]}},
    "focus":         {"args": {"action": "ident", "minutes": "int", "mode": "ident", "block": "ident",   # phase 32
                               "quiet": "ident"}, "required": ["action"],
                      "enum": {"action": ["start", "stop", "status"], "mode": ["single", "pomodoro"],
                               "block": ["yes", "no"], "quiet": ["normal", "total"]}},
    "gaming":        {"args": {"action": "ident"}, "required": ["action"], "enum": {"action": ["on", "off"]}},
    "workspace":     {"args": {"action": "ident", "name": "str"}, "required": ["action"],          # phase 31
                      "enum": {"action": ["start", "save", "close", "list", "delete"]}},                     # phase 38: "open the second one"
    "unknown":       {"args": {}, "required": []},   # out-of-scope request: decline, never guess
}


class DSLError(ValueError):
    pass


@dataclass
class Call:
    action: str
    args: dict[str, Value] = field(default_factory=dict)

    def __str__(self) -> str:
        parts = [f"{k}={format_value(v)}" for k, v in sorted(self.args.items()) if not k.startswith("_")]
        return f"{self.action}({', '.join(parts)})"


@dataclass
class Program:
    calls: list[Call]

    def __str__(self) -> str:
        return " ; ".join(str(c) for c in self.calls)


def format_value(v: Value) -> str:
    if isinstance(v, str):
        return '"' + v.replace("\\", "\\\\").replace('"', '\\"') + '"'
    return str(v)

# ---------------------------------------------------------------- lexer

_TOKEN_RE = re.compile(r"""
    (?P<WS>\s+)
  | (?P<STRING>"(?:[^"\\]|\\.)*")
  | (?P<TIME>\d{1,2}:\d{2})
  | (?P<DUR>\d+[mhdw])(?![A-Za-z0-9_])
  | (?P<NUM>\d+)(?![A-Za-z_])
  | (?P<IDENT>[A-Za-z_][A-Za-z0-9_.\-]*|\d+[A-Za-z_][A-Za-z0-9_.\-]*)
  | (?P<PUNCT>[(),=;])
""", re.VERBOSE)


def _lex(src: str) -> list[tuple[str, str]]:
    pos, out = 0, []
    while pos < len(src):
        m = _TOKEN_RE.match(src, pos)
        if not m:
            raise DSLError(f"unexpected character {src[pos]!r} at {pos}")
        kind = m.lastgroup
        if kind != "WS":
            out.append((kind, m.group()))
        pos = m.end()
    return out

# ---------------------------------------------------------------- parser

class _Parser:
    def __init__(self, toks):
        self.toks, self.i = toks, 0

    def peek(self):
        return self.toks[self.i] if self.i < len(self.toks) else ("EOF", "")

    def take(self, kind=None, text=None):
        tok = self.peek()
        if (kind and tok[0] != kind) or (text and tok[1] != text):
            raise DSLError(f"expected {text or kind}, got {tok[1] or 'end of input'!r}")
        self.i += 1
        return tok

    def program(self) -> Program:
        calls = [self.call()]
        while self.peek() == ("PUNCT", ";"):
            self.take()
            calls.append(self.call())
        if self.peek()[0] != "EOF":
            raise DSLError(f"trailing input at {self.peek()[1]!r}")
        return Program(calls)

    def call(self) -> Call:
        name = self.take("IDENT")[1]
        self.take("PUNCT", "(")
        args: dict[str, Value] = {}
        if self.peek() != ("PUNCT", ")"):
            while True:
                key = self.take("IDENT")[1]
                self.take("PUNCT", "=")
                if key in args:
                    raise DSLError(f"duplicate argument {key!r}")
                args[key] = self.value()
                if self.peek() == ("PUNCT", ","):
                    self.take()
                    continue
                break
        self.take("PUNCT", ")")
        return Call(name, args)

    def value(self) -> Value:
        kind, text = self.take()
        if kind == "STRING":
            return re.sub(r"\\(.)", r"\1", text[1:-1])
        if kind == "TIME":
            h, m = map(int, text.split(":"))
            if not (0 <= h < 24 and 0 <= m < 60):
                raise DSLError(f"invalid time {text}")
            return ClockTime(h, m)
        if kind == "DUR":
            return Duration(int(text[:-1]), text[-1])
        if kind == "NUM":
            return int(text)
        if kind == "IDENT":
            return Ident(text)
        raise DSLError(f"unexpected token {text!r}")


_TYPE_CHECK = {
    "str": lambda v: isinstance(v, str),
    "int": lambda v: isinstance(v, int),
    "dur": lambda v: isinstance(v, Duration),
    "time": lambda v: isinstance(v, ClockTime),
    "ident": lambda v: isinstance(v, Ident),
    "ident|str": lambda v: isinstance(v, (Ident, str)),
    "str|ref": lambda v: isinstance(v, str) or (isinstance(v, Ident) and v.name in TEXT_REFS),
}


def validate(prog: Program) -> Program:
    for call in prog.calls:
        spec = SCHEMA.get(call.action)
        if spec is None:
            raise DSLError(f"unknown action {call.action!r}")
        for k, v in call.args.items():
            t = spec["args"].get(k)
            if t is None:
                raise DSLError(f"{call.action}: unknown argument {k!r}")
            if not _TYPE_CHECK[t](v):
                raise DSLError(f"{call.action}: argument {k!r} must be {t}")
        for k in spec["required"]:
            if k not in call.args:
                raise DSLError(f"{call.action}: missing argument {k!r}")
        for group in spec.get("one_of", []):
            if sum(k in call.args for k in group) != 1:
                raise DSLError(f"{call.action}: exactly one of {group} required")
        for k, allowed in spec.get("enum", {}).items():
            if k in call.args and str(call.args[k]) not in allowed:
                raise DSLError(f"{call.action}: {k} must be one of {allowed}")
    return prog


def parse(src: str) -> Program:
    """Parse and validate a DSL program. Raises DSLError on any problem."""
    return validate(_Parser(_lex(src)).program())


def canonical(src: str) -> str:
    """Round-trip to the canonical form (sorted args, normalized spacing)."""
    return str(parse(src))


# ---------------------------------------------------------------- prefix checking (constrained decoding)
# viable_prefix(s) is True iff s can still be extended into a valid program. The decoder uses it to
# discard impossible tokens during beam search, so the model can only ever emit well-formed commands.

_PARTIAL_STRING = re.compile(r'"(?:[^"\\]|\\.)*\\?\Z')
_PARTIAL_TIME = re.compile(r"\d{1,2}:\d?\Z")


def _lex_prefix(src: str):
    """Lex a prefix. Returns list of (kind, text, open) or None if invalid. 'open' = may still grow."""
    pos, out = 0, []
    while pos < len(src):
        rest = src[pos:]
        if _PARTIAL_TIME.match(rest):          # "17:" / "17:3" -> an unfinished time
            out.append(("TIME", rest, True))
            return out
        m = _TOKEN_RE.match(src, pos)
        if m and m.end() == len(src) and m.lastgroup in ("IDENT", "NUM", "DUR", "TIME"):
            # last token touches the end: it might still be extended ("mov" -> "move_files", "3" -> "30d")
            out.append((m.lastgroup, m.group(), True))
            return out
        if m:
            if m.lastgroup != "WS":
                out.append((m.lastgroup, m.group(), False))
            pos = m.end()
            continue
        if _PARTIAL_STRING.match(rest):
            out.append(("STRING", rest, True))
            return out
        if _PARTIAL_TIME.match(rest):
            out.append(("TIME", rest, True))
            return out
        return None
    return out


def _value_ok(arg_type: str, enum: list[str] | None, kind: str, text: str, is_open: bool) -> bool:
    allowed = set(arg_type.split("|"))
    if kind == "STRING":
        return "str" in allowed
    if kind == "TIME":
        return "time" in allowed
    if kind == "DUR":
        return "dur" in allowed or (is_open and "ident" in allowed)
    if kind == "NUM":
        if is_open:
            return bool(allowed & {"int", "dur", "time", "ident"})
        return "int" in allowed
    if kind == "IDENT":
        if "ref" in allowed and "ident" not in allowed:
            return any(r.startswith(text) for r in TEXT_REFS) if is_open else text in TEXT_REFS
        if "ident" not in allowed:
            return False
        if enum:
            return any(e.startswith(text) for e in enum) if is_open else text in enum
        return True
    return False


def viable_prefix(src: str) -> bool:
    toks = _lex_prefix(src)
    if toks is None:
        return False
    state, action, key, used = "action", None, None, set()
    for i, (kind, text, is_open) in enumerate(toks):
        if state == "action":
            if kind != "IDENT":
                return False
            if is_open:
                return any(a.startswith(text) for a in SCHEMA)
            if text not in SCHEMA:
                return False
            action, used, state = text, set(), "lparen"
        elif state == "lparen":
            if (kind, text) != ("PUNCT", "("):
                return False
            state = "key_or_rparen"
        elif state in ("key_or_rparen", "key"):
            spec = SCHEMA[action]
            if state == "key_or_rparen" and (kind, text) == ("PUNCT", ")"):
                if not _call_complete(action, used):
                    return False
                state = "sep"
                continue
            if kind != "IDENT":
                return False
            free = [k for k in spec["args"] if k not in used]
            if is_open:
                return any(k.startswith(text) for k in free)
            if text not in free:
                return False
            for group in spec.get("one_of", []):
                if text in group and any(g in used for g in group):
                    return False
            key, state = text, "eq"
        elif state == "eq":
            if (kind, text) != ("PUNCT", "="):
                return False
            state = "value"
        elif state == "value":
            spec = SCHEMA[action]
            if not _value_ok(spec["args"][key], spec.get("enum", {}).get(key), kind, text, is_open):
                return False
            if is_open:
                return True
            used.add(key)
            state = "comma_or_rparen"
        elif state == "comma_or_rparen":
            if (kind, text) == ("PUNCT", ","):
                state = "key"
            elif (kind, text) == ("PUNCT", ")"):
                if not _call_complete(action, used):
                    return False
                state = "sep"
            else:
                return False
        elif state == "sep":
            if (kind, text) != ("PUNCT", ";"):
                return False
            state = "action"
    return True


def _call_complete(action: str, used: set[str]) -> bool:
    spec = SCHEMA[action]
    if any(k not in used for k in spec["required"]):
        return False
    return all(sum(k in used for k in g) == 1 for g in spec.get("one_of", []))


def is_complete(src: str) -> bool:
    try:
        parse(src)
        return True
    except DSLError:
        return False
