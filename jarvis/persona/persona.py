"""Persona layer: turns structured action results into in-character replies.

Deterministic templates (not a generative model) on purpose: replies must be factually exact
(counts, folders, what was skipped) and safe. Free-form conversation comes later with Jarvis-LM (phase 27).
"""
from __future__ import annotations

import time

import datetime as dt
import random
import re
from dataclasses import dataclass

from ..actions.base import ActionResult
from ..safety import SafetyError
from .templates import (ACTION_PHRASES, ADDRESS_RATE, OP_VERBS, SITE_NAMES, SYSTEM_PHRASES, T, TONES)

_WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve"]
_NOUN_EXT = {"pdf": "PDF", "exe": "installer", "msi": "installer", "apk": "APK", "iso": "ISO image",
             "video": "video", "image": "image", "audio": "audio file", "document": "document", "archive": "archive",
             "installer": "installer", "code": "code file"}
_UNITS = {"m": "minute", "h": "hour", "d": "day", "w": "week"}
APP_DISPLAY = {"vscode": "VS Code", "explorer": "File Explorer", "terminal": "Terminal", "chrome": "Chrome",
               "edge": "Edge", "notepad": "Notepad", "spotify": "Spotify", "calculator": "Calculator",
               "settings": "Settings"}


def app_name(v: str) -> str:
    return APP_DISPLAY.get(str(v).lower(), str(v))


def _cap(s: str) -> str:
    return s[:1].upper() + s[1:] if s else s


def humanize_duration(d: str | None) -> str:
    if not d:
        return ""
    n, u = int(d[:-1]), d[-1]
    if u == "d" and n % 30 == 0 and n >= 30:
        n, word = n // 30, "month"
    else:
        word = _UNITS.get(u, u)
    return f"{n} {word}{'s' if n != 1 else ''}"


def files_word(count: int, ext: str | None) -> str:
    if not ext:
        return "file" if count == 1 else "files"
    noun = _NOUN_EXT.get(ext)
    if noun:
        return noun if count == 1 else noun + "s"
    return f"{ext.upper()} file" + ("" if count == 1 else "s")


def folder_name(v: str | None) -> str:
    if not v:
        return ""
    v = str(v)
    if "/" in v or "\\" in v:
        parts = [p for p in re.split(r"[\\/]", v) if p]
        return v if len(parts) <= 3 else "the " + parts[-1] + " folder"
    return v


CARE_KIND = {"temp": "temp files", "installers": "old installers", "duplicates": "duplicate downloads"}


def _size(n: float) -> str:
    from ..care import human
    return human(n)


def _org_groups(groups) -> str:
    """[(dest, n, why)] -> 'Downloads\\Images 5, Documents\\Bills 2'"""
    return ", ".join(f"{d} {n}" for d, n, _ in groups[:5]) + (f", +{len(groups) - 5} more" if len(groups) > 5 else "")


def _weekday(day: str) -> str:
    from datetime import datetime
    return datetime.strptime(day, "%Y-%m-%d").strftime("%a")


@dataclass
class Persona:
    name: str = "Jarvis"
    address: str = "sir"           # "", "sir", "ma'am", a first name...
    tone: str = "butler"           # butler | friendly | minimal
    seed: int | None = None
    model: object | None = None     # jarvis.nlg.ReplyModel (trained reply generator), optional

    def __post_init__(self):
        if self.tone not in TONES:
            self.tone = "butler"
        self.rng = random.Random(self.seed)
        self._last: dict[str, str] = {}
        self.last_source = "template"

    # ------------------------------------------------------------------ core
    def _num(self, n: int, start: bool) -> str:
        if self.tone != "minimal" and 0 <= n < len(_WORDS):
            w = _WORDS[n]
            return _cap(w) if start else w
        return str(n)

    def say(self, key: str, **f) -> str:
        options = T[self.tone].get(key) or T["butler"][key]
        if len(options) > 1 and key in self._last:               # avoid repeating the same line twice in a row
            options = [o for o in options if o != self._last[key]] or options
        tpl = self.rng.choice(options)
        self._last[key] = tpl
        use_addr = bool(self.address) and self.rng.random() < ADDRESS_RATE.get(self.tone, 0)
        return render_template(tpl, f, self.address if use_addr else "")

    # ------------------------------------------------------------------ results
    def _file_fields(self, d: dict) -> dict:
        count, ext = d.get("count", 0), d.get("ext")
        filt = ""
        if d.get("older_than"):
            filt = f" older than {humanize_duration(d['older_than'])}"
        elif d.get("newer_than"):
            filt = f" from the last {humanize_duration(d['newer_than'])}"
        if d.get("name_contains"):
            filt += f" with {d['name_contains']} in the name"
        return {"count": self._num(count, False), "Count": self._num(count, True), "files": files_word(count, ext),
                "files_pl": files_word(2, ext), "filt": filt, "src": folder_name(d.get("src")),
                "dest": (f'a new folder "{d.get("dest")}" in {folder_name(d.get("src"))}' if d.get("new_folder")
                         else folder_name(d.get("dest"))), "opverb": OP_VERBS.get(d.get("op", ""), "do")}

    def plan(self, r: ActionResult) -> tuple[str, dict]:
        """Facts for a result: (template key, fields). Shared by templates and the reply model."""
        d, k = r.data, r.kind
        if k == "files":
            f = self._file_fields(d)
            return ("none" if d.get("count", 0) == 0 else d["op"]), f
        if k == "list":
            f = self._file_fields(d)
            if not r.items:
                return "list_none", f
            folders = d.get("folders") or []
            if folders:                                   # "what's in downloads": its folders, then loose files
                fs = ", ".join(folders[:6]) + (f", and {len(folders) - 6} more" if len(folders) > 6 else "")
                files = [x for x in r.items if not x.endswith("\\")]
                rest = (f" and {self._num(len(files), False)} {files_word(len(files), None)}: "
                        + ", ".join(files[:4]) + ("..." if len(files) > 4 else "")) if files else ""
                return "list_folders", {**f, "n_folders": self._num(len(folders), False),
                                        "folders_word": "folder" if len(folders) == 1 else "folders",
                                        "folders": fs, "rest": rest}
            shown = ", ".join(r.items[:5]) + (f", and {len(r.items) - 5} more" if len(r.items) > 5 else "")
            where = d.get("where") or []
            if where and not d.get("loose"):              # all of them in folders inside: say so
                inside = ", ".join(where[:3]) + ("..." if len(where) > 3 else "")
                return "list_inside", {**f, "items": shown, "inside": inside}
            return "list", {**f, "items": shown}
        if k == "open" and d.get("instead"):              # phase 44: Chrome not installed -> your default browser
            return "open_app_instead", {"name": app_name(d["name"]), "instead": d["instead"]}
        if k == "open":
            name = folder_name(d["name"]) if d["what"] == "folder" else app_name(d["name"]) if d["what"] == "app" \
                else d["name"]
            return f"open_{d['what']}", {"name": name}
        if k == "remind":
            return "remind", {"text": d["text"], "when": self.when(d["due"], d.get("relative", False))}
        if k == "system":
            return ("system_unsupported_os" if d.get("unsupported_os") else f"system_{d['action']}"), {}
        if k == "search":
            return "search", {"site": SITE_NAMES.get(d["site"], d["site"]), "query": d["query"]}
        if k == "play":
            mode = d.get("mode", "top")
            if d.get("fallback"):
                reason = d.get("reason")
                if reason == "nomatch" and d.get("closest"):
                    return "play_nomatch", {"query": d["query"], "closest": d["closest"]}
                if reason in ("offline", "none"):
                    return f"play_{reason}", {"query": d["query"]}
                return "play_fallback", {"query": d["query"]}
            if d["site"] == "spotify":
                return "play_spotify", {"query": d["query"]}
            if mode == "latest" and d.get("title"):
                return "play_latest", {"channel": d.get("channel") or d["query"], "title": d["title"]}
            if mode in ("playlist", "live", "channel"):
                return f"play_{mode}", {"query": d["query"]}
            return "play", {"query": d["query"]}
        if k == "memory":
            return self._plan_memory(d)
        if k == "unsupported":
            return "unsupported", {"request": _lower_first(d["request"])}
        if k == "unknown":
            return "unknown", {}
        if k == "window":
            return f"window_{d['action']}", {"target": app_name(d["app"]) if d.get("app") else "the window"}
        if k == "desktop":
            return f"desktop_{d['action']}", {}
        if k == "media":
            return f"media_{d['action']}", {}
        if k == "brightness":
            key = "brightness_set" if d.get("action") == "set" else f"brightness_{d['action']}"
            return key, {"level": str(d.get("level", ""))}
        if k == "volume_set":
            return "volume_set", {"level": str(d["level"])}
        if k == "radio":
            return f"radio_{d['state']}", {"device": "Wi-Fi" if d["kind"] == "wifi" else "Bluetooth"}
        if k == "screenshot":
            return f"screenshot_{d['mode']}", {}
        if k == "record":
            return f"record_{d['action']}", {}
        if k == "power":
            return f"power_{d['action']}", {"delay": self.delay(d.get("seconds", 30))}
        if k == "training":
            return self._plan_training(d)
        if k == "directions":
            return self._plan_directions(d)
        if k == "note":                                   # phase 30
            return ("journal_saved" if d["kind"] == "journal" else "note_saved"), {"text": _short(d["text"], 90)}
        if k == "notes":
            return self._plan_notes(d)
        if k == "workspace":
            return self._plan_workspace(d)
        if k == "focus":
            return self._plan_focus(d)
        if k == "task":
            return self._plan_task(d)
        if k == "vocab":
            return self._plan_vocab(d)
        if k == "screen_time":
            return self._plan_screen_time(d)
        if k == "breaks":
            return self._plan_breaks(d)
        if k == "care":
            return self._plan_care(d)
        if k == "automation":
            return self._plan_automation(d)
        if k == "organize":
            return self._plan_organize(d)
        if k == "docs":                                   # phase 36
            return self._plan_docs(d)
        if k == "ui":                                     # phase 13
            return self._plan_ui(d)
        if k == "tasks":
            return self._plan_tasks(d)
        if k == "gaming":
            if d["action"] == "on":
                return "gaming_on", {}
            s = d.get("summary") or {}
            from ..focus import held_summary
            held = held_summary(s.get("held") or [])
            return "gaming_off", {"extra": f" While you played, {held}." if held else ""}
        if k == "note_deleted":
            return "note_deleted", {"text": _short(d["text"], 80)}
        if k == "note_read":
            return "", {"summary": d.get("text", "")}
        if k == "undo":
            if d.get("cancelled"):
                return "undo_cancelled", {}
            if not d.get("count"):
                return "undo_none", {}
            return "undo", {"count": self._num(d["count"], False), "Count": self._num(d["count"], True),
                            "changes": "change" if d["count"] == 1 else "changes"}
        return "", {"summary": r.summary}

    def plan_confirm(self, preview: ActionResult) -> tuple[str, dict]:
        d = preview.data
        if preview.kind == "files":
            return f"confirm_{d['op']}", self._file_fields(d)
        if preview.kind == "system":
            return "confirm_system", {"action_phrase": SYSTEM_PHRASES.get(d["action"], d["action"])}
        if preview.kind == "window":
            return f"confirm_window_{d['action']}", {"target": app_name(d["app"]) if d.get("app") else "the window"}
        if preview.kind == "radio":
            return f"confirm_radio_{d['state']}", {"device": "Wi-Fi" if d["kind"] == "wifi" else "Bluetooth"}
        if preview.kind == "organize" and d.get("op") == "sort":
            return "confirm_org_sort", {"count": self._num(d["count"], False), "src": d["src"],
                                        "folders": self._num(d["folders"], False), "groups": _org_groups(d["groups"])}
        if preview.kind == "organize" and d.get("op") == "duplicates":
            return "confirm_org_dupes", {"count": self._num(d["count"], False), "src": d["src"], "size": _size(d["bytes"])}
        if preview.kind == "automation" and d.get("op") == "delete":
            return "confirm_auto_delete", {"names": "; ".join(d["names"])}
        if preview.kind == "care" and d.get("op") == "cleanup":
            kinds = ", ".join(f"{n} {CARE_KIND[k]}" for k, n in d.get("kinds", {}).items() if n)
            return "confirm_care_cleanup", {"count": self._num(d["count"], False), "size": _size(d["bytes"]),
                                            "kinds": kinds or "nothing"}
        if preview.kind == "care" and d.get("op") == "empty_trash":
            return "confirm_care_trash", {"size": _size(d["bytes"])}
        if preview.kind == "care" and d.get("op") == "startup_set":
            return "", {"summary": preview.summary}
        if preview.kind == "power":
            return f"confirm_power_{d['action']}", {"delay": self.delay(d.get("seconds", 30))}
        return "", {"summary": preview.summary}

    def plan_error(self, action: str, e: Exception) -> tuple[str, dict]:
        msg = str(e)
        if isinstance(e, FileNotFoundError):
            return "err_not_found", {"name": _basename(msg.split(": ", 1)[-1])}
        if isinstance(e, SafetyError) and "outside" in msg:
            return "err_outside", {"name": _basename(msg.split(" is outside")[0])}
        if isinstance(e, SafetyError) and "cap is" in msg:
            return "err_too_many", {}
        if type(e).__name__ == "NoWindowFound":
            name = msg.replace("no open window for ", "") if msg.startswith("no open window for ") else ""
            if name:
                return "err_no_window", {"name": name}
        if type(e).__name__ == "TaskNotFound":
            return "task_missing", {"query": e.query}
        if type(e).__name__ == "AppNotFound":
            sug = getattr(e, "suggestions", [])
            return ("err_no_app_suggest", {"name": e.name, "suggestions": " or ".join(sug)}) if sug else \
                ("err_no_app", {"name": e.name})
        if type(e).__name__ == "ContextError":                   # phase 38: "this"/"here" couldn't be filled
            return "err_context", {"error": msg}
        if type(e).__name__ == "NotOnWindows":
            return "err_not_windows", {}
        return "err_other", {"action_phrase": ACTION_PHRASES.get(action, action), "error": msg}

    def speak(self, key: str, fields: dict) -> str:
        """Render facts as a sentence: the trained reply model if loaded (and its output passes the
        fact check), otherwise the templates."""
        if not key:
            return fields.get("summary", "")
        if self.model and getattr(self.model, "knows_key", lambda k: True)(key):
            out = self.model.generate(key, fields, self.tone, self.address)
            if out:
                self.last_source = "reply-model"
                return out
        self.last_source = "template"
        return self.say(key, **fields)

    def result(self, r: ActionResult) -> str:
        if r.kind in ("briefing", "report"):         # already written in full (briefings, health check)
            self.last_source = "briefing"
            return r.data["text"]
        failed = r.data.get("failed") if r.kind in ("files", "undo") else None
        if failed and not r.data.get("count"):        # nothing worked: say so, never "no files matched"
            what = {"move": "move", "copy": "copy", "delete": "delete"}.get(r.data.get("op"), "undo")
            return f"I couldn't {what} any of them{self._addr()}. " + self.failures_line(failed)
        text = self.speak(*self.plan(r))
        if failed:
            text += " " + self.failures_line(failed, r.data.get("requested"))
        return text

    def _addr(self) -> str:
        return f", {self.address}" if self.address and self.tone == "butler" else ""

    def failures_line(self, failed: list, requested: int | None = None) -> str:
        """'2 couldn't be moved: report.xlsx (it's open in another app), clip.mp4 (there isn't enough disk space).'"""
        shown = "; ".join(f"{n} ({why})" for n, why in failed[:3])
        more = f"; and {len(failed) - 3} more" if len(failed) > 3 else ""
        n = len(failed)
        head = f"{n} file{'s' * (n != 1)} didn't go through" if requested else "Details"
        return f"{head}: {shown}{more}. Everything else is done and the originals of the failed ones are untouched."

    def confirm_question(self, preview: ActionResult) -> str:
        return self.speak(*self.plan_confirm(preview))

    def error(self, action: str, e: Exception) -> str:
        return self.speak(*self.plan_error(action, e))

    def report(self, report) -> str:
        parts = [self.result(r) for r in report.results]
        if report.declined:
            parts.append(self.say("declined"))
        parts += [self.error(a, e) for a, e in report.failures]
        return " ".join(p for p in parts if p) or self.say("unparsed")

    # ------------------------------------------------------------------ misc
    def when(self, due: float, relative: bool, now: float | None = None) -> str:
        now_dt = dt.datetime.fromtimestamp(now) if now else dt.datetime.now()
        due_dt = dt.datetime.fromtimestamp(due)
        if relative:
            mins = max(1, round((due_dt - now_dt).total_seconds() / 60))
            if mins < 60:
                return f"in {self._num(mins, False)} minute{'s' if mins != 1 else ''}"
            hours = mins / 60
            if hours == int(hours):
                h = int(hours)
                return f"in {self._num(h, False)} hour{'s' if h != 1 else ''}"
        clock = due_dt.strftime("%I:%M %p").lstrip("0").replace(":00 ", " ")
        day = "today" if due_dt.date() == now_dt.date() else \
            "tomorrow" if due_dt.date() == (now_dt + dt.timedelta(days=1)).date() else due_dt.strftime("on %A")
        return f"at {clock} {day}"

    @staticmethod
    def _dur(seconds: int) -> str:
        m = max(1, round(seconds / 60))
        if m < 60:
            return f"{m} minute{'s' * (m != 1)}"
        h, m = divmod(m, 60)
        return f"{h} hour{'s' * (h != 1)}" + (f" {m} minute{'s' * (m != 1)}" if m else "")

    def _plan_directions(self, d: dict) -> tuple[str, dict]:
        dest = d["destination"]
        mode = {"driving": "by car", "two_wheeler": "on a two-wheeler", "walking": "on foot",
                "transit": "by public transport", "bicycling": "by cycle"}.get(d.get("mode"), "")
        if d.get("missing_place"):
            return "directions_missing_place", {"place": d["missing_place"], "dest": dest}
        if d.get("seconds"):
            via = f" via {d['via']}" if d.get("via") else ""
            km = f"{d['meters'] / 1000:.0f} km" if d.get("meters") else ""
            if d.get("source") == "Google Maps":
                cond = " in current traffic" if d.get("traffic") else ""
                usual = d.get("usual_seconds")
                if usual and d["seconds"] - usual >= 300:
                    cond += f", about {self._dur(d['seconds'] - usual)} more than usual"
            else:
                cond = " in normal traffic (OpenStreetMap estimate; Maps has live traffic)"
            return "directions_time", {"dest": dest, "time": self._dur(d["seconds"]), "via": via, "km": km,
                                       "cond": cond, "mode": mode}
        if d.get("no_origin"):
            return "directions_noorigin", {"dest": dest}
        return "directions_open", {"dest": dest, "mode": mode}

    @staticmethod
    def _and(items: list[str]) -> str:
        items = list(dict.fromkeys(items))
        return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1] if items else ""

    @staticmethod
    def _mins(m: float) -> str:
        from ..focus import fmt_left
        return fmt_left(int(m * 60))

    def _plan_ui(self, d: dict) -> tuple[str, dict]:
        op = d["op"]
        app = d.get("app") or "that window"
        name = d.get("name") or d.get("target") or "it"
        if d.get("dry"):
            what = {"click": f"click {d['target']}", "double_click": f"double-click {d['target']}",
                    "right_click": f"right-click {d['target']}", "type": f"type \"{d['text']}\"",
                    "press": f"press {d.get('key')}", "copy": "copy from the screen", "read": "read the screen",
                    "find": f"find {d['target']}"}.get(op, op)
            return "", {"summary": f"I'd {what}."}
        if op == "clicked":
            return "ui_clicked", {"name": name, "app": app}
        if op == "typed":
            return ("ui_typed" if d.get("into") else "ui_typed_here"), {"into": d.get("into", ""), "app": app}
        if op == "pressed":
            return "ui_pressed", {"keyname": str(d.get("key", "")).replace("_", " ")}
        if op == "copied":
            said = " ".join(d["said"].split())
            if d.get("what") == "error":
                return "ui_copied_error", {"text": said[:160] + ("..." if len(said) > 160 else "")}
            return "ui_copied_text", {"count": self._num(d["chars"], False), "app": app}
        if op == "read":
            said = d["said"].strip()
            return "ui_read", {"text": said[:500] + ("..." if len(said) > 500 else ""), "app": app}
        if op == "found":
            return "ui_found", {"Name": name[:1].upper() + name[1:], "where": d.get("where") or "middle", "app": app}
        if op == "not_found":
            close = [c for c in d.get("close", []) if c][:2]
            hint = f" Did you mean {' or '.join(chr(34) + c + chr(34) for c in close)}?" if close else ""
            return "ui_not_found", {"target": d.get("target") or "that", "app": app, "hint": hint}
        if op == "ambiguous":
            return "ui_ambiguous", {"count": self._num(d["count"], False), "name": d.get("name") or d.get("target")}
        if op == "declined":
            return "ui_declined", {"name": name}
        if op == "no_error":
            return "ui_no_error", {"app": app}
        if op == "no_eyes":
            return "ui_no_eyes", {}
        if op == "no_window":
            return "ui_no_window", {}
        return "ui_nothing", {"app": app}

    def _plan_docs(self, d: dict) -> tuple[str, dict]:
        op = d["op"]
        page = f", page {d['page']}" if d.get("page") else ""
        if op == "answer":
            return "docs_answer", {"answer": d["answer"], "title": d["title"], "page": page}
        if op == "passage":
            return ("docs_unsure" if d.get("reader") else "docs_passage"), {"title": d["title"], "page": page,
                                                                          "excerpt": d["excerpt"]}
        if op == "indexing":
            return "memory_indexing", {}
        if op == "dry":
            return "", {"summary": f"I'd look for that in your documents."}
        return "docs_none", {}

    def _plan_organize(self, d: dict) -> tuple[str, dict]:
        op = d["op"]
        if op == "sort":
            if not d["count"]:
                extra = f" ({self._num(d['skipped'], False).capitalize()} are new or a kind I leave alone.)" \
                    if d.get("skipped") else ""
                return "org_nothing", {"src": d["src"], "extra": extra}
            learned = f" {self._num(d['learned'], False).capitalize()} went where you usually keep them." \
                if d.get("learned") else ""
            return "org_sorted", {"count": self._num(d["count"], False), "files": "file" if d["count"] == 1 else "files",
                                  "src": d["src"], "groups": _org_groups(d["groups"]), "learned": learned}
        if op == "duplicates":
            if not d["count"]:
                return "org_no_dupes", {"src": d["src"], "looked": self._num(d["looked"], False)}
            return "org_dupes", {"count": self._num(d["count"], False), "size": _size(d["bytes"]),
                                 "groups": self._num(d["groups"], False)}
        if op == "large":
            if not d["files"]:
                return "org_no_large", {}
            files = "; ".join(f"{n} ({b / 2**30:.1f} GB, {days} days)" for n, _, b, days in d["files"][:6])
            return "org_large", {"files": files}
        if op == "learned":
            places = ", ".join(d["places"][:5]) or "nowhere in particular yet"
            return "org_learned", {"examples": self._num(d["examples"], False), "places": places}
        return "", {"summary": "Done."}

    def _plan_automation(self, d: dict) -> tuple[str, dict]:
        from ..dates import nice
        op = d["op"]
        if op == "added":
            first = f" First run: {nice(d['next'], True)}." if d.get("next") else ""
            asks = " It will still ask you before deleting anything." if d.get("asks") else ""
            do = re.sub(r"\bmy\b", "your", re.sub(r"\bme\b", "you", d["do"]))     # "clean up MY downloads" -> your
            return "auto_added", {"when": d["when"], "do": do, "first": first, "asks": asks}
        if op == "bad_when":
            return "auto_bad_when", {"when": d["when"]}
        if op == "bad_do":
            return "auto_bad_do", {"do": d["do"]}
        if op == "list":
            if not d["rules"]:
                return "auto_none", {}
            rows = "; ".join(f"{r['n']}. {r['what']}, {r['when']}" + ("" if r["on"] else " (paused)") for r in d["rules"])
            return "auto_list", {"count": self._num(len(d["rules"]), False), "rules": rows}
        if op in ("pause", "resume", "delete"):
            return {"pause": "auto_paused", "resume": "auto_resumed", "delete": "auto_deleted"}[op], \
                {"names": "; ".join(d["names"])}
        if op == "missing":
            have = "; ".join(d["have"]) or "none yet"
            return "auto_missing", {"name": d["name"] or "that", "have": have}
        if op == "which":
            return "auto_which", {"options": "; ".join(d["options"])}
        if op == "ran":
            return "auto_ran", {"result": d["result"]}
        if op == "run":
            return "", {"summary": f"Run {d['names'][0]}"}
        if op == "history":
            if not d["runs"]:
                return "auto_history_none", {}
            from datetime import datetime
            rows = "; ".join(f"{datetime.fromtimestamp(ts):%a %H:%M} {p.get('do', '')}: "
                             f"{'ok' if p.get('ok') else 'failed'}" for ts, p in d["runs"][-5:])
            return "auto_history", {"runs": rows}
        return "", {"summary": "Done."}

    def _plan_care(self, d: dict) -> tuple[str, dict]:
        op = d["op"]
        if op == "disk":
            drv = "; ".join(f"{name} {_size(free)} free of {_size(total)}" for name, total, free in d["drives"][:3])
            big = ", ".join(f"{p} ({_size(s)})" for p, s in d["biggest"][:4]) or "nothing big"
            if not d.get("complete"):
                big += " (still counting when I stopped, so roughly)"
            can = [f"{CARE_KIND[k]} {_size(d['sizes'][k])}" for k in ("temp", "installers", "duplicates")
                   if d["sizes"].get(k, 0) >= 1 << 20]
            if d.get("trash_old", 0) >= 1 << 20:
                can.append(f"my trash older than a month {_size(d['trash_old'])}")
            if d.get("recycle", 0) >= 1 << 20:
                can.append(f"the Recycle Bin {_size(d['recycle'])} (empty it from the desktop)")
            hint = (" I can clear: " + "; ".join(can) + ". Say \"clean up\" to see the list first.") if can else \
                " Nothing worth clearing right now."
            return "care_disk", {"drives": drv or "your drive", "big": big, "hint": hint}
        if op == "cleanup":
            if not d.get("count"):
                return "care_clean_none", {}
            skipped = f" {self._num(d['in_use'], False)} were in use, so I left them." if d.get("in_use") else ""
            return "care_cleaned", {"size": _size(d["bytes"]), "count": self._num(d["count"], False),
                                    "files": "file" if d["count"] == 1 else "files", "skipped": skipped}
        if op == "empty_trash":
            return ("care_trash_emptied" if d.get("count") else "care_trash_none"), {"size": _size(d["bytes"])}
        if op == "temps":
            if not d.get("days"):
                return "care_temps_none", {}
            highs = ", ".join(f"{_weekday(r['day'])} {r['max']}°" for r in d["days"])
            hot = sum(r["hot_min"] for r in d["days"])
            when, top = d["hottest"]
            extra = (f" It spent about {self._mins(hot)} at 80° or more." if hot else " It never reached 80°.")
            now = f" Right now: {d['now']}°." if d.get("now") is not None else ""
            return "care_temps", {"top": top, "when": when, "highs": highs, "extra": extra, "now": now}
        if op == "startup_list":
            on = ", ".join(d["on"]) or "nothing"
            off = f" Switched off: {', '.join(d['off'])}." if d["off"] else ""
            return "care_startup_list", {"count": self._num(len(d["on"]), False), "on": on, "off": off}
        if op == "startup_set":
            if d.get("admin") and not d.get("changed"):
                return "care_startup_admin", {"name": d["name"]}
            return ("care_startup_on" if d["on"] else "care_startup_off"), {"name": d["name"]}
        if op == "startup_already":
            return "care_startup_already", {"name": d["name"], "state": "on" if d["on"] else "off"}
        if op == "startup_missing":
            return "care_startup_missing", {"name": d["name"], "on": ", ".join(d["on"][:8]) or "nothing"}
        return "care_startup_na", {}

    def _plan_screen_time(self, d: dict) -> tuple[str, dict]:
        act = d["action"]
        if act == "limit":
            used = f" You've used {self._mins(d['used'])} of it today." if d.get("used") else ""
            how = " When it's up, I'll minimize it." if d.get("enforce") else \
                " I'll tell you when you're close and when it's up."
            return "well_limit_set", {"app": d["app"].title(), "limit": self._mins(d["minutes"]), "used": used, "how": how}
        if act == "unlimit":
            return ("well_unlimited" if d.get("had") else "well_no_limit"), {"app": d["app"].title()}
        if d.get("app"):
            lim = d["limits"].get(d["app"])
            m = max(d.get("app_used") or 0, d.get("app_minutes") or 0)
            extra = f" Your limit is {self._mins(lim['limit'])}." if lim else ""
            return "well_app_time", {"app": d["app"].title(), "time": self._mins(m), "extra": extra}
        top = ", ".join(f"{a} {self._mins(m)}" for a, m in d["top"] if m >= 1) or "nothing much yet"
        lims = "; ".join(f"{a.title()} {self._mins(v['used'])} of {self._mins(v['limit'])}"
                         for a, v in d["limits"].items())
        return "well_report", {"total": self._mins(d["total_min"]), "top": top,
                               "limits": f" Limits: {lims}." if lims else ""}

    def _plan_breaks(self, d: dict) -> tuple[str, dict]:
        act = d["action"]
        if act == "snooze":
            return "well_snoozed", {"time": self._mins(d["minutes"])}
        which = {"eyes": "Eye-break", "stretch": "Stretch", "all": "Break"}[d.get("kind", "all")]
        if act in ("on", "off"):
            return ("well_breaks_on" if act == "on" else "well_breaks_off"), {"which": which}
        state = []
        state.append("eye breaks every 20 minutes" if d["eyes"] else "no eye breaks")
        state.append("a stretch after an hour" if d["stretch"] else "no stretch reminders")
        return "well_breaks_status", {"state": " and ".join(state), "active": self._mins(d["active_min"])}

    def _plan_vocab(self, d: dict) -> tuple[str, dict]:
        act = d["action"]
        if act == "teach":
            return ("vocab_changed" if d.get("replaced") else "vocab_taught"), {"word": d["word"], "means": d["means"],
                                                                                "old": d.get("replaced") or ""}
        if act == "forget":
            return ("vocab_forgot" if d.get("known") else "vocab_unknown"), {"word": d["word"]}
        al = d.get("aliases") or {}
        nick = "; ".join(f"\"{w}\" = {m}" for w, m in list(al.items())[:8]) or "none yet"
        typos = ", ".join(f"{t} \u2192 {w}" for t, w in list((d.get("typos") or {}).items())[:6])
        projects = self._and(d.get("projects") or []) or "none found"
        return "vocab_list", {"nick": nick, "typos": f" Typos I've learned: {typos}." if typos else "",
                              "apps": str(d.get("apps", 0)), "projects": projects, "folders": str(d.get("folders", 0))}

    def _plan_task(self, d: dict) -> tuple[str, dict]:
        act, text = d["action"], _short(d["text"], 90)
        if act == "add":
            due = f", due {d['due']}" if d.get("due") else ""
            every = {"daily": " every day", "weekdays": " every weekday", "weekly": " every week",
                     "monthly": " every month"}.get(d.get("every") or "", "")
            prio = " (high priority)" if d.get("priority") == "high" else ""
            if d.get("bad_due"):
                return "task_added_bad_due", {"text": text, "said": d["due_said"]}
            return "task_added", {"text": text, "due": due, "every": every, "prio": prio}
        if act == "done":
            if d.get("next"):
                return "task_done_next", {"text": text, "next": d["next"]}
            left = d.get("left_today", 0)
            rest = " That's everything due today." if left == 0 else \
                f" {self._num(left, True)} more due today."
            return "task_done", {"text": text, "rest": rest}
        if act == "move":
            return "task_moved", {"text": text, "due": d["due"]}
        return "task_deleted", {"text": text}

    def _plan_tasks(self, d: dict) -> tuple[str, dict]:
        when = {"today": " due today", "week": " due this week", "overdue": " overdue", "done": " done this week"}.get(
            d.get("when") or "", "")
        rows = d.get("results") or []
        if not rows:
            return ("tasks_none_done" if d.get("when") == "done" else "tasks_none"), {"when": when}
        items = "; ".join(_short(r["text"], 60) + (f" ({'overdue, ' if r['overdue'] else ''}{r['due']})" if r["due"] else "")
                          for r in rows[:5])
        more = len(rows) - 5
        return "tasks_found", {"count": self._num(len(rows), False), "Count": self._num(len(rows), True),
                               "s": "s" if len(rows) != 1 else "", "when": when,
                               "items": items + (f"; and {more} more" if more > 0 else "")}

    def _plan_focus(self, d: dict) -> tuple[str, dict]:
        from ..focus import fmt_left, held_summary
        act = d["action"]
        if act == "status":
            st = d.get("status")
            if st is None:
                return ("focus_status_gaming" if d.get("gaming") else "focus_status_none"), {}
            key = "focus_status" if st["phase"] == "work" else "focus_status_break"
            return key, {"left": fmt_left(st["left_s"]), "focused": fmt_left(st["focused_min"] * 60)}
        if act == "stop":
            s = d.get("summary")
            if not s:
                return "focus_status_none", {}
            held = held_summary(s.get("held") or [])
            return "focus_stopped", {"minutes": fmt_left(s["minutes"] * 60),
                                     "extra": f" Meanwhile {held}." if held else ""}
        until = time.strftime("%H:%M", time.localtime(d["until"])) if d.get("until") else ""
        blocking = (" I'll pause " + self._and([b.title() if "." not in b else b for b in d["blocking"][:5]])
                    + (" and the rest of your list" if len(d["blocking"]) > 5 else "") + " if they come up."
                    ) if d.get("block") else ""
        quiet = " No interruptions at all, not even reminders." if d.get("total") else \
            " I'll hold my notices; reminders still come through."
        key = "focus_pomodoro" if d.get("mode") == "pomodoro" else "focus_started"
        return key, {"minutes": d["minutes"], "until": until, "blocking": blocking, "quiet": quiet}

    def _plan_workspace(self, d: dict) -> tuple[str, dict]:
        act, name = d["action"], d.get("name", "")
        if d.get("missing_workspace"):
            return "workspace_missing", {"name": name, "known": self._and(d.get("known") or []) or "none yet"}
        if act == "list":
            rows = d["rows"]
            items = "; ".join(f"{r['name']} ({self._and(r['apps']) or 'no apps'})" + ("" if r["saved"] else ", built in")
                              for r in rows)
            return "workspace_list", {"items": items, "count": self._num(len(rows), False)}
        if act == "save":
            return ("workspace_resaved" if d.get("replaced") else "workspace_saved"), {
                "name": name, "count": self._num(d["count"], False), "apps": self._and(d["apps"])}
        if act == "start":
            parts = []
            if d.get("opened"):
                parts.append("opened " + self._and(d["opened"]))
            if d.get("arranged"):
                parts.append(("arranged " if not d.get("opened") else "and arranged ")
                             + (self._and(d["arranged"]) if len(set(d["arranged"])) <= 4 else
                                f"{len(d['arranged'])} windows"))
            if d.get("music"):
                parts.append("put the music on")
            done = ", ".join(parts) or "nothing needed changing"
            miss = (f" I couldn't open {self._and(d['missing'])}." if d.get("missing") else "")
            tip = (" Arrange things how you like and say \"save this layout as " + name + "\" to keep it."
                   if d.get("preset") else "")
            return "workspace_started", {"name": name, "done": done, "miss": miss, "tip": tip}
        if act == "close":
            return "workspace_closed", {"name": name, "apps": self._and(d.get("apps") or []) or "nothing was open"}
        return "workspace_deleted", {"name": name}

    def _plan_notes(self, d: dict) -> tuple[str, dict]:
        what = "journal entries" if d.get("kind") == "journal" else "notes"
        when = {"today": " today", "yesterday": " yesterday", "week": " this week", "month": " this month"}.get(
            d.get("when") or "", "")
        about = f' about "{d["query"]}"' if d.get("query") else ""
        rows = d.get("results") or []
        if not rows:
            return "notes_none", {"what": what, "about": about, "when": when}
        items = "; ".join(_short(r["text"], 70) + f" ({self.ago(r['mtime'])})" for r in rows[:3])
        more = len(rows) - 3
        return ("notes_found_one" if len(rows) == 1 else "notes_found"), {
            "what": what, "thing": "journal entry" if d.get("kind") == "journal" else "note",
            "about": about, "when": when, "count": self._num(len(rows), False),
            "Count": self._num(len(rows), True),
            "items": items + (f"; and {more} more" if more > 0 else "")}

    def _plan_memory(self, d: dict) -> tuple[str, dict]:
        what = d.get("query") or ("your latest screenshot" if d.get("where") == "screenshots" else
                                  f"your latest {files_word(2, d['ext'])}" if d.get("ext") else "that")
        if not d.get("count"):
            if not sum((d.get("indexed") or {}).values()):
                return "memory_indexing", {}
            return "memory_none", {"query": what}
        top = d["results"][0]
        if top["source"] == "web":
            place = "your browser history"
        elif top["source"] == "note":
            place = "your journal" if top.get("kind") == "journal" else "your notes"
        else:
            import os
            place = os.path.basename(os.path.dirname(top["path"])) or "your files"
        more = d["count"] - 1
        return ("memory_found" if more else "memory_found_one"), {
            "title": top["title"], "place": place, "age": self.ago(top["mtime"]), "more": self._num(more, False),
            "More": self._num(more, True),
            "query": what}

    def ago(self, ts: float) -> str:
        import time as _t
        s = max(0, _t.time() - (ts or 0))
        if s < 3600:
            return "just now" if s < 120 else f"{int(s // 60)} minutes ago"
        if s < 86400:
            return f"{int(s // 3600)} hour{'s' if s >= 7200 else ''} ago"
        days = int(s // 86400)
        if days == 1:
            return "yesterday"
        if days < 30:
            return f"{days} days ago"
        if days < 365:
            m = days // 30
            return f"{m} month{'s' if m > 1 else ''} ago"
        return f"{days // 365} year{'s' if days >= 730 else ''} ago"

    def _plan_training(self, d: dict) -> tuple[str, dict]:
        if d["action"] == "improve":
            key = "running" if d.get("running") else "nomodel" if d.get("nomodel") else "started"
            return f"training_improve_{key}", {}
        if d["action"] == "review":
            if d.get("off"):
                return "training_review_off", {}
            if not d.get("n"):
                return "training_review_none", {}
            if d.get("opened"):
                return "training_review_open", {"n": d["n"]}
            return "training_review_text", {"n": d["n"], "list": d.get("text", "")}
        if d["action"] == "rollback":
            return ("training_rollback", {"version": d["version"]}) if d.get("ok") else \
                ("training_rollback_none", {"msg": d.get("msg", "")})
        if d["action"] == "pause":
            return ("training_pause_none", {}) if d.get("none") else ("training_paused", {"name": d.get("name", "")})
        if d["action"] == "resume":
            return ("training_resume_none", {}) if d.get("none") else ("training_resumed", {})
        jobs = d.get("jobs") or []
        running = [j for j in jobs if j["state"] == "running"]
        if running:
            j = running[0]
            f = {"name": j["name"], "pct": f"{self._num(round(j.get('pct', 0)), False)} percent",
                 "eta": self.minutes(j.get("eta_min", 0))}
            return ("training_status_paused" if d.get("paused") else "training_status"), f
        done = [j for j in jobs if j["state"] == "finished"]
        if done:
            return "training_status_done", {"name": done[0]["name"], "best": _pct(done[0].get("best"))}
        return "training_status_none", {}

    def minutes(self, m: int) -> str:
        if m < 60:
            return f"{self._num(m, False)} minute{'s' if m != 1 else ''}"
        h, r = divmod(m, 60)
        return f"{self._num(h, False)} hour{'s' if h != 1 else ''}" + (f" {r} minutes" if r >= 5 else "")

    def alert(self, a) -> str:
        """In-character text for a monitoring alert (jarvis.monitor.Alert)."""
        d = a.data
        if a.kind == "gpu_hot":
            return self.speak("alert_gpu_hot_training" if d.get("training") else "alert_gpu_hot", {"temp": str(d["temp"])})
        if a.kind == "disk_low":
            return self.speak("alert_disk_low", {"free_gb": f"{d['free_gb']:g}"})
        if a.kind in ("battery_low", "ram_high"):
            return self.speak(f"alert_{a.kind}", {"pct": str(d["pct"])})
        if a.kind == "training_done":
            return self.speak("alert_training_done", {"name": d["name"].replace("Training ", ""), "best": _pct(d.get("best"))})
        if a.kind == "training_crashed":
            return self.speak("alert_training_crashed", {"name": d["name"].replace("Training ", ""), "error": d.get("error", "")})
        if a.kind == "training_stalled":
            return self.speak("alert_training_stalled", {"name": d["name"].replace("Training ", ""),
                                                         "minutes": str(d["minutes"])})
        if a.kind == "unusual":
            label = {"cpu": "CPU load", "ram": "memory use", "gpu": "GPU load", "gpu_temp": "GPU temperature"}[d["metric"]]
            return self.speak("alert_unusual", {"metric": label, "value": str(d["value"]), "typical": str(d["typical"])})
        return a.kind

    def delay(self, seconds: int) -> str:
        if seconds < 60:
            return f"{self._num(seconds, False)} seconds"
        mins = round(seconds / 60)
        if mins < 60:
            return f"{self._num(mins, False)} minute{'s' if mins != 1 else ''}"
        hours = round(mins / 60)
        return f"{self._num(hours, False)} hour{'s' if hours != 1 else ''}"

    def reminder_due(self, text: str) -> str:
        return self.speak("reminder_due", {"text": text})

    def unparsed(self) -> str:
        return self.speak("unparsed", {})


def _short(text: str, n: int) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= n else text[: n - 1].rstrip() + "…"


def render_template(tpl: str, fields: dict, address: str = "") -> str:
    """Fill a phrasing with facts. address="" leaves the {A} slot empty."""
    f = dict(fields)
    f.setdefault("A", f", {address}" if address else "")
    for k in list(f):
        if isinstance(f[k], str) and k[:1].islower():
            f.setdefault(_cap(k), _cap(f[k]))
    out = tpl.format_map(_Defaults(f))
    return _cap(re.sub(r"\s+([.,?:])", r"\1", out).strip())


def _pct(x) -> str:
    if x is None:
        return "unknown"
    return f"{x * 100:.1f} percent" if x <= 1 else f"{x:.1f} percent"


def _basename(path: str) -> str:
    parts = [p for p in re.split(r"[\\/]", path.strip()) if p]
    return parts[-1] if parts else path


def _lower_first(s: str) -> str:
    return s[:1].lower() + s[1:] if s and not s[:2].isupper() else s


class _Defaults(dict):
    def __missing__(self, key):
        return ""
