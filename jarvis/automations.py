"""Automations (phase 12): rules that run your own commands by themselves.

    "every Friday at 6 pm clean up my downloads"
    "when a pdf lands in downloads move it to Documents"
    "open cursor every weekday at 9"

A rule is two pieces of what you said: WHEN (parsed here into a trigger) and DO (understood by the same brain as any
command, once, when the rule is made, so you see exactly what will run). Runs go through the executor like any
command: anything that deletes still asks, every run can be undone, and each run is logged.

Triggers
    time:  daily / some weekdays at a time, every N minutes or hours, monthly on a day, once
    files: a new file (optionally of a kind) appears in a folder; "it" in the action means that file
    app:   an app comes to the front ("when I open Steam")
    power: charger plugged in / unplugged, battery below N%
    other: when Jarvis starts (you log in), when you've been away N minutes, when you join a Wi-Fi network
"""
from __future__ import annotations

import json
import os
import re
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

CURRENT = None                    # (engine, config) for undo, set by the daemon
CATCH_UP_S = 3 * 3600             # a time rule missed while the PC was off runs if it's at most this late
APP_COOLDOWN_S = 30 * 60          # "when I open Steam" fires at most every half hour
MIN_INTERVAL_MIN = 5
WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
_DAY = {**{d: i for i, d in enumerate(WEEKDAYS)}, **{d[:3]: i for i, d in enumerate(WEEKDAYS)},
        "tues": 1, "weds": 2, "thur": 3, "thurs": 3,
        "somvar": 0, "mangalvar": 1, "budhvar": 2, "guruvar": 3, "shukravar": 4, "shanivar": 5, "ravivar": 6}
_PART = {"morning": (9, 0), "subah": (9, 0), "afternoon": (14, 0), "dopahar": (14, 0), "evening": (19, 0),
         "shaam": (19, 0), "sham": (19, 0), "night": (22, 0), "raat": (22, 0)}
_KINDS = {"pdf": ["pdf"], "pdfs": ["pdf"], "zip": ["zip", "rar", "7z"], "zips": ["zip", "rar", "7z"],
          "image": ["jpg", "jpeg", "png", "gif", "webp", "heic"], "images": ["jpg", "jpeg", "png", "gif", "webp", "heic"],
          "photo": ["jpg", "jpeg", "png", "heic"], "photos": ["jpg", "jpeg", "png", "heic"],
          "picture": ["jpg", "jpeg", "png"], "pictures": ["jpg", "jpeg", "png"],
          "screenshot": ["png", "jpg"], "screenshots": ["png", "jpg"],
          "video": ["mp4", "mkv", "mov", "avi", "webm"], "videos": ["mp4", "mkv", "mov", "avi", "webm"],
          "document": ["pdf", "doc", "docx", "txt", "odt", "rtf"], "documents": ["pdf", "doc", "docx", "txt", "odt", "rtf"],
          "doc": ["doc", "docx"], "word": ["doc", "docx"], "excel": ["xls", "xlsx", "csv"], "spreadsheet": ["xls", "xlsx", "csv"],
          "installer": ["exe", "msi"], "installers": ["exe", "msi"], "exe": ["exe"], "song": ["mp3", "m4a", "wav", "flac"],
          "music": ["mp3", "m4a", "wav", "flac"], "mp3": ["mp3"], "csv": ["csv"], "torrent": ["torrent"],
          "file": [], "files": [], "something": [], "anything": [], "download": [], "item": []}
PARTIAL = (".crdownload", ".part", ".tmp", ".download", ".partial", ".opdownload")


# ------------------------------------------------------------------ parsing WHEN
def parse_clock(text: str, part_hint: str | None = None) -> tuple[int, int] | None:
    """'6 pm', '6:30pm', '18:00', 'at 9', 'subah 9 baje', 'noon'. Bare 1-6 means pm (few automate 3 am)."""
    t = text.lower().strip()
    if re.search(r"\bnoon\b|\bmidday\b|dopahar 12", t):
        return 12, 0
    if re.search(r"\bmidnight\b", t):
        return 0, 0
    m = re.search(r"\b(\d{1,2})(?:[:.](\d{2}))?\s*(am|pm|a\.m\.|p\.m\.)?(?:\s*baje)?\b", t)
    if not m:
        return None
    h, mi, ap = int(m.group(1)), int(m.group(2) or 0), (m.group(3) or "").replace(".", "")
    if h > 23 or mi > 59:
        return None
    part = part_hint or next((p for p in _PART if re.search(rf"\b{p}\b", t)), None)
    if ap == "pm" and h < 12:
        h += 12
    elif ap == "am" and h == 12:
        h = 0
    elif not ap and h <= 12:
        if part in ("evening", "shaam", "sham", "night", "raat", "afternoon", "dopahar") and h < 12:
            h += 12
        elif part in ("morning", "subah"):
            pass
        elif 1 <= h <= 6:
            h += 12
    return h, mi


def _days(t: str) -> list[int] | None | bool:
    """Weekday set mentioned in t: None = every day, list = those days, False = no day words at all."""
    if re.search(r"\b(?:every ?day|daily|each day|roz|har roz|har din|rozana|everyday|all days)\b", t):
        return None
    if re.search(r"\bweekdays?\b|\bworking days?\b|\bmon(?:day)?\s*(?:-|to|through)\s*fri(?:day)?\b", t):
        return [0, 1, 2, 3, 4]
    if re.search(r"\bweekends?\b", t):
        return [5, 6]
    found = sorted({i for w, i in _DAY.items() if re.search(rf"\b{w}s?\b", t)})
    return found or False


def parse_when(text: str, now: float | None = None) -> dict | None:
    """WHEN in your words -> a trigger dict, or None if it isn't a time or event this understands."""
    t = " ".join(text.lower().replace(",", " ").split())
    t = re.sub(r"^(?:please |jarvis |automatically )+", "", t)
    if not t:
        return None
    ev = _parse_event(t)
    if ev is not None:
        return ev
    # every N minutes / hours
    m = re.fullmatch(r"(?:every|each|har)\s+(?:(\d+|one|two|three|four|six|twelve)\s+)?(hours?|hrs?|minutes?|mins?|ghante)"
                     r"(?:\s+(?:from|starting)\s+now)?", t) or re.fullmatch(r"(hourly)", t)
    if m:
        if m.group(1) == "hourly":
            return {"type": "interval", "minutes": 60}
        words = {"one": 1, "two": 2, "three": 3, "four": 4, "six": 6, "twelve": 12}
        n = int(words.get(m.group(1), m.group(1) or 1))
        mins = n * (60 if m.group(2).startswith(("h", "g")) else 1)
        return {"type": "interval", "minutes": max(MIN_INTERVAL_MIN, mins)}
    # monthly
    m = re.fullmatch(r"(?:(?:on )?the )?(\d{1,2})(?:st|nd|rd|th)? (?:of )?(?:every|each) month(?: at (.+))?"
                     r"|(?:every|each) month(?: on the (\d{1,2})(?:st|nd|rd|th)?)?(?: at (.+))?|monthly(?: on the (\d{1,2})(?:st|nd|rd|th)?)?(?: at (.+))?", t)
    if m:
        day = int(m.group(1) or m.group(3) or m.group(5) or 1)
        clock_txt = m.group(2) or m.group(4) or m.group(6)
        clock = parse_clock(clock_txt) if clock_txt else (9, 0)
        if not (1 <= day <= 28) or clock is None:
            return None
        return {"type": "monthly", "day": day, "at": f"{clock[0]:02d}:{clock[1]:02d}"}
    # daily / weekly
    recurring = re.search(r"\b(?:every|each|daily|everyday|har|roz|rozana|weekdays?|weekends?|on (?:mon|tue|wed|thu|fri|sat|sun)\w*s\b|"
                          r"(?:mon|tues|wednes|thurs|fri|satur|sun)days\b)", t)
    if recurring:
        days = _days(t)
        part = next((p for p in _PART if re.search(rf"\b{p}\b", t)), None)
        clock = parse_clock(t, part)
        if clock is None:
            if part is None and days is False:
                return None
            clock = _PART.get(part, (9, 0))
        rest = re.sub(r"\b(?:every|each|daily|everyday|har|roz|rozana|on|at|in|the|day|days|din|baje|ko|ke|week|weekly|"
                      r"weekdays?|weekends?|working|o'?clock|am|pm|a\.m\.|p\.m\.|noon|midnight|and|from|to|through|"
                      r"morning|afternoon|evening|night|subah|dopahar|shaam|sham|raat|\d{1,2}(?:[:.]\d{2})?(?:am|pm)?|"
                      + "|".join(sorted(_DAY, key=len, reverse=True)) + r")s?\b", " ", t)
        if rest.strip(" -"):
            return None                             # words left over that aren't about time: not a schedule
        return {"type": "daily", "at": f"{clock[0]:02d}:{clock[1]:02d}", "days": None if days in (None, False) else days}
    # once: "tomorrow at 9", "today at 6 pm", "on friday at 5"
    if re.search(r"\b(?:tomorrow|today|tonight|kal|aaj|next|on|at|this)\b", t) and not re.search(r"\bwhen", t):
        from .dates import parse_due
        got = parse_due(t, now)
        if got:
            ts = got[0]
            clock = parse_clock(re.sub(r"\b(?:tomorrow|today|tonight|kal|aaj|next|this|on|\w+day)\b", " ", t),
                                "evening" if "tonight" in t else None)
            if clock is not None:                       # the date from the date parser, the time from here
                ts = datetime.fromtimestamp(ts).replace(hour=clock[0], minute=clock[1], second=0, microsecond=0).timestamp()
            if ts > (now or time.time()):
                return {"type": "once", "ts": ts}
    return None


def _parse_event(t: str) -> dict | None:
    # a file arrives in a folder
    m = re.fullmatch(r"(?:when|whenever|every time|if)\s+(?:an?|any|new|a new|some|one)?\s*(?:new\s+)?(\w+?)(?: files?)?\s+"
                     r"(?:lands|arrives|appears|is downloaded|gets downloaded|is saved|gets saved|shows up|is added|comes|"
                     r"is created|turns up|drops)\s+(?:in|into|on|to)\s+(?:my |the )?(.+?)(?: folder)?", t)
    if m and m.group(1) in _KINDS:
        return {"type": "file", "folder": _folder_name(m.group(2)), "ext": _KINDS[m.group(1)], "what": m.group(1)}
    m = re.fullmatch(r"(?:when|whenever|every time|if)\s+i\s+download\s+(?:an?|any|new|some)?\s*(\w+?)(?: files?)?", t)
    if m and m.group(1) in _KINDS:
        return {"type": "file", "folder": "Downloads", "ext": _KINDS[m.group(1)], "what": m.group(1)}
    m = re.fullmatch(r"(?:when|whenever|every time)\s+(?:i\s+(?:take|save)\s+an?|an?(?: new)?)\s+screenshots?"
                     r"(?:\s+is\s+(?:taken|saved))?", t)
    if m:
        return {"type": "file", "folder": "Screenshots", "ext": _KINDS["screenshot"], "what": "screenshot"}
    # power and battery
    if re.fullmatch(r"(?:when|whenever|every time)\s+(?:i\s+(?:plug in|connect|plug)\s+(?:the |my )?(?:charger|laptop|power|charging cable)|"
                    r"(?:the |my )?(?:charger|laptop|power) (?:is |gets )?(?:plugged in|connected)|i(?:'m| am) charging|"
                    r"(?:it |the laptop )?starts charging)", t):
        return {"type": "power", "state": "plugged"}
    if re.fullmatch(r"(?:when|whenever|every time)\s+(?:i\s+(?:unplug|disconnect)\s+(?:the |my )?(?:charger|laptop|power)?|"
                    r"(?:the |my )?charger (?:is |gets )?(?:unplugged|disconnected|removed)|i(?:'m| am| go) on battery|"
                    r"(?:it |the laptop )?(?:goes|switches) (?:on|to) battery)", t):
        return {"type": "power", "state": "unplugged"}
    m = re.fullmatch(r"(?:when|whenever|if)\s+(?:the |my )?battery\s+(?:is |gets |drops |goes |falls )?(?:below|under|less than|lower than)\s+(\d{1,2})\s*(?:%|percent)?", t)
    if m:
        return {"type": "battery", "below": int(m.group(1))}
    # startup / login
    if re.fullmatch(r"(?:when|whenever|every time)\s+(?:i\s+(?:log ?in|sign in|turn on|start|boot)(?:\s+(?:my |the )?(?:pc|computer|laptop))?|"
                    r"(?:my |the )?(?:pc|computer|laptop|windows|jarvis) (?:starts|boots|turns on|starts up))|"
                    r"at (?:startup|start ?up|login|log ?in|boot)|on (?:startup|login|boot)", t):
        return {"type": "startup"}
    # away
    m = re.fullmatch(r"(?:when|whenever|if)\s+i(?:'m| am|'ve been| have been)\s+(?:idle|away|afk|inactive)\s+(?:for\s+)?(\d{1,3})\s*(?:minutes?|mins?)", t)
    if m:
        return {"type": "idle", "minutes": max(2, int(m.group(1)))}
    # wifi
    m = re.fullmatch(r"(?:when|whenever|every time)\s+i\s+(?:connect to|join|am on|'m on|get on)\s+(?:the\s+)?(?:wi-?fi\s+)?(.+?)(?:\s+wi-?fi|\s+network)?", t)
    if m and m.group(1) not in ("wifi", "the internet", "internet"):
        return {"type": "wifi", "ssid": m.group(1).strip()}
    # an app opens
    m = re.fullmatch(r"jab\s+(?:bhi\s+)?(?:main\s+|mai\s+|mein\s+)?(.+?)\s+(?:kholu|kholoon|kholta hu|kholta hoon|kholti hu|"
                     r"start karu|chalu karu|chalaun|open karu)", t)
    if m and len(m.group(1).split()) <= 3:
        return {"type": "app", "name": m.group(1).strip()}
    m = re.fullmatch(r"(?:when|whenever|every time)\s+(?:i\s+(?:open|start|launch|run)\s+(.+?)|(.+?)\s+(?:opens|starts|launches|is opened|is started))", t)
    if m:
        app = (m.group(1) or m.group(2)).strip()
        if app and len(app.split()) <= 3:
            return {"type": "app", "name": app}
    return None


def _folder_name(s: str) -> str:
    s = s.strip().strip("\"'")
    low = s.lower()
    for std in ("downloads", "desktop", "documents", "pictures", "videos", "music", "screenshots"):
        if low == std or low == std.rstrip("s"):
            return std.capitalize()
    return s


def describe(trig: dict) -> str:
    """A trigger in plain words: 'every Friday at 6:00 PM', 'when a PDF lands in Downloads'."""
    t = trig.get("type")
    if t == "daily":
        at = _clock_words(trig["at"])
        days = trig.get("days")
        if not days:
            return f"every day at {at}"
        if days == [0, 1, 2, 3, 4]:
            return f"every weekday at {at}"
        if days == [5, 6]:
            return f"every weekend day at {at}"
        names = [WEEKDAYS[d].capitalize() for d in days]
        return f"every {' and '.join(names) if len(names) <= 2 else ', '.join(names[:-1]) + ' and ' + names[-1]} at {at}"
    if t == "interval":
        m = trig["minutes"]
        return "every hour" if m == 60 else f"every {m // 60} hours" if m % 60 == 0 else f"every {m} minutes"
    if t == "monthly":
        d = trig["day"]
        suf = "th" if 10 < d % 100 < 14 else {1: "st", 2: "nd", 3: "rd"}.get(d % 10, "th")
        return f"on the {d}{suf} of every month at {_clock_words(trig['at'])}"
    if t == "once":
        return "once, " + datetime.fromtimestamp(trig["ts"]).strftime("%a %d %b at %I:%M %p").replace(" 0", " ")
    if t == "file":
        what = trig.get("what") or "file"
        what = "file" if what in ("file", "files", "something", "anything", "download", "item") else what.rstrip("s")
        noun = what.upper() if what in ("pdf", "zip", "exe", "csv", "mp3") else what
        art = "an" if noun[:1].lower() in "aeiou" or noun[:1] in "AEFHILMNORSX" and noun.isupper() else "a"
        return f"when {art} new {noun} lands in {trig['folder']}"
    if t == "app":
        return f"when you open {trig['name']}"
    if t == "power":
        return "when you plug in the charger" if trig["state"] == "plugged" else "when you unplug the charger"
    if t == "battery":
        return f"when the battery drops below {trig['below']}%"
    if t == "startup":
        return "when Jarvis starts (you log in)"
    if t == "idle":
        return f"when you've been away {trig['minutes']} minutes"
    if t == "wifi":
        return f"when you join the {trig['ssid']} Wi-Fi"
    return "sometime"


def _clock_words(hhmm: str) -> str:
    h, m = (int(x) for x in hhmm.split(":"))
    return datetime(2000, 1, 1, h, m).strftime("%I:%M %p").lstrip("0")


def next_run(trig: dict, after: float) -> float | None:
    """The next time a time trigger is due, strictly after `after`. None for events and finished one-offs."""
    t = trig.get("type")
    base = datetime.fromtimestamp(after)
    if t == "interval":
        return after + trig["minutes"] * 60
    if t == "once":
        return trig["ts"] if trig["ts"] > after else None
    if t in ("daily", "monthly"):
        h, m = (int(x) for x in trig["at"].split(":"))
        for add in range(0, 400):
            day = (base + timedelta(days=add)).replace(hour=h, minute=m, second=0, microsecond=0)
            if day.timestamp() <= after:
                continue
            if t == "daily" and trig.get("days") and day.weekday() not in trig["days"]:
                continue
            if t == "monthly" and day.day != trig["day"]:
                continue
            return day.timestamp()
    return None


# ------------------------------------------------------------------ splitting a sentence into WHEN + DO
_VERB = re.compile(r"^(?:open|launch|start|play|put|move|copy|clean|clear|delete|remove|empty|sort|organi[sz]e|tidy|file|"
                   r"set|turn|switch|mute|unmute|lock|take|show|tell|give|read|check|run|close|pause|stop|resume|"
                   r"focus|search|find|back|zip|rename|archive|snap|maximi[sz]e|minimi[sz]e|brief|enable|disable|"
                   r"increase|decrease|raise|lower|dim|send|note|add|mark|shut|restart|sleep|hibernate|eject|"
                   r"kholo|chalao|band|saaf|bajao|lagao|empty|summari[sz]e|how|what|give)\b", re.I)
_HI_VERB = re.compile(r"\b(?:karo|kar do|kardo|kholo|khol do|chalao|chala do|bajao|baja do|lagao|laga do|hatao|hata do|"
                      r"band karo|band kar do|saaf karo|saaf kar do|dikhao|batao|bhejo|chalu karo|on karo|off karo)$", re.I)


def is_command(do: str) -> bool:
    return bool(_VERB.match(do) or _HI_VERB.search(do))


_STARTS = re.compile(r"^(?:every|each|daily|weekly|monthly|hourly|whenever|when|every time|on|at|har|roz|rozana|jab|"
                     r"tomorrow|today|tonight|weekdays|weekends|(?:mon|tues|wednes|thurs|fri|satur|sun)days)\b", re.I)


_OWN_SCHEDULE = re.compile(r"^(?:add|remind|note|jot|task|todo|to-do|create a task|new task)\b", re.I)


def _not_a_rule(when: str, do: str) -> bool:
    """Requests that carry their own schedule elsewhere: recurring tasks/reminders/notes, and startup apps
    ("turn off Spotify at startup" is a startup-app setting, not "at startup, turn off Spotify")."""
    if _OWN_SCHEDULE.match(do):
        return True
    trig = parse_when(when)
    return bool(trig and trig["type"] == "startup" and re.match(r"^(?:turn off|turn on|disable|enable|remove|stop|don'?t)\b",
                                                                 do, re.I))


def split_rule(text: str) -> tuple[str, str] | None:
    """'every friday at 6 pm clean up downloads' -> ('every friday at 6 pm', 'clean up downloads');
    'open cursor every weekday at 9' -> ('every weekday at 9', 'open cursor'). None if it isn't a rule."""
    t = re.sub(r"^(?:jarvis,?\s+|please\s+|can you\s+|automate:?\s+|set up an automation:?\s+|create an automation:?\s+|"
               r"make a rule:?\s+|new automation:?\s+)+", "", text.strip(), flags=re.I).rstrip(".!")
    words = t.replace(",", " , ").split()
    if not words or re.match(r"^remind\b", t, re.I):
        return None                                 # "remind me every day..." is a reminder, not an automation
    if _STARTS.match(t):                            # WHEN first: the longest start that is a trigger
        for k in range(len(words) - 1, 0, -1):
            when = " ".join(words[:k]).strip(" ,")
            do = " ".join(words[k:]).strip(" ,")
            if do and is_command(do) and parse_when(when) is not None:
                do = re.sub(r"^(?:then|,)\s*", "", do)
                return None if _not_a_rule(when, do) else (when, do)
    for k in range(1, len(words)):                  # DO first: the longest end that is a trigger
        do = " ".join(words[:k]).strip(" ,")
        when = " ".join(words[k:]).strip(" ,")
        if is_command(do) and _STARTS.match(when) and parse_when(when) is not None:
            return None if _not_a_rule(when, do) else (when, do)
    return None


def it_means_the_file(do: str) -> str:
    """For file rules: 'move it to X' / 'move the pdf to X' -> 'move this to X' (this = the file that arrived)."""
    return re.sub(r"\b(?:it|them|the (?:new )?(?:file|files|pdf|pdfs|zip|image|photo|screenshot|video|download)s?)\b",
                  "this", do, count=1, flags=re.I)


# ------------------------------------------------------------------ rules and the engine
@dataclass
class Rule:
    id: str
    when: str                    # your words
    do: str                      # your words
    program: str                 # what will run (DSL), decided when the rule was made
    trigger: dict
    enabled: bool = True
    created: float = field(default_factory=time.time)
    next_at: float | None = None
    last_at: float | None = None
    last_result: str = ""
    runs: int = 0
    fails: int = 0

    @property
    def name(self) -> str:
        return f"{self.do} · {describe(self.trigger)}"


class Engine:
    def __init__(self, path: Path, clock=time.time):
        self.path = Path(path)
        self.clock = clock
        self.rules: list[Rule] = []
        self._seen: dict[str, set[str]] = {}         # folder -> files already there
        self._app_last: dict[str, float] = {}
        self._fg_prev = ""
        self._power_prev: bool | None = None
        self._battery_fired: set[str] = set()
        self._idle_fired: set[str] = set()
        self._wifi_prev: str | None = None
        self._started = False
        self.load()

    # storage
    def load(self) -> None:
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            self.rules = [Rule(**r) for r in raw.get("rules", [])]
        except (OSError, ValueError, TypeError):
            self.rules = []

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"rules": [asdict(r) for r in self.rules]}, indent=1), encoding="utf-8")
        os.replace(tmp, self.path)

    def add(self, when: str, do: str, program: str, trigger: dict) -> Rule:
        r = Rule(uuid.uuid4().hex[:8], when, do, program, trigger)
        r.next_at = next_run(trigger, self.clock())
        self.rules.append(r)
        self.save()
        return r

    def get(self, rid: str) -> Rule | None:
        return next((r for r in self.rules if r.id == rid), None)

    def find(self, name: str) -> list[Rule]:
        """Rules matching a spoken name: 'friday', 'the pdf one', 'cursor', '2' (its number in the list)."""
        q = (name or "").lower().strip()
        q = re.sub(r"\b(?:the|my|one|rule|automation|automations|please)\b", " ", q).strip()
        if not q or q in ("all", "every", "everything"):
            return list(self.rules) if q else []
        if q.isdigit():
            i = int(q) - 1
            return [self.rules[i]] if 0 <= i < len(self.rules) else []
        words = re.findall(r"\w+", q)
        scored = []
        for r in self.rules:
            hay = f"{r.when} {r.do} {describe(r.trigger)} {r.program}".lower()
            hits = sum(1 for w in words if w in hay)
            if hits:
                scored.append((hits, r))
        if not scored:
            return []
        best = max(h for h, _ in scored)
        return [r for h, r in scored if h == best]

    def restore(self, data: dict) -> None:
        self.rules = [r for r in self.rules if r.id != data["id"]] + [Rule(**data)]
        self.save()

    def remove(self, rid: str) -> None:
        self.rules = [r for r in self.rules if r.id != rid]
        self.save()

    # what's due
    def due(self, idle_s: float = 0.0, fg_exe: str = "", fg_title: str = "", on_battery: bool | None = None,
            battery: int | None = None, wifi: str | None = None, folders: dict[str, Path] | None = None
            ) -> list[tuple[Rule, list[str]]]:
        """Rules to run now, with the files that triggered them (file rules). Call every few seconds."""
        now = self.clock()
        out: list[tuple[Rule, list[str]]] = []
        first = not self._started
        self._started = True
        fg = (fg_exe or "").lower()
        for r in self.rules:
            if not r.enabled:
                continue
            t = r.trigger.get("type")
            if t in ("daily", "interval", "monthly", "once"):
                if r.next_at is None:
                    continue
                if now >= r.next_at:
                    late = now - r.next_at
                    r.next_at = next_run(r.trigger, now)
                    if t == "once" or late <= CATCH_UP_S or t == "interval":
                        out.append((r, []))
                    else:                                   # the PC was off: skip it, note why
                        r.last_result = f"skipped: the PC was off at {datetime.fromtimestamp(now - late):%a %H:%M}"
                    if r.next_at is None:
                        r.enabled = False                   # a one-off is done
            elif t == "startup" and first:
                out.append((r, []))
            elif t == "app" and fg and fg != self._fg_prev:
                name = r.trigger["name"].lower().replace(" ", "")
                if name in fg.replace(" ", "") or name in (fg_title or "").lower().replace(" ", ""):
                    if now - self._app_last.get(r.id, 0) > APP_COOLDOWN_S:
                        self._app_last[r.id] = now
                        out.append((r, []))
            elif t == "power" and on_battery is not None and self._power_prev is not None and on_battery != self._power_prev:
                if (r.trigger["state"] == "plugged") == (not on_battery):
                    out.append((r, []))
            elif t == "battery" and battery is not None and on_battery:
                if battery < r.trigger["below"] and r.id not in self._battery_fired:
                    self._battery_fired.add(r.id)
                    out.append((r, []))
                elif battery >= r.trigger["below"] + 5:
                    self._battery_fired.discard(r.id)
            elif t == "idle":
                if idle_s >= r.trigger["minutes"] * 60 and r.id not in self._idle_fired:
                    self._idle_fired.add(r.id)
                    out.append((r, []))
                elif idle_s < 60:
                    self._idle_fired.discard(r.id)
            elif t == "wifi" and wifi and wifi != self._wifi_prev and self._wifi_prev is not None:
                if wifi.lower() == r.trigger["ssid"].lower():
                    out.append((r, []))
        if fg:
            self._fg_prev = fg
        if on_battery is not None:
            self._power_prev = on_battery
        if wifi is not None:
            self._wifi_prev = wifi
        out += self._new_files(folders or {})
        return out

    def _new_files(self, folders: dict[str, Path]) -> list[tuple[Rule, list[str]]]:
        """File rules: files that appeared since the last look and have finished downloading."""
        out = []
        watched: dict[str, list[Rule]] = {}
        for r in self.rules:
            if r.enabled and r.trigger.get("type") == "file":
                watched.setdefault(r.trigger["folder"], []).append(r)
        by_name = {k.lower(): v for k, v in folders.items()}
        for name, rules in watched.items():
            folder = by_name.get(name.lower())
            if folder is None or not Path(folder).is_dir():
                continue
            try:
                now_files = {e.name: e for e in os.scandir(folder) if e.is_file()}
            except OSError:
                continue
            key = str(folder)
            seen = self._seen.get(key)
            if seen is None:                                # first look: what's there already doesn't count
                self._seen[key] = set(now_files)
                continue
            fresh = []
            for n, e in now_files.items():
                if n in seen or n.lower().endswith(PARTIAL) or n.startswith(("~$", ".")):
                    continue
                try:
                    st = e.stat()
                except OSError:
                    continue
                if self.clock() - st.st_mtime < 3:          # still being written: next look
                    continue
                fresh.append(e.path)
                seen.add(n)
            self._seen[key] = seen & set(now_files) | set(Path(p).name for p in fresh)
            for r in rules:
                exts = r.trigger.get("ext") or []
                hits = [p for p in fresh if not exts or Path(p).suffix.lower().lstrip(".") in exts]
                if hits:
                    out.append((r, hits))
        return out

    def finished(self, r: Rule, ok: bool, result: str) -> None:
        r.last_at, r.last_result = self.clock(), result[:200]
        r.runs += 1
        r.fails += 0 if ok else 1
        self.save()
