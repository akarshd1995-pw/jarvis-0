"""Text -> Program resolution chain: raw DSL, then trained model, then rules.

Model backends, in order of preference:
  1. ONNX  (checkpoints/intent_encoder.onnx + intent_decoder.onnx, needs only onnxruntime + numpy)
  2. PyTorch checkpoint (checkpoints/intent.pt, needs torch)
  3. none  -> regex rules only
"""
from __future__ import annotations

import logging
from pathlib import Path

import re

from .media_text import strip_song

from ..dsl.grammar import Call, DSLError, Ident, Program, parse
from .rule_parser import rule_parse

log = logging.getLogger(__name__)

RULES_FIRST = {"window", "desktop", "media", "brightness", "set_volume", "radio", "screenshot", "screen_record",
               "power", "training", "briefing", "maintenance", "directions",
               "note", "find_notes", "delete_note", "workspace", "focus", "gaming", "task", "vocab", "screen_time", "breaks", "care",
               "automate", "automation", "organize", "ask_docs", "ui"}
# New values of an action the model already knows: rules handle them until the model learned that feature
NEW_VALUES = {("training", "review"): "usage_review",
              ("care", "cleanup"): "care_downloads"}
PLAY_WORDS = re.compile(r"\b(play|put on|stream|start playing|chalao|chala do|bajao|lagao|sunao|play karo)\b", re.I)


_LATEST_WORDS = r"(?:latest|newest|new|recent|most recent|last|nayi|naya|naye)"
_VID = r"(?:videos?|uploads?|vids?|episodes?)"
_LATEST_PATTERNS = [
    re.compile(rf"^(?:the )?{_LATEST_WORDS} {_VID} (?:of|from|by|on) (?:the )?(.+?)(?: channel)?$", re.I),
    re.compile(rf"^(.+?) (?:ka|ki|ke) {_LATEST_WORDS} {_VID}$", re.I),
    re.compile(rf"^(.+?)(?:'s|s'|'| channel'?s?)? {_LATEST_WORDS} {_VID}$", re.I),
    re.compile(rf"^{_LATEST_WORDS} (.+?) {_VID}$", re.I),
]


def normalize_media(prog: Program) -> Program:
    """Older models put 'yes theory latest video' straight into the query. Turn that into
    play_media(query="yes theory", mode=latest), and '... playlist' / '... live' into their modes."""
    for call in prog.calls:
        if call.action == "play_media" and isinstance(call.args.get("query"), str):
            call.args["query"] = strip_song(call.args["query"])
        if call.action != "play_media" or "mode" in call.args or str(call.args.get("site", "youtube")) != "youtube":
            continue
        q = call.args["query"].strip()
        for pat in _LATEST_PATTERNS:
            m = pat.match(q)
            if m and m.group(1).strip():
                call.args["query"], call.args["mode"] = m.group(1).strip(), Ident("latest")
                break
        else:
            m = re.match(r"^(?:a |an |some )?(.+?) (?:playlist|mix)$", q, re.I)
            if m:
                call.args["query"], call.args["mode"] = m.group(1), Ident("playlist")
                continue
            m = re.match(r"^(.+?) (?:live(?: ?stream)?)$", q, re.I)
            if m:
                call.args["query"], call.args["mode"] = m.group(1), Ident("live")
    return prog


def upgrade_play(prog: Program, text: str) -> Program:
    """Models trained before play_media existed emit search_web(site=youtube) for "play X".
    If the user actually asked to play, turn it into play_media so the video starts."""
    if not PLAY_WORDS.search(text):
        return normalize_media(prog)
    for call in prog.calls:
        if call.action == "search_web" and str(call.args.get("site", "")) in ("youtube", "spotify"):
            call.action = "play_media"
    return normalize_media(prog)


# Words the model may legitimately drop from a free-text slot ("play dear god song" -> query="dear god")
_FILLER = {"song", "songs", "video", "videos", "music", "the", "a", "an", "some", "please", "pls", "jarvis",
           "on", "in", "youtube", "spotify", "yt", "for", "me", "now", "track", "gaana", "gana", "wala", "vala",
           "chalao", "bajao", "lagao", "sunao", "karo", "do", "chala", "play", "search", "up", "look"}
_TEXT_SLOTS = {"play_media": ("query",), "search_web": ("query",), "automate": ("when", "do"), "ask_docs": ("question",), "ui": ("target", "text")}


def _words(s: str) -> list[str]:
    return re.findall(r"\w+", re.sub(r"(?<=\w)'s?\b", " ", s.lower()))


_URL_NOISE = {"www", "com", "org", "net", "in", "co", "io", "ai", "app", "docs", "http", "https", "gov", "edu", "dev"}


def url_faithful(url: str, text: str) -> bool:
    """A web address must come from what you said: a site you named that the model was taught ("gmail" ->
    mail.google.com) or words you actually typed. Never an address the model made up ("imavening")."""
    from datagen.lexicon import KNOWN_SITES
    said = " " + " ".join(_words(text)) + " "
    u = url.lower().strip()
    if u in ("this", "here"):                    # "open this link": only when you pointed at something
        return bool(re.search(r"\b(?:this|that|it|here|link|page|these|yeh|ye|isko|ise)\b", text, re.I))
    for name, site in KNOWN_SITES.items():
        if u.rstrip("/") == site and " " + name + " " in said:
            return True
    core = [w for w in re.split(r"[^a-z0-9]+", re.sub(r"^https?://", "", u)) if w and w not in _URL_NOISE]
    return bool(core) and all(" " + w in said or w in said.replace(" ", "") for w in core)


_CUES = {   # an action the words don't hint at at all is checked against the rules (2026-12: "open nasa website" -> directions)
    "directions": re.compile(r"\b(?:far|route|direction|directions|how long|distance|navigate|way to|reach|get to|drive|"
                             r"travel|km|kilomet\w*|door|raasta|rasta|kitna|commute|eta|maps?|take me|time|kaise|pahunch\w*|jaun|jau|"
                             r"jana|se|go to|going to|head to|lead me|guide me|from)\b", re.I),
    ("task", "list"): re.compile(r"\b(?:tasks?|to-?dos?|todo|done|finish\w*|complet\w*|pending|due|overdue|kaam|"
                                 r"karna|plate|list|agenda|left|have to do|to do|do today|do tomorrow|schedule)\b", re.I),
    # 2026-12: "according to my documents, how old is N. Lakshmi Dutt" -> ask_docs ; organize(sort) / ui(click)
    "organize": re.compile(r"\b(?:organi[sz]\w*|sort\w*|tidy|arrange|order|mess|file|files|filing|duplicates?|similar|"
                           r"large|big|biggest|huge|bade|learn|relearn|belong|belongs|go|goes|away|jagah|set karo|organizer)\b", re.I),
    "ui": re.compile(r"\b(?:click|tap|press|hit|type|enter|write|fill|copy|read|screen|where|where's|find|show|locate|"
                     r"tick|check|untick|uncheck|dabao|daba|button|box|field|bar|link|tab|error|message|warning|say|says|"
                     r"likha|esc|escape|space|backspace|arrow|key|page)\b", re.I),
    "ask_docs": re.compile(r"\b(?:according|as per|going by|documents?|docs|files|agreement|lease|deed|contract|bill|invoice|"
                           r"receipt|letter|payslip|slip|policy|insurance|ticket|pass|warranty|guarantee|statement|booking|"
                           r"resume|cv|pdfs?|papers|certificate|card|marksheet)\b", re.I),
}


def plausible(prog: Program, text: str) -> bool:
    for c in prog.calls:
        cue = _CUES.get(c.action) or _CUES.get((c.action, str(c.args.get("action", ""))))
        if cue is not None and not cue.search(text):
            return False
    return True


def slot_faithful(prog: Program, text: str) -> bool:
    """A free-text slot must be copied from what the user typed: whole words, nothing cut off.
    Catches a model that starts copying an unfamiliar name and stops early ("super machi" -> "sup")."""
    said = _words(text)
    joined = " " + " ".join(said) + " "
    if not plausible(prog, text):
        return False
    for call in prog.calls:
        if call.action == "open_url" and "url" in call.args and not url_faithful(str(call.args["url"]), text):
            return False
        for key in _TEXT_SLOTS.get(call.action, ()):
            if key not in call.args:
                continue
            got = _words(str(call.args[key]))
            if not got or " " + " ".join(got) + " " not in joined:
                return False      # not a whole-word span of the input (cut mid-word or invented)
    return True


_CLAUSE_END = {"and", "then", "aur", "phir", "also", "plus"}


def finish_question(prog: Program, text: str) -> Program:
    """A question about your documents is the whole sentence. If the model stopped copying early (at the full stop
    in "N. Lakshmi Dutt"), finish it from what you typed."""
    said = _words(text)
    for c in prog.calls:
        if c.action != "ask_docs" or "question" not in c.args or len(prog.calls) != 1:
            continue
        got = _words(str(c.args["question"]))
        for i in range(len(said)):
            if got and said[i:i + len(got)] == got and i + len(got) < len(said):
                tail = text.strip().rstrip("?").strip()
                head = re.search(re.escape(str(c.args["question"]).split()[0]), tail, re.I)
                c.args["question"] = tail[head.start():] if head else tail
                break
    return prog


def extend_cut_slots(prog: Program, text: str) -> Program | None:
    """The model read the request right but stopped copying a name mid-word ("lively" -> "live").
    Finish the name from what you typed: from where its copy starts to the end of that clause.
    Returns a repaired copy, or None if a slot can't be found in the text."""
    said = _words(text)
    out = []
    for call in prog.calls:
        keys = _TEXT_SLOTS.get(call.action, ())
        if len(keys) != 1 or keys[0] not in call.args or slot_faithful(Program([call]), text):
            out.append(call)
            continue
        key = keys[0]
        got = _words(str(call.args[key]))
        start = None
        for i in range(len(said)):
            window = said[i:i + len(got)]
            if len(window) == len(got) and window[:-1] == got[:-1] and window[-1].startswith(got[-1]):
                start = i
                break
        if start is None:
            return None
        end = start + len(got)
        while end < len(said) and said[end] not in _CLAUSE_END:
            end += 1
        words = [w for w in said[start:end] if w not in ("on", "youtube", "spotify", "please", "pls")] or said[start:end]
        new = Call(call.action, {**call.args, key: " ".join(words)})
        out.append(new)
    fixed = Program(out)
    return fixed if slot_faithful(fixed, text) else None


def repair_slots(prog: Program, text: str) -> Program | None:
    """If the rules read the same request and kept content words the model dropped, take the rules' slot.
    Returns the repaired program, or None if nothing needed repair."""
    ruled = rule_parse(text)
    if ruled is None or len(ruled.calls) != len(prog.calls):
        return None
    changed = False
    for mc, rc in zip(prog.calls, ruled.calls):
        if rc.action not in _TEXT_SLOTS:
            continue
        for key in _TEXT_SLOTS.get(mc.action, ()):
            if key not in mc.args or key not in rc.args:
                continue
            lost = set(_words(str(rc.args[key]))) - set(_words(str(mc.args[key]))) - _FILLER
            if lost:
                mc.args[key] = rc.args[key]
                changed = True
    return prog if changed else None


_FILE_OPS = {"move_files", "copy_files", "delete_files", "list_files"}
_NEW_FOLDER = re.compile(r"\b(?:in)?to (?:a |an )?new folder(?: called| named)? ['\"]?([\w .-]+?)['\"]?\s*$", re.I)


_SUBPATH = re.compile(r"\b([A-Za-z][\w]*)[\\/]+([\w][\w .\-]*(?:[\\/]+[\w][\w .\-]*)*)", re.I)


def repair_subfolder(prog: Program, text: str) -> Program:
    """'move this to documents\\pdfs' -> dest Documents\\PDFs (models trained on single folders keep only
    "Documents", and may read "pdfs" as a file kind)."""
    m = _SUBPATH.search(text)
    if not m:
        return prog
    head, tail = m.group(1), m.group(2).strip(" .")
    for call in prog.calls:
        if call.action not in ("move_files", "copy_files") or "dest" not in call.args:
            continue
        dest = str(call.args["dest"])
        if dest.lower() == head.lower():
            call.args["dest"] = f"{dest}\\{tail}"
            ext = str(call.args.get("ext", "")).lower()
            if ext and ext in tail.lower() and ext not in text.lower().replace(tail.lower(), ""):
                del call.args["ext"]                    # "pdfs" was the folder's name, not a filter
    return prog


def repair_file_kind(prog: Program, text: str) -> Program:
    """Never act on every file when the user named a type. Older models don't know categories:
    'move all video files in downloads' -> add ext=video (mp4, mkv, mov, ...). Also 'to a new folder X'."""
    from .. import filetypes
    from .rule_parser import _ext
    ops = [c for c in prog.calls if c.action in _FILE_OPS]
    if len(ops) != 1:                               # chained commands: can't tell which clause a type belongs to
        return prog
    call = ops[0]
    single = _ext(filetypes.object_words(text))
    cat = filetypes.category_in(text)
    have = str(call.args["ext"]) if "ext" in call.args else None
    if have is None and (single or cat):
        call.args["ext"] = Ident(single or cat)
    elif have and cat and not single and have in filetypes.CATEGORIES.get(cat, set()):
        call.args["ext"] = Ident(cat)                # said "videos", model picked just "mp4"
    m = _NEW_FOLDER.search(text)
    if m and call.action in ("move_files", "copy_files") and "new_folder" not in call.args:
        call.args.pop("dest", None)
        call.args["new_folder"] = m.group(1).strip()
    return prog


class Brain:
    def __init__(self, checkpoint: Path | None = None, tokenizer: Path | None = None,
                 min_confidence: float = 0.55, prefer: str = "auto", budget_s: float | None = None,
                 background: bool = False):
        """background=True: load the model in a thread so Jarvis shows up at once (phase 41); commands in the
        first moment wait up to a few seconds for it, then use the rules."""
        import threading
        self._args = (checkpoint, tokenizer, min_confidence, prefer)
        self.budget_s = budget_s
        self.last_detail: dict = {"conf": None, "alts": []}
        self._stamp = self._files_stamp()
        self._ready = threading.Event()
        self.model, self.backend = None, "loading"
        if background:
            def load():
                try:
                    self._load(*self._args)
                except Exception as e:
                    log.warning("intent model failed to load: %s", e)
                    self.model, self.backend = None, "rules"
                finally:
                    self._ready.set()
            threading.Thread(target=load, daemon=True, name="load-intent-model").start()
        else:
            self._load(*self._args)
            self._ready.set()

    def _files_stamp(self) -> tuple:
        checkpoint, tokenizer = self._args[0], self._args[1]
        if not tokenizer:
            return ()
        d = (checkpoint or tokenizer).parent
        out = []
        for name in ("intent_onnx.json", "intent.pt", "intent_encoder.int8.onnx"):
            try:
                out.append((d / name).stat().st_mtime)
            except OSError:
                out.append(None)
        return tuple(out)

    def maybe_reload(self) -> bool:
        """The self-improving loop (or a rollback) swapped the model files: load the new model, no restart."""
        stamp = self._files_stamp()
        if stamp == self._stamp:
            return False
        self._stamp = stamp
        old_model, old_backend = self.model, self.backend
        try:
            self._load(*self._args)
            log.info("switched to the updated intent model (%s)", self.backend)
            return True
        except Exception as e:
            self.model, self.backend = old_model, old_backend
            log.warning("couldn't load the updated model (%s); keeping the previous one", e)
            return False

    def _load(self, checkpoint, tokenizer, min_confidence, prefer):
        self.model = None
        self.backend = "rules"
        if not (tokenizer and tokenizer.exists()):
            return
        ckpt_dir = (checkpoint or tokenizer).parent
        enc, dec = ckpt_dir / "intent_encoder.onnx", ckpt_dir / "intent_decoder.onnx"
        if prefer in ("auto", "onnx") and enc.exists() and dec.exists():
            try:
                from .onnx_parser import ONNXParser
                self.model = ONNXParser(enc, dec, tokenizer, min_confidence=min_confidence)
                self.backend = "onnx"
                log.info("intent model loaded (ONNX) from %s", ckpt_dir)
                return
            except Exception as e:
                log.warning("ONNX model unavailable (%s); trying PyTorch", e)
        if prefer in ("auto", "torch") and checkpoint and checkpoint.exists():
            try:
                from .model_parser import ModelParser
                self.model = ModelParser(checkpoint, tokenizer, min_confidence=min_confidence)
                self.backend = "torch"
                log.info("intent model loaded (PyTorch) from %s", checkpoint)
            except Exception as e:  # torch missing, bad checkpoint, ...
                log.warning("intent model unavailable (%s); using rules only", e)

    # ------------------------------------------------------------ what the loaded model has learned
    def knows(self, what: str) -> bool:
        """True if the model was trained on this action ('briefing') or feature ('file_categories').
        Models trained before this was recorded know none of the newer things, so rules cover those."""
        k = getattr(self.model, "knows", None) if self.model is not None else None
        return bool(k) and (what in k.get("actions", []) or what in k.get("features", []))

    def _post(self, prog: Program, text: str) -> Program:
        """Hand-written repairs, only for what the model hasn't learned."""
        if not self.knows("file_categories"):
            prog = repair_file_kind(prog, text)
        if not self.knows("play_modes"):
            prog = upgrade_play(prog, text)
        if not self.knows("subfolders"):
            prog = repair_subfolder(prog, text)
        if not self.knows("memory_filters"):
            from ..memory.query import repair as memory_repair
            prog = memory_repair(prog, text)
        return prog

    def resolve(self, text: str) -> tuple[Program | None, str]:
        """(program, how it was understood). self.last_detail keeps the model's confidence and runner-up
        readings for real-usage learning (phase 39)."""
        self.last_detail = {"conf": None, "alts": []}
        if not self._ready.wait(timeout=4.0):           # still loading right after start-up: rules for now
            ruled = rule_parse(text.strip())
            return ruled, "rules (model still loading)" if ruled is not None else "unparsed"
        self.maybe_reload()
        text = text.strip()
        if not text:
            return None, "empty"
        try:
            return parse(text), "dsl"
        except DSLError:
            pass
        # System-control actions (phase 5) are matched by precise rules first, so they work even with a
        # model trained before they existed. After retraining, the model and the rules agree.
        ruled_first = rule_parse(text)
        from ..context import uses_refs
        if ruled_first is not None and uses_refs(ruled_first) and not self.knows("context_refs"):
            return ruled_first, "rules (model not trained on this yet)"     # phase 38: this / these / here
        if ruled_first is not None and any(c.action in RULES_FIRST and not self.knows(c.action)
                                           or (c.action, str(c.args.get("action", ""))) in NEW_VALUES
                                           and not self.knows(NEW_VALUES[(c.action, str(c.args.get("action", "")))])
                                           for c in ruled_first.calls):
            return ruled_first, "rules (model not trained on this yet)"
        model_unknown = None
        if self.model is not None:
            try:
                prog, conf = self.model.parse(text, budget_s=self.budget_s) if self.budget_s else self.model.parse(text)
            except TypeError:                            # a parser without a time budget (PyTorch / tests)
                prog, conf = self.model.parse(text)
            if getattr(self.model, "timed_out", False):  # phase 41: too slow this time -> rules answer
                from ..perf import PERF
                PERF.timeouts += 1
                ruled = rule_parse(text)
                if ruled is not None:
                    return ruled, "rules (model over its time budget)"
            self.last_detail = {"conf": conf, "alts": list(getattr(self.model, "last_alts", []) or [])[:4]}
            if prog is not None and not plausible(prog, text):
                # The model added an action your words don't hint at: the rules' reading, else drop the extra
                ruled = rule_parse(text)
                if ruled is not None and slot_faithful(ruled, text):
                    return self._post(ruled, text), "rules (model added something you didn't ask for)"
                kept = [c for c in prog.calls if plausible(Program([c]), text)]
                prog = Program(kept) if kept else parse("unknown()")
            if prog is not None:
                prog = finish_question(prog, text)
                gave_up = any(c.action in ("unknown", "unsupported") for c in prog.calls)
                if not gave_up:
                    if not slot_faithful(prog, text):
                        ruled = rule_parse(text)
                        if ruled is not None and slot_faithful(ruled, text) and len(ruled.calls) >= len(prog.calls):
                            return self._post(ruled, text), "rules (model's reading didn't match your words)"
                        finished = extend_cut_slots(prog, text)        # keep the model's reading, finish the name
                        if finished is not None:
                            return self._post(finished, text), f"model {conf:.0%} + name finished"
                        if ruled is not None and slot_faithful(ruled, text):
                            return self._post(ruled, text), "rules (model's reading didn't match your words)"
                        if any(c.action == "open_url" for c in prog.calls):     # never open a made-up address
                            return parse("unknown()"), f"model {conf:.0%} invented a web address"
                    fixed = repair_slots(prog, text)
                    if fixed is not None:
                        return self._post(fixed, text), f"model {conf:.0%} + name check"
                    return self._post(prog, text), f"model {conf:.0%}"
                # The model says it can't: a newer rule may know better (e.g. actions added after it was trained)
                ruled = rule_parse(text)
                if ruled is not None and not any(c.action in ("unknown", "unsupported") for c in ruled.calls):
                    return ruled, "rules"
                if str(prog) != "unknown()":
                    return self._post(prog, text), f"model {conf:.0%}"
                model_unknown = (prog, f"model {conf:.0%}")
        prog = rule_parse(text)
        if prog is not None:
            return prog, "rules (model unsure)" if self.model is not None else "rules (no model)"
        if model_unknown:
            return model_unknown       # model is confident this is out of scope -> polite decline
        return None, "unparsed"
