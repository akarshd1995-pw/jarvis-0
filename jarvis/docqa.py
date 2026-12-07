"""Answers from your documents (phase 36).

    question -> memory search finds the files -> the best passages -> the reader writes the answer -> shown only if
    it appears word for word in a passage -> answer + the file (and page) it came from.

The reader is Jarvis-LM's pretrained base, fine-tuned to read (training/reader). It runs on the same NumPy decoder as
the chat model. Before it is trained, Jarvis shows the most relevant passage instead of an answer.
"""
from __future__ import annotations

import json
import logging
import math
import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .nlg.readfmt import MAX_PASSAGE_CHARS, NONE, encode_reading, found_in, snap

log = logging.getLogger(__name__)
_STOP = set("""a an the is are was were be been my me i you your our of in on at to for from with about by and or
what whats what's when where which who whom whose why how much many does do did can could should would will
tell show give according please jarvis there it its this that these those any some mein ka ki ke kya kab kitna hai
is mera meri""".split())
_PAGE = re.compile(r"\[\[p(\d+)\]\]")


@dataclass
class Passage:
    title: str
    path: str
    text: str
    page: int | None
    score: float


def keywords(question: str) -> list[str]:
    return list(dict.fromkeys(w for w in re.findall(r"[a-z0-9]+", question.lower()) if w not in _STOP and len(w) > 1))


def _tokens(body: str) -> list[tuple[str, int | None]]:
    out, page = [], None
    for w in body.split():
        m = _PAGE.fullmatch(w)
        if m:
            page = int(m.group(1))
            continue
        out.append((w, page))
    return out


def split_passages(body: str, words: int = 110, overlap: int = 30) -> list[tuple[str, int | None]]:
    """Windows of about 110 words (overlapping), each with the PDF page it starts on (if known)."""
    tokens = _tokens(body)
    out: list[tuple[str, int | None]] = []
    step = max(1, words - overlap)
    for i in range(0, max(1, len(tokens)), step):
        chunk = tokens[i:i + words]
        if not chunk:
            break
        out.append((" ".join(w for w, _ in chunk), chunk[0][1]))
        if i + words >= len(tokens):
            break
    return out


def _hit(word: str, keys: list[str]) -> float:
    return _which(word, keys)[1]


def _which(word: str, keys: list[str]) -> tuple[int, float]:
    """(index of the question word this document word matches, how well: 1 exact, 0.6 same stem) or (-1, 0)."""
    w = re.sub(r"[^a-z0-9]", "", word.lower())
    if not w:
        return -1, 0.0
    for i, k in enumerate(keys):
        if w == k:
            return i, 1.0
        if len(k) > 4 and w.startswith(k[:5]):
            return i, 0.6
    return -1, 0.0


_NUMBERISH = re.compile(r"\b(?:how much|how many|how long|amount|price|cost|total|kitna|kitni|kitne|number|when|date|"
                        r"deadline|due|expire|expiry|until|kab|time|pnr|id|old|age|year|years|pin|pincode|code)\b", re.I)
_DUE_WORDS = re.compile(r"\b(?:due|before|by the|payable|deadline|last date|pay by|on or before)\b", re.I)


def _wants_number(question: str) -> bool:
    return bool(_NUMBERISH.search(question))


def rank(question: str, docs: list[tuple[str, str, str]], top: int = 2, words: int = 110,
         step: int = 20) -> list[Passage]:
    """docs: [(title, path, body)] in search order. The passages most likely to hold the answer: windows of about
    110 words placed where your question's words are densest; the page is where those words are."""
    keys = keywords(question)
    wants_number = _wants_number(question)
    found: list[Passage] = []
    parsed = []
    for title, path, body in docs:
        tokens = _tokens(body)
        parsed.append((title, path, tokens, [_which(w, keys) for w, _ in tokens]))
    # a word few of these files contain ("Veritas") tells more than one most of them repeat ("tests")
    n = max(1, len(parsed))
    df = [sum(1 for *_, m in parsed if any(k == i for k, _ in m)) for i in range(len(keys))]
    weight = [1.0 + math.log(n / d) if d else 0.0 for d in df]
    for d_rank, (title, path, tokens, matches) in enumerate(parsed):
        title_words = set(re.findall(r"[a-z0-9]+", title.lower()))
        flags = [s for _, s in matches]
        best_for_doc = []
        for i in range(0, max(1, len(tokens) - words + step), step):
            win = flags[i:i + words]
            if not win:
                break
            got: dict[int, float] = {}
            for k, s in matches[i:i + words]:
                if k >= 0:
                    got[k] = max(got.get(k, 0.0), s)
            score = sum(weight[k] * s for k, s in got.items()) + 0.15 * min(6.0, sum(win))   # repeats count little
            pos = [j for j, f in enumerate(win) if f]
            if pos:                                                     # ties: the window with the match in its middle
                score -= abs(sum(pos) / len(pos) - len(win) / 2) / max(1, len(win))
            score += 0.5 * sum(1 for k in keys if k in title_words)
            text = " ".join(w for w, _ in tokens[i:i + words])
            if wants_number and re.search(r"\d", text):
                score += 0.5
            first = next((tokens[j][1] for j in range(i, i + len(win)) if flags[j]), tokens[i][1])
            best_for_doc.append(Passage(title, path, text, first, score - 0.15 * d_rank))
        best_for_doc.sort(key=lambda p: -p.score)
        kept: list[Passage] = []
        for p in best_for_doc:                                          # no two windows that mostly overlap
            if all(len(set(p.text.split()) & set(q.text.split())) < 0.5 * len(set(p.text.split())) for q in kept):
                kept.append(p)
            if len(kept) == top:
                break
        found += kept
    found.sort(key=lambda p: -p.score)
    picked, used = [], 0
    for p in found:
        if p.score <= 0 or len(picked) >= top:
            break
        if used + len(p.text) > MAX_PASSAGE_CHARS:
            p = Passage(p.title, p.path, p.text[: max(200, MAX_PASSAGE_CHARS - used)], p.page, p.score)
        picked.append(p)
        used += len(p.text)
        if used >= MAX_PASSAGE_CHARS:
            break
    return picked


from .filetypes import CATEGORIES as _CAT                                     # noqa: E402
READABLE = set(_CAT["document"]) | set(_CAT["image"]) | {"html", "htm", "eml", "msg", "log", ""} - {"csv"}


def find_passages(question: str, index, embedder=None, top: int = 2) -> list[Passage]:
    """Search your indexed files for the question and return the best passages."""
    q = " ".join(keywords(question)) or question
    # The word search's best files always get read: blended with the meaning search, files that merely look
    # alike (logs called "LOG.old" for "how old is ...") can push the right one out of the top few.
    hits = index.search(q, where="files", limit=8)
    if embedder is not None:
        hits += index.search(q, where="files", embedder=embedder, limit=8)
    hits = [h for h in hits if (h.ext or "").lower() in READABLE]          # documents, not logs or save files
    docs, seen = [], set()
    for h in hits:
        if h.path in seen:
            continue
        seen.add(h.path)
        body = index.body(h.path)
        if body:
            docs.append((h.title, h.path, body))
    return rank(question, docs, top)


# ------------------------------------------------------------------ the reader
class Reader:
    def __init__(self, decoder, tok, meta: dict | None = None):
        self.dec, self.tok, self.meta = decoder, tok, meta or {}
        self.stats = {"answers": 0, "none": 0, "unverified": 0, "ms": 0.0}

    @classmethod
    def load(cls, folder: Path, require_ready: bool = True) -> "Reader | None":
        from training.tokenizer import BPETokenizer
        from .nlg.chat import Decoder
        folder = Path(folder)
        meta_p, w_p, tok_p = folder / "reader.json", folder / "lm_reader.npz", folder / "lm_tokenizer.json"
        if not (meta_p.exists() and w_p.exists() and tok_p.exists()):
            return None
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        if require_ready and not meta.get("ready"):
            return None
        with np.load(w_p) as w:
            dec = Decoder(dict(w), meta["d_model"], meta["n_layer"], meta["n_head"], meta.get("rope_theta", 10000.0))
        return cls(dec, BPETokenizer.load(tok_p), meta)

    def read(self, question: str, passages: list[tuple[str, str]], max_new: int = 28) -> tuple[str, float]:
        """(the reader's answer, its average log-probability). Greedy: the most likely answer, no sampling."""
        from training.tokenizer import EOS, SEP
        ids, _ = encode_reading(self.tok, passages, question, open_answer=True)
        logits, cache = self.dec.forward(ids)
        out, lp = [], []
        for _ in range(max_new):
            z = logits.astype(np.float64)
            z -= z.max()
            p = np.exp(z)
            p /= p.sum()
            tok = int(np.argmax(p))
            if tok in (EOS, SEP):
                break
            out.append(tok)
            lp.append(math.log(max(p[tok], 1e-12)))
            logits, cache = self.dec.forward([tok], cache)
        return self.tok.decode(out).strip(), (sum(lp) / len(lp) if lp else 0.0)

    def answer(self, question: str, passages: list[Passage], gate: bool = True) -> tuple[str, Passage, float] | None:
        """The answer and the passage it is in, or None (not in these passages, not word for word, or - with gate -
        less sure than show_at: below it, at least one in ten shown answers would be wrong, so a passage is shown
        instead). show_at is chosen when the reader is graded; 0.85 until then."""
        t0 = time.perf_counter()
        try:
            text, lp = self.read(question, [(p.title, p.text) for p in passages])
            if not text or text.startswith(NONE[:4]):
                self.stats["none"] += 1
                return None
            i = found_in(text, [p.text for p in passages])
            if i is None:                                   # never show an answer the documents don't contain
                near = snap(text, [p.text for p in passages])
                if near is None:
                    self.stats["unverified"] += 1
                    return None
                i, text = near                              # its words, as the document has them
                self.stats["snapped"] = self.stats.get("snapped", 0) + 1
            conf = round(math.exp(lp), 3)
            # never below SHOW_AT: the grade's documents are easier than yours, so its cut-off can come out too low
            if gate and conf < max(SHOW_AT, float(self.meta.get("show_at", SHOW_AT))):
                self.stats["unsure"] = self.stats.get("unsure", 0) + 1
                return None
            self.stats["answers"] += 1
            return text, passages[i], conf
        finally:
            self.stats["ms"] = round((time.perf_counter() - t0) * 1000, 1)


SHOW_AT = 0.85            # 2026-12-06, your documents: every right answer was >= 0.88; wrong ones 0.47-0.76 (two higher)
_READER: dict = {}
_LOCK = threading.Lock()


def get_reader(folder: Path, require_ready: bool = True) -> Reader | None:
    """Loaded once (about 400 MB in memory), the first time you ask about your documents."""
    key = (str(folder), require_ready)
    with _LOCK:
        if key not in _READER:
            try:
                _READER[key] = Reader.load(folder, require_ready)
            except Exception as e:
                log.warning("couldn't load the document reader: %s", e)
                _READER[key] = None
        return _READER[key]


def excerpt(question: str, text: str, chars: int = 260, title: str = "") -> str:
    """The sentence(s) of a passage that best match the question, for showing when there is no exact answer.
    Words that only name the document ("rent agreement") count for little: every sentence of it is about that."""
    keys = keywords(question)
    named = set(re.findall(r"[a-z0-9]+", title.lower()))
    weight = {k: (0.2 if k in named else 1.0) for k in keys}
    number, due = _wants_number(question), bool(re.search(r"\b(?:due|deadline|last date|by when|kab tak)\b", question, re.I))
    when = bool(re.search(r"\b(?:when|date|dated|kab)\b", question, re.I))
    parts = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", _PAGE.sub("", text)) if s.strip()]
    if not parts:
        return ""

    def score(sent: str) -> float:
        got = 0.0
        for w in sent.split():
            w = w.lower().strip(".,:;()")
            got += max((_hit(w, [k]) * weight[k] for k in keys), default=0.0)
        if number and re.search(r"\d", sent):
            got += 0.8
        if due and _DUE_WORDS.search(sent):
            got += 0.8
        if when and re.search(r"\b(?:date|dated)\b", sent, re.I):
            got += 1.0
        return got

    scored = [(score(s), -i, s) for i, s in enumerate(parts)]
    best = max(scored)
    i = -best[1]
    out = parts[i]
    if len(out) > chars:                     # PDF text that runs on without full stops: the few words around the match
        w = out.split()
        size = 16
        windows = [(score(" ".join(w[k:k + size])) - 0.002 * k, -k) for k in range(0, max(1, len(w) - size + 1))]
        k = -max(windows)[1]
        return ("..." if k else "") + " ".join(w[k:k + size]) + ("..." if k + size < len(w) else "")
    if len(out) < chars // 2 and i + 1 < len(parts):
        out += " " + parts[i + 1]
    return out if len(out) <= chars else out[:chars].rsplit(" ", 1)[0] + "..."
