"""Turning speech recognition's letter probabilities into words, steered toward what you say to Jarvis.

The recogniser hears letters (CTC). A small word model of commands (built from Jarvis's own training sentences and
your apps, folders and contacts) rescores whole words as they form, so "open spotify" beats "open spot if I". Words
it has never seen (a new song's name) are still allowed, at a cost.
"""
from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

NEG = -1e30


def greedy(logprobs: np.ndarray, vocab: str) -> str:
    best = logprobs.argmax(axis=1)
    out, prev = [], -1
    for b in best:
        if b != prev and b != 0:
            out.append(vocab[b])
        prev = b
    return " ".join("".join(out).split())


class WordLM:
    """Interpolated bigram with absolute discounting; <s> starts a sentence."""

    def __init__(self, uni: dict[str, float], bi: dict[str, dict[str, float]], lam: dict[str, float], unk: float = -9.0):
        self.uni, self.bi, self.lam, self.unk = uni, bi, lam, unk

    @classmethod
    def build(cls, sentences, extra_words=(), d: float = 0.7, min_count: int = 2) -> "WordLM":
        uc, bc = Counter(), defaultdict(Counter)
        for s in sentences:
            ws = ["<s>"] + s.split() + ["</s>"]
            uc.update(ws[1:])
            for a, b in zip(ws, ws[1:]):
                bc[a][b] += 1
        for w in extra_words:                                    # your apps, folders, contacts: always words
            for x in w.lower().split():
                uc[x] += 5
        total = sum(uc.values()) or 1
        uni = {w: math.log(c / total) for w, c in uc.items() if c >= min_count or c >= 5}
        bi, lam = {}, {}
        for a, nexts in bc.items():
            n = sum(nexts.values())
            kept = {b: c for b, c in nexts.items() if c >= min_count}
            if not kept:
                continue
            bi[a] = {b: math.log(max(c - d, 1e-6) / n) for b, c in kept.items()}
            lam[a] = math.log(max(1e-6, d * len(kept) / n + (n - sum(kept.values())) / n))
        return cls(uni, bi, lam)

    def score(self, prev: str, word: str) -> float:
        p_uni = self.uni.get(word, self.unk)
        if prev in self.bi:
            lam = self.lam.get(prev, 0.0)
            back = lam + p_uni
            direct = self.bi[prev].get(word)
            return max(direct, back) if direct is not None else back
        return p_uni

    def to_json(self) -> dict:
        return {"uni": self.uni, "bi": self.bi, "lam": self.lam, "unk": self.unk}

    @classmethod
    def from_json(cls, d: dict) -> "WordLM":
        return cls(d["uni"], d["bi"], d["lam"], d.get("unk", -9.0))

    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps(self.to_json()), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "WordLM | None":
        p = Path(path)
        return cls.from_json(json.loads(p.read_text(encoding="utf-8"))) if p.exists() else None

    def add_words(self, words) -> None:
        for w in words:
            for x in str(w).lower().split():
                self.uni[x] = max(self.uni.get(x, self.unk), -7.0)


def _lse(a: float, b: float) -> float:
    if a == NEG:
        return b
    if b == NEG:
        return a
    m = max(a, b)
    return m + math.log(math.exp(a - m) + math.exp(b - m))


def beam_search(logprobs: np.ndarray, vocab: str, lm: WordLM | None = None, beam: int = 12, alpha: float = 0.5,
                beta: float = 1.5, prune: float = -10.0) -> str:
    """CTC prefix beam search. Each finished word adds alpha * LM score + beta (a bonus per word, so the LM's
    preference for fewer words doesn't drop real ones)."""
    space = vocab.index(" ")
    # prefix -> (p_blank, p_nonblank, lm_total, last_word_start)
    beams: dict[str, tuple[float, float, float]] = {"": (0.0, NEG, 0.0)}

    def word_lm(prefix: str, finished_word_end: bool) -> float:
        if lm is None:
            return 0.0
        words = prefix.split()
        if not words:
            return 0.0
        w = words[-1]
        prev = words[-2] if len(words) > 1 else "<s>"
        return alpha * lm.score(prev, w) + beta

    for t in range(len(logprobs)):
        row = logprobs[t]
        cand = [i for i in np.argsort(-row)[:beam] if row[i] > prune] or [int(row.argmax())]
        nxt: dict[str, list[float]] = {}

        def add(prefix, pb, pnb, lmv):
            cur = nxt.get(prefix)
            if cur is None:
                nxt[prefix] = [pb, pnb, lmv]
            else:
                cur[0], cur[1] = _lse(cur[0], pb), _lse(cur[1], pnb)
        for prefix, (pb, pnb, lmv) in beams.items():
            total = _lse(pb, pnb)
            for i in cand:
                p = float(row[i])
                if i == 0:                                          # blank
                    add(prefix, total + p, NEG, lmv)
                    continue
                c = vocab[i]
                last = prefix[-1] if prefix else None
                if i == space:
                    if not prefix or last == " ":                   # a leading or second space adds nothing
                        add(prefix, total + p, NEG, lmv)
                        continue
                    new = prefix + " "
                    add(new, NEG, total + p, lmv + word_lm(prefix, True))
                    continue
                new = prefix + c
                if c == last:
                    add(new, NEG, pb + p, lmv)                     # a repeat needs a blank between
                    add(prefix, NEG, pnb + p, lmv)
                else:
                    add(new, NEG, total + p, lmv)
        scored = sorted(nxt.items(), key=lambda kv: -(_lse(kv[1][0], kv[1][1]) + kv[1][2]))[:beam]
        beams = {k: (v[0], v[1], v[2]) for k, v in scored}

    def final(item):
        prefix, (pb, pnb, lmv) = item
        tail = 0.0 if not prefix or prefix.endswith(" ") else word_lm(prefix, True)
        end = alpha * lm.score(prefix.split()[-1], "</s>") if (lm and prefix.split()) else 0.0
        return _lse(pb, pnb) + lmv + tail + end
    best = max(beams.items(), key=final)[0]
    return " ".join(best.split())
