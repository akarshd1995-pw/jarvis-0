"""Answers from your documents (phase 36): the reading format shared by the trainer and the runtime.

    <bos> D: rent_agreement.pdf <sep> ...passage... <sep> [D: second doc <sep> ... <sep>] Q: when is rent due <sep> A: the 5th of every month <eos>

The answer is copied from a passage, word for word; when the passages don't hold it, the answer is "[none]".
The runtime checks every answer really appears in a passage before showing it, so the reader can't invent one.
"""
from __future__ import annotations

import re

NONE = "[none]"
MAX_PASSAGE_CHARS = 1400          # all passages together (about 350 tokens)


def encode_reading(tok, passages: list[tuple[str, str]], question: str, answer: str | None = None,
                   open_answer: bool = False) -> tuple[list[int], list[int]]:
    """(ids, mask): mask is 1 on the answer tokens and the end marker (the only part the reader learns to say)."""
    from training.tokenizer import BOS, EOS, SEP
    ids = [BOS]
    for title, text in passages:
        ids += tok.encode(f"D: {title}") + [SEP] + tok.encode(text) + [SEP]
    ids += tok.encode("Q: " + question.strip()) + [SEP] + tok.encode("A: ")
    mask = [0] * len(ids)
    if not open_answer:
        ans = tok.encode((answer or NONE).strip()) + [EOS]
        ids += ans
        mask += [1] * len(ans)
    return ids, mask


def norm(s: str) -> str:
    s = s.lower().replace("₹", "rs ").replace("₹", "rs ")
    s = re.sub(r"[^\w\s./:,-]", " ", s)
    s = re.sub(r"[.,:;/-]+(?=\s|$)", " ", s)          # punctuation that ends a word ("2026-11-22." / "Rs.")
    return " ".join(s.split()).strip(" .,:;-")


def found_in(answer: str, passages: list[str]) -> int | None:
    """Index of the passage that holds the answer word for word (case and spacing aside), or None."""
    a = norm(answer)
    if not a:
        return None
    for i, p in enumerate(passages):
        if f" {a} " in f" {norm(p)} ":
            return i
    return None


def f1(pred: str, gold: str) -> float:
    p, g = norm(pred).split(), norm(gold).split()
    if not p or not g:
        return float(p == g)
    common = sum(min(p.count(w), g.count(w)) for w in set(p))
    if not common:
        return 0.0
    prec, rec = common / len(p), common / len(g)
    return 2 * prec * rec / (prec + rec)
