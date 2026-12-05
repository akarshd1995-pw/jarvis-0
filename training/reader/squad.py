"""SQuAD 2.0 (CC BY-SA 4.0) as extra reading practice for the document reader. Optional: if it can't be
downloaded, the reader trains on the generated personal documents alone.

Each question becomes one example in the reader's format: a window of the article (at most MAX_PASSAGE_CHARS) that
holds the answer, or, for the ~50k unanswerable questions, any window (answer "[none]").
"""
from __future__ import annotations

import json
import random
import urllib.request
from pathlib import Path

from jarvis.nlg.readfmt import MAX_PASSAGE_CHARS

URLS = {"train": "https://rajpurkar.github.io/SQuAD-explorer/dataset/train-v2.0.json",
        "dev": "https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json"}


def download(folder: Path, opener=urllib.request.urlopen) -> dict[str, Path]:
    folder.mkdir(parents=True, exist_ok=True)
    out = {}
    for split, url in URLS.items():
        dest = folder / f"squad-{split}-v2.0.json"
        if not dest.exists():
            print(f"downloading SQuAD 2.0 {split} ...", flush=True)
            with opener(urllib.request.Request(url, headers={"User-Agent": "jarvis-0"}), timeout=120) as r:
                data = r.read()
            tmp = dest.with_suffix(".part")
            tmp.write_bytes(data)
            tmp.replace(dest)
        out[split] = dest
    return out


def window(context: str, start: int | None, length: int | None, rng: random.Random,
           max_chars: int = MAX_PASSAGE_CHARS) -> tuple[str, int | None]:
    """A piece of the article no longer than max_chars that keeps the answer (if any) whole, cut at word edges."""
    if len(context) <= max_chars:
        return context, start
    if start is None:
        a = rng.randrange(0, len(context) - max_chars)
    else:
        lo = max(0, start + length - max_chars)
        hi = min(start, len(context) - max_chars)
        a = rng.randint(lo, max(lo, hi))
    b = a + max_chars
    while a > 0 and context[a - 1] not in " \n":
        a += 1
    while b < len(context) and context[b - 1] not in " \n":
        b -= 1
    piece = context[a:b]
    return piece, (start - a if start is not None else None)


def examples(path: Path, seed: int = 7, limit: int | None = None) -> list[dict]:
    """SQuAD questions as reader examples: {"passages": [[title, text]], "question", "answer" or None}."""
    rng = random.Random(seed)
    data = json.loads(Path(path).read_text(encoding="utf-8"))["data"]
    out = []
    for art in data:
        title = art["title"].replace("_", " ")
        for para in art["paragraphs"]:
            ctx = para["context"]
            for qa in para["qas"]:
                ans = qa.get("answers") or []
                if qa.get("is_impossible") or not ans:
                    text, _ = window(ctx, None, None, rng)
                    out.append({"passages": [[title, text]], "question": qa["question"], "answer": None})
                else:
                    a = ans[0]
                    text, s = window(ctx, a["answer_start"], len(a["text"]), rng)
                    if s is None or text[s:s + len(a["text"])] != a["text"]:
                        continue
                    out.append({"passages": [[title, text]], "question": qa["question"], "answer": a["text"]})
                if limit and len(out) >= limit:
                    return out
    return out
