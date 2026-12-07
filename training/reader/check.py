"""Ask the document reader your own questions about your own files and see what it gets right.

    python -m training.reader.check                       (uses data/my_doc_questions.jsonl)

Each line of data/my_doc_questions.jsonl: {"q": "how old is N. Lakshmi Dutt", "a": "83 years"}  ("a": null = the
answer is in none of your files). It runs exactly what Jarvis runs: your index, the meaning search if it's on, the
reader and its confidence cut-off. data/ is not uploaded anywhere: the questions stay on this PC.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path


def main(argv=None) -> int:
    for stream in (sys.stdout, sys.stderr):               # Windows consoles can't print "₹": never crash on a sample
        try:
            stream.reconfigure(errors="replace")
        except (AttributeError, ValueError):
            pass
    from jarvis import docqa
    from jarvis.config import Config
    from jarvis.memory import index as MI
    path = Path(argv[0]) if argv else Path("data/my_doc_questions.jsonl")
    if not path.exists():
        print(f"Write your questions to {path} first, one per line: " + '{"q": "...", "a": "expected answer"}')
        return 2
    cfg = Config.load(None)
    ck = Path(__file__).resolve().parents[2] / "checkpoints"
    idx = MI.get(cfg.data_dir)
    emb = None
    if cfg.memory_meaning:
        from jarvis.memory.meaning import get_embedder
        emb = get_embedder(ck, searching=True)
    reader = docqa.Reader.load(ck, require_ready=False)
    if reader is None:
        print("No trained reader yet: run train_reader.bat")
        return 2
    right = shown_wrong = 0
    rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    for r in rows:
        ps = docqa.find_passages(r["q"], idx, emb)
        found = r["a"] is None or any(r["a"].lower() in p.text.lower() for p in ps)
        raw = reader.answer(r["q"], ps, gate=False) if ps else None
        shown = reader.answer(r["q"], ps) if ps else None
        ok = (shown is None) if r["a"] is None else (shown is not None and r["a"].lower() in shown[0].lower())
        wrong = shown is not None and not ok
        right += ok
        shown_wrong += wrong
        mark = "OK   " if ok else "WRONG" if wrong else "QUOTE"
        guess = f"{raw[0]!r} ({raw[2]:.2f} sure)" if raw else "not here"
        print(f"{mark} {r['q'][:60]:60} reader: {guess:40} expected: {r['a']}"
              + ("" if found else "   [the passage didn't contain it: search problem]"))
    print(f"\n{right}/{len(rows)} right; {shown_wrong} wrong answers shown (QUOTE = it showed the passage instead)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
