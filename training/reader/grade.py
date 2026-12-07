"""Grade the document reader through the runtime Jarvis uses (NumPy; no PyTorch needed).

    python -m training.reader.grade

On documents and layouts it never trained on (and SQuAD dev questions, if downloaded):
- exact: the answer matches the document's words exactly; f1: word overlap (partial credit);
- abstain: when the passages don't hold the answer, it says so;
- false: it answered although the passages don't hold the answer (the dangerous one).
reader.json gets ready=true only if exact, abstain and false clear the bar.
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

BAR = {"exact": 0.65, "abstain": 0.7, "false_max": 0.25}


def calibrate(confs: list[tuple[float, bool]], want: float = 0.9) -> dict:
    """The lowest confidence at which at least `want` of the answers shown would be right (Jarvis quotes a passage
    below it), and how many answers would still be shown."""
    if not confs:
        return {"show_at": 0.85, "shown_right": None, "shown": 0.0}
    pts = sorted(confs, key=lambda c: -c[0])
    best = None
    right = 0
    for k, (c, ok) in enumerate(pts, 1):
        right += ok
        if right / k >= want:
            best = (c, right / k, k / len(pts))
    if best is None:
        return {"show_at": 0.99, "shown_right": None, "shown": 0.0}
    return {"show_at": round(max(0.5, min(0.99, best[0])), 3), "shown_right": round(best[1], 3), "shown": round(best[2], 3)}


def grade(folder: Path, docs_test: Path, squad_dev: Path | None = None, n: int = 200, n_squad: int = 100,
          seed: int = 3) -> tuple[dict, list[str]]:
    from jarvis.docqa import Passage, Reader
    from jarvis.nlg.readfmt import f1, norm
    reader = Reader.load(folder, require_ready=False)
    rows = [json.loads(line) for line in open(docs_test, encoding="utf-8")]
    random.Random(seed).shuffle(rows)
    rows = rows[:n]
    if squad_dev and Path(squad_dev).exists():
        from training.reader.squad import examples
        sq = examples(squad_dev, seed=seed)
        random.Random(seed).shuffle(sq)
        rows += [dict(r, kind="squad") for r in sq[:n_squad]]
    from datagen.generate_docs_qa import HELD_DOCS
    stats = {"docs": [0, 0, 0.0], "squad": [0, 0, 0.0]}           # answerable: n, exact, f1
    split = {"new_types": [0, 0], "new_layouts": [0, 0]}         # documents never trained on: n, exact
    why = {"said_not_here": 0, "not_in_document": 0, "wrong_words": 0}   # how answerable questions were missed
    abst, abst_n, false = 0, 0, 0
    samples = []
    confs: list[tuple[float, bool]] = []                        # (how sure, right) for every answer it gave
    for r in rows:
        ps = [Passage(t, "", x, None, 1.0) for t, x in r["passages"]]
        before = dict(reader.stats)
        got = reader.answer(r["question"], ps, gate=False)
        if got is not None and group == "docs":
            confs.append((got[2], r["answer"] is not None and norm(got[0]) == norm(r["answer"])))
        said = got[0] if got else None
        group = "squad" if r.get("kind") == "squad" else "docs"
        if r["answer"] is not None and group == "docs":
            right = said is not None and norm(said) == norm(r["answer"])
            g = split["new_types" if r.get("kind") in HELD_DOCS else "new_layouts"]
            g[0] += 1
            g[1] += right
            if not right:
                why["said_not_here" if reader.stats["none"] > before.get("none", 0) else
                    "not_in_document" if reader.stats["unverified"] > before.get("unverified", 0) else "wrong_words"] += 1
        if r["answer"] is None:
            abst_n += 1
            abst += said is None
            false += said is not None
        else:
            s = stats[group]
            s[0] += 1
            s[1] += said is not None and norm(said) == norm(r["answer"])
            s[2] += f1(said or "", r["answer"])
        if len(samples) < 14:
            samples.append(f"Q: {r['question']}\n   gold: {r['answer']}\n   said: {said}")
    d, q = stats["docs"], stats["squad"]
    res = {"exact": round(d[1] / max(1, d[0]), 3), "f1": round(d[2] / max(1, d[0]), 3),
           "abstain": round(abst / max(1, abst_n), 3), "false": round(false / max(1, abst_n), 3),
           "squad_exact": round(q[1] / q[0], 3) if q[0] else None, "squad_f1": round(q[2] / q[0], 3) if q[0] else None,
           "graded": len(rows), "ms_per_answer": reader.stats["ms"],
           "exact_new_types": round(split["new_types"][1] / max(1, split["new_types"][0]), 3),
           "exact_new_layouts": round(split["new_layouts"][1] / max(1, split["new_layouts"][0]), 3),
           "misses": why, "snapped": reader.stats.get("snapped", 0)}
    res.update(calibrate(confs))
    res["ready"] = res["exact"] >= BAR["exact"] and res["abstain"] >= BAR["abstain"] and res["false"] <= BAR["false_max"]
    return res, samples


def main(argv=None) -> int:
    for stream in (sys.stdout, sys.stderr):               # Windows consoles can't print "₹": never crash on a sample
        try:
            stream.reconfigure(errors="replace")
        except (AttributeError, ValueError):
            pass
    folder = Path("checkpoints")
    res, samples = grade(folder, Path("data/docqa/test.jsonl"), Path("data/squad/squad-dev-v2.0.json"))
    for s in samples:
        print(s)
    print(json.dumps(res, indent=1))
    meta = json.loads((folder / "reader.json").read_text(encoding="utf-8"))
    meta.update(ready=res["ready"], eval=res, show_at=res["show_at"])
    (folder / "reader.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return 0 if res["ready"] else 5


if __name__ == "__main__":
    sys.exit(main())
