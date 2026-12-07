"""Phase 36: answers from your documents.

"when is the rent due in my rent agreement" -> find the passages in your indexed files that the question is about,
let the reader (Jarvis-LM, fine-tuned by train_reader.bat) copy the answer out of them, and say where it is.
Before the reader is trained (or when it isn't sure) Jarvis shows the most relevant passage instead. An answer is
only ever shown if it appears word for word in your document.
"""
from __future__ import annotations

import os
from pathlib import Path

from .base import ActionResult, Ctx

CHECKPOINTS = Path(__file__).resolve().parents[2] / "checkpoints"


def _row(p) -> dict:
    try:
        mtime = os.path.getmtime(p.path)
    except OSError:
        mtime = 0
    return {"title": p.title, "path": p.path, "source": "file", "ext": os.path.splitext(p.path)[1].lstrip(".").lower(),
            "mtime": mtime, "snippet": (f"page {p.page}: " if p.page else "") + p.text[:160], "screenshot": None,
            "page": p.page}


def _catch_up(idx, config, older_than_s: float = 120, budget_s: float = 6) -> dict | None:
    """The indexer reads new files every 20 minutes; before answering, read any added since (a quick look, at most
    a few seconds: only new or changed files are opened)."""
    import time
    if time.time() - idx.last_crawl() < older_than_s:
        return None
    roots = []
    for name in getattr(config, "memory_folders", []) or []:
        try:
            p = config.resolve_folder(name)
        except Exception:
            continue
        if p.is_dir() and p not in roots:
            roots.append(p)
    try:
        return idx.crawl(roots, budget_s=budget_s) if roots else None
    except Exception:
        return None


def ask_docs(args: dict, ctx: Ctx, dry_run: bool) -> ActionResult:
    from .. import docqa
    question = str(args["question"]).strip()
    if dry_run:
        return ActionResult(f"Will look for the answer in your documents: {question}", kind="docs",
                            data={"op": "dry", "question": question})
    from ..memory import index as MI
    idx = MI.get(ctx.config.data_dir)
    emb = None
    if ctx.config.memory_meaning:
        from ..memory.meaning import get_embedder
        emb = get_embedder(CHECKPOINTS, searching=True)
    _catch_up(idx, ctx.config)                          # a file you saved a minute ago counts too
    passages = docqa.find_passages(question, idx, emb)
    base = {"question": question, "indexed": idx.count()}
    if not passages:
        empty = not (base["indexed"] or {}).get("files")
        return ActionResult("No document mentions that", kind="docs", data={**base, "op": "indexing" if empty else "not_found"})
    rows = [_row(p) for p in passages]
    reader = docqa.get_reader(Path(getattr(ctx.config, "reader_dir", "") or CHECKPOINTS))
    got = reader.answer(question, passages) if reader is not None else None
    if got is not None:
        text, p, conf = got
        rows.sort(key=lambda r: r["path"] != p.path)
        return ActionResult(f"{text} (from {p.title}{f', page {p.page}' if p.page else ''})", [p.title], kind="docs",
                            data={**base, "op": "answer", "answer": text, "title": p.title, "page": p.page,
                                  "path": p.path, "conf": conf, "results": rows})
    best = passages[0]
    return ActionResult(f"Closest passage in {best.title}", [best.title], kind="docs",
                        data={**base, "op": "passage", "title": best.title, "page": best.page, "path": best.path,
                              "excerpt": docqa.excerpt(question, best.text, title=best.title), "reader": reader is not None,
                              "results": rows})
