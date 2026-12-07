"""The names you use (apps, projects, folders, your own aliases), as words speech recognition should expect."""
from __future__ import annotations

import re
from pathlib import Path


def personal_words(data_dir: Path) -> list[str]:
    try:
        from ..vocab import Vocab
        d = Vocab.load(data_dir).data
    except Exception:
        return []
    names: list[str] = []
    for key in ("apps", "projects", "folders", "aliases"):
        v = d.get(key) or {}
        items = v if isinstance(v, list) else list(v.keys())
        for x in items:
            if isinstance(x, dict):
                x = x.get("name", "")
            names.append(str(x))
    out = []
    for n in names:
        t = " ".join(re.sub(r"[^a-z' ]+", " ", n.lower()).split())
        if t and len(t) < 40:
            out.append(t)
    return sorted(set(out))
