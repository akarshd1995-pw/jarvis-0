"""Smart file organizer (phase 9): where your files go, learned from where you already put them.

Placement model
    Trained from scratch on this PC, from two kinds of examples:
    - how your library is arranged already (invoices sitting in Documents\\Bills are examples of "invoice -> Bills");
    - every move you made through Jarvis (counted three times: you chose that place on purpose).
    It is a small naive-Bayes classifier over the words in a file's name and its type. A learned place is used only
    when the model is sure AND the file's own name words back it up (a .pdf alone never sends every PDF to Bills).
    Otherwise a file goes to a plain default (Downloads\\Documents, \\Images, \\Videos, ...).

Also here: perceptual hashes for duplicate photos (dHash: resized or re-saved copies match), and large old files.
"""
from __future__ import annotations

import json
import math
import os
import re
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from . import filetypes

LIBRARY = ("Documents", "Pictures", "Videos", "Music", "Desktop")
SKIP_DIRS = {"appdata", "node_modules", ".git", "venv", ".venv", "__pycache__", "site-packages", "$recycle.bin",
             "my games", "windowsapps", "obs", ".cache", "steamapps", "cache", "temp", "tmp", "jarvis-0"}
PARTIAL = (".crdownload", ".part", ".tmp", ".download", ".partial", ".opdownload", ".!ut")
FRESH_S = 10 * 60                     # touched in the last 10 minutes: may still be in use or downloading
MIN_EXAMPLES = 3
SURE = 0.7
ALPHA = 0.5                           # smoothing
WORD_WEIGHT = 2.0
DEFAULT_SUB = {"document": "Documents", "image": "Images", "video": "Videos", "audio": "Music", "archive": "Archives",
               "installer": "Installers", "code": "Code"}
_STOP = {"my", "your", "me", "the", "and", "for", "of", "to", "a", "an", "in", "on", "copy", "final", "new", "file", "untitled", "version",
         "download", "downloaded", "doc", "document", "v1", "v2", "v3", "img", "dsc", "dcim"}


def category(path: str | Path) -> str:
    ext = Path(path).suffix.lower().lstrip(".")
    return next((c for c, exts in filetypes.CATEGORIES.items() if ext in exts), "other")


def name_words(name: str) -> list[str]:
    """'Invoice_March-2026 (1).pdf' -> ['invoice', 'march']; camelCase and digits split, years and numbers dropped."""
    stem = Path(name).stem
    stem = re.sub(r"([a-z])([A-Z])", r"\1 \2", stem)
    words = re.findall(r"[a-zA-Z]{2,}", stem.lower())
    return [w for w in words if w not in _STOP][:12]


def features(name: str) -> list[str]:
    ext = Path(name).suffix.lower().lstrip(".")
    return [f"w:{w}" for w in dict.fromkeys(name_words(name))] + [f"x:{ext}", f"c:{category(name)}"]


# ------------------------------------------------------------------ the placement model
@dataclass
class Guess:
    dest: str                 # a folder label like "Documents\\Bills", or a full path
    p: float
    because: list[str]        # the name words that point there
    examples: int


class PlacementModel:
    def __init__(self):
        self.class_n: Counter = Counter()                      # dest -> weighted examples
        self.feat: dict[str, Counter] = defaultdict(Counter)   # dest -> feature counts
        self.vocab: set[str] = set()
        self.ext_dest: dict[str, Counter] = defaultdict(Counter)
        self.trained_at = 0.0
        self.examples = 0

    def add(self, name: str, dest: str, weight: int = 1) -> None:
        f = features(name)
        self.class_n[dest] += weight
        for x in f:
            self.feat[dest][x] += weight
            self.vocab.add(x)
        self.ext_dest[f[-2]][dest] += weight
        self.examples += 1

    def guess(self, name: str) -> Guess | None:
        """Where this file probably goes, if the model is sure and the name backs it up."""
        f = features(name)
        classes = [d for d, n in self.class_n.items() if n >= MIN_EXAMPLES]
        if len(classes) < 1:
            return None
        total = sum(self.class_n[d] for d in classes)
        v = len(self.vocab) + 1
        scores = {}
        for d in classes:
            denom = sum(self.feat[d].values()) + ALPHA * v
            s = math.log(self.class_n[d] / total)
            for x in f:                                   # name words say more than the type every PDF shares
                s += (WORD_WEIGHT if x.startswith("w:") else 1.0) * math.log((self.feat[d][x] + ALPHA) / denom)
            scores[d] = s
        best = max(scores, key=scores.get)
        m = max(scores.values())
        p = math.exp(scores[best] - m) / sum(math.exp(s - m) for s in scores.values())
        because = [x[2:] for x in f if x.startswith("w:") and self.feat[best][x] >= 2]
        ext_seen = self.ext_dest.get(f[-2], Counter())
        ext_pure = ext_seen[best] / max(1, sum(ext_seen.values())) if ext_seen else 0.0
        backed = bool(because) or (ext_pure >= 0.9 and sum(ext_seen.values()) >= 10)
        if p < SURE or not backed:
            return None
        return Guess(best, round(p, 3), because, int(self.class_n[best]))

    # saving
    def to_json(self) -> dict:
        return {"class_n": dict(self.class_n), "feat": {d: dict(c) for d, c in self.feat.items()},
                "ext_dest": {e: dict(c) for e, c in self.ext_dest.items()}, "trained_at": self.trained_at,
                "examples": self.examples}

    @classmethod
    def from_json(cls, d: dict) -> "PlacementModel":
        m = cls()
        m.class_n = Counter(d.get("class_n", {}))
        m.feat = defaultdict(Counter, {k: Counter(v) for k, v in d.get("feat", {}).items()})
        m.ext_dest = defaultdict(Counter, {k: Counter(v) for k, v in d.get("ext_dest", {}).items()})
        m.vocab = {x for c in m.feat.values() for x in c}
        m.trained_at, m.examples = d.get("trained_at", 0.0), d.get("examples", 0)
        return m


def library_examples(roots: dict[str, Path], budget_s: float = 10.0, limit: int = 30000,
                     clock=time.monotonic) -> list[tuple[str, str]]:
    """(file name, folder label) for files already filed in your library folders: 'Documents\\Bills'."""
    out: list[tuple[str, str]] = []
    deadline = clock() + budget_s
    for label, root in roots.items():
        root = Path(root)
        if not root.is_dir():
            continue
        for dirpath, dirnames, filenames in os.walk(root, onerror=lambda e: None):
            rel = Path(dirpath).relative_to(root)
            dirnames[:] = [d for d in dirnames if d.lower() not in SKIP_DIRS and not d.startswith(".")
                           and len(rel.parts) < 3]
            if len(rel.parts) == 0 and label in ("Desktop",):
                continue                                   # the desktop itself isn't a filing place
            dest = label if not rel.parts else label + "\\" + "\\".join(rel.parts)
            for f in filenames:
                if f.startswith((".", "~$")) or f.lower() in ("desktop.ini", "thumbs.db"):
                    continue
                out.append((f, dest))
                if len(out) >= limit or clock() > deadline:
                    return out
    return out


def to_label(path: Path, roots: dict[str, Path]) -> str:
    """C:\\Users\\you\\Documents\\Bills -> 'Documents\\Bills' (so library and moves name a place the same way)."""
    path = Path(path)
    for label, root in roots.items():
        try:
            rel = path.relative_to(Path(root))
        except ValueError:
            continue
        return label if not rel.parts else label + "\\" + "\\".join(rel.parts)
    return str(path)


def journal_examples(rows: list[tuple[str, dict]], roots: dict[str, Path] | None = None,
                     trash: Path | None = None) -> list[tuple[str, str]]:
    """Moves you made through Jarvis: (file name, the folder it went to). rows = [(op, inverse)].
    Clean-ups (moves into Jarvis's trash) aren't filing decisions and are left out."""
    out = []
    for op, inv in rows:
        if inv.get("op") == "move" and inv.get("src"):
            p = Path(inv["src"])                  # the inverse moves it back: its "src" is where it went
            if trash is not None and Path(trash) in p.parents:
                continue
            out.append((p.name, to_label(p.parent, roots or {})))
    return out


def train(lib: list[tuple[str, str]], moves: list[tuple[str, str]]) -> PlacementModel:
    m = PlacementModel()
    for name, dest in lib:
        m.add(name, dest, 1)
    for name, dest in moves:
        m.add(name, dest, 3)
    m.trained_at = time.time()
    return m


def save_model(m: PlacementModel, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(m.to_json()), encoding="utf-8")
    os.replace(tmp, path)


def load_model(path: Path) -> PlacementModel | None:
    try:
        return PlacementModel.from_json(json.loads(Path(path).read_text(encoding="utf-8")))
    except (OSError, ValueError, TypeError):
        return None


# ------------------------------------------------------------------ the plan for a folder
@dataclass
class Move:
    path: Path
    dest: str                 # label ("Documents\\Bills", "Downloads\\Images") or absolute path
    why: str                  # "learned" | "type"
    because: list[str]
    p: float = 1.0


def plan(files: list[Path], src: Path, model: PlacementModel | None, now: float | None = None,
         src_label: str = "Downloads") -> tuple[list[Move], list[Path]]:
    """Where each file should go. Returns (moves, skipped). Never: hidden, half-downloaded or just-touched files."""
    now = time.time() if now is None else now
    moves, skipped = [], []
    for f in files:
        n = f.name
        if n.startswith((".", "~$")) or n.lower().endswith(PARTIAL) or n.lower() in ("desktop.ini", "thumbs.db"):
            skipped.append(f)
            continue
        try:
            if now - f.stat().st_mtime < FRESH_S:
                skipped.append(f)
                continue
        except OSError:
            skipped.append(f)
            continue
        g = model.guess(n) if model else None
        if g is not None and not _same(g.dest, f.parent, src, src_label):
            moves.append(Move(f, g.dest, "learned", g.because, g.p))
            continue
        cat = category(n)
        sub = DEFAULT_SUB.get(cat)
        if sub is None:
            skipped.append(f)                             # unknown kinds stay where they are
            continue
        dest = str(Path(src_label) / sub) if Path(src_label).is_absolute() else f"{src_label}\\{sub}"
        if _same(dest, f.parent, src, src_label):
            continue
        moves.append(Move(f, dest, "type", [cat]))
    return moves, skipped


def _same(dest: str, parent: Path, src: Path, src_label: str) -> bool:
    d = dest.replace("/", "\\").lower().rstrip("\\")
    here = src_label.lower() if parent == src else ""
    return d == here or d == str(parent).replace("/", "\\").lower()


# ------------------------------------------------------------------ duplicate photos
def dhash(path: Path, size: int = 8) -> int | None:
    """64-bit difference hash: resized, re-saved or slightly edited copies of a photo land within a few bits."""
    try:
        from PIL import Image
        with Image.open(path) as im:
            im = im.convert("L").resize((size + 1, size), Image.Resampling.LANCZOS)
            px = list(im.tobytes())                 # one byte per pixel in "L" mode, every Pillow version
    except Exception:
        return None
    bits = 0
    for row in range(size):
        for col in range(size):
            left, right = px[row * (size + 1) + col], px[row * (size + 1) + col + 1]
            bits = (bits << 1) | (left > right)
    return bits


def image_size(path: Path) -> tuple[int, int]:
    try:
        from PIL import Image
        with Image.open(path) as im:
            return im.size
    except Exception:
        return (0, 0)


def similar_photos(paths: list[Path], max_bits: int = 5, limit: int = 4000) -> list[tuple[Path, list[Path]]]:
    """Groups of near-identical photos: [(keep, [the others])]. Keeps the sharpest (most pixels), then the biggest
    file, then the oldest; names like 'IMG (1)' or 'copy' lose ties."""
    hashes = []
    for p in paths[:limit]:
        if category(p) != "image" or p.suffix.lower() in (".svg", ".ico", ".gif"):
            continue
        h = dhash(p)
        if h is not None:
            hashes.append((p, h))
    seen: set[int] = set()
    groups = []
    for i, (p, h) in enumerate(hashes):
        if i in seen:
            continue
        group = [i]
        for j in range(i + 1, len(hashes)):
            if j not in seen and bin(h ^ hashes[j][1]).count("1") <= max_bits:
                group.append(j)
        if len(group) > 1:
            seen.update(group)
            members = [hashes[k][0] for k in group]

            def rank(q: Path):
                w, hh = image_size(q)
                st = q.stat()
                copyish = bool(re.search(r"\(\d+\)|copy|_\d$", q.stem, re.I))
                return (-(w * hh), copyish, -st.st_size, st.st_mtime)
            members.sort(key=rank)
            groups.append((members[0], members[1:]))
    return groups


# ------------------------------------------------------------------ large old files
def large_old(roots: list[Path], min_mb: int = 200, days: int = 90, limit: int = 8, budget_s: float = 8.0,
              clock=time.monotonic) -> list[tuple[Path, int, float]]:
    """Big files you haven't touched in months: [(path, bytes, days since modified)], biggest first."""
    now, deadline, out = time.time(), clock() + budget_s, []
    for root in roots:
        for dirpath, dirnames, filenames in os.walk(root, onerror=lambda e: None):
            dirnames[:] = [d for d in dirnames if d.lower() not in SKIP_DIRS and not d.startswith(".")]
            for f in filenames:
                p = Path(dirpath) / f
                try:
                    st = p.stat()
                except OSError:
                    continue
                age = (now - max(st.st_mtime, getattr(st, "st_atime", 0) if os.name != "nt" else 0)) / 86400
                if st.st_size >= min_mb * 2**20 and age >= days:
                    out.append((p, st.st_size, age))
            if clock() > deadline:
                break
    return sorted(out, key=lambda x: -x[1])[:limit]
