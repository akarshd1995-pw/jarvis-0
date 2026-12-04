"""The `organize` action (phase 9): sort a folder by where you file things, duplicate photos, large old files.

    organize(action=sort, src=Downloads)     "organize my downloads"  (asks like a move does; undo puts it all back)
    organize(action=sort, src=this)          "file it" (also what an automation uses for a file that just arrived)
    organize(action=duplicates, src=Pictures) near-identical photos; the extras go to Jarvis's trash (always asks)
    organize(action=large)                   big files untouched for months: suggestions only, nothing is deleted
    organize(action=learn)                   relearn where your files go (also done by itself every few days)
"""
from __future__ import annotations

import time
from collections import Counter, defaultdict
from pathlib import Path

from .. import organizer as O
from ..safety import check_path
from . import safeops
from .base import ActionResult, Ctx
from .files import _unique_target, select_files

RELEARN_S = 3 * 86400


def _roots(ctx: Ctx) -> dict[str, Path]:
    out = {}
    for label in O.LIBRARY + ("Downloads",):
        try:
            p = ctx.config.resolve_folder(label)
        except Exception:
            continue
        if p.is_absolute():
            out[label] = p
    return out


def _model_path(ctx: Ctx) -> Path:
    return ctx.config.data_dir / "placement.json"


def learn(ctx: Ctx) -> O.PlacementModel:
    roots = _roots(ctx)
    lib = O.library_examples({k: v for k, v in roots.items() if k in O.LIBRARY})
    moves = O.journal_examples(ctx.store.moves(), roots, ctx.config.trash_dir)
    m = O.train(lib, moves)
    O.save_model(m, _model_path(ctx))
    return m


def model(ctx: Ctx) -> O.PlacementModel:
    m = O.load_model(_model_path(ctx))
    if m is None or time.time() - m.trained_at > RELEARN_S:
        m = learn(ctx)
    return m


def _label_of(ctx: Ctx, folder: Path) -> str:
    """The name you know a folder by ("Downloads", or any folder alias you set), else its path."""
    known = {**{k: Path(v).expanduser() for k, v in ctx.config.folders.items()}, **_roots(ctx)}
    for label, p in known.items():
        try:
            if Path(p).resolve() == Path(folder).resolve():
                return label
        except OSError:
            continue
    return str(folder)


def organize(args: dict, ctx: Ctx, dry_run: bool) -> ActionResult:
    act = str(args.get("action") or "sort")
    if act == "learn":
        m = learn(ctx)
        places = sorted(((d, n) for d, n in m.class_n.items() if n >= O.MIN_EXAMPLES), key=lambda x: -x[1])
        return ActionResult(f"learned {m.examples} examples", [f"{d} ({n})" for d, n in places[:10]], kind="organize",
                            data={"op": "learned", "examples": m.examples, "places": [d for d, _ in places[:6]],
                                  "count": len(places)})
    if act == "large":
        roots = [p for k, p in _roots(ctx).items() if k in ("Downloads", "Videos", "Documents", "Desktop")]
        big = O.large_old(roots)
        return ActionResult("large old files", [f"{p.name}: {b / 2**30:.1f} GB, untouched {int(d)} days"
                                                for p, b, d in big], kind="organize",
                            data={"op": "large", "files": [(p.name, str(p.parent), b, int(d)) for p, b, d in big]})
    if act == "duplicates":
        return _duplicates(args, ctx, dry_run)
    return _sort(args, ctx, dry_run)


def _sort(args: dict, ctx: Ctx, dry_run: bool) -> ActionResult:
    if "src" not in args and "_files" not in args:
        args = {**args, "src": "Downloads"}
    src, files = select_files(ctx, args)
    label = _label_of(ctx, src)
    moves, skipped = O.plan(files, src, model(ctx), src_label=label)
    by_dest: dict[str, list[O.Move]] = defaultdict(list)
    for mv in moves:
        by_dest[mv.dest].append(mv)
    targets = {}
    for dest in by_dest:
        targets[dest] = check_path(ctx.config.resolve_folder(dest), ctx.config.allowed_roots)
    preview = []
    for dest, mvs in sorted(by_dest.items(), key=lambda x: -len(x[1])):
        why = f" (you keep {', '.join(sorted({w for m in mvs for w in m.because})[:3])} files there)" \
            if mvs[0].why == "learned" else ""
        names = ", ".join(m.path.name for m in mvs[:4]) + (f" +{len(mvs) - 4} more" if len(mvs) > 4 else "")
        preview.append(f"{dest}{why}: {names}")
    base = {"op": "sort", "src": label, "count": len(moves), "folders": len(by_dest),
            "learned": sum(1 for m in moves if m.why == "learned"), "skipped": len(skipped),
            "groups": [(d, len(v), v[0].why) for d, v in sorted(by_dest.items(), key=lambda x: -len(x[1]))]}
    if dry_run:
        return ActionResult(f"Will sort {len(moves)} file(s) from {label} into {len(by_dest)} folder(s)", preview,
                            kind="organize", data={**base, "dry": True})
    moved, failed = 0, []
    for dest, mvs in by_dest.items():
        done, bad = safeops.transfer(ctx.store, ctx.batch_id, [m.path for m in mvs], targets[dest], "move",
                                     _unique_target, attempts=1)
        moved += len(done)
        failed += bad
    return ActionResult(f"Sorted {moved} file(s) from {label}", preview, kind="organize",
                        data={**base, "count": moved, "failed": len(failed)})


def _duplicates(args: dict, ctx: Ctx, dry_run: bool) -> ActionResult:
    folder = check_path(ctx.config.resolve_folder(str(args.get("src") or "Pictures")), ctx.config.allowed_roots)
    if not folder.is_dir():
        raise FileNotFoundError(f"folder not found: {folder}")
    images = []
    for p in sorted(folder.rglob("*")):
        if len(p.relative_to(folder).parts) > 4:
            continue
        if p.is_file() and O.category(p) == "image":
            images.append(p)
    groups = O.similar_photos(images)
    extra = [q for _, others in groups for q in others]
    size = sum(q.stat().st_size for q in extra)
    preview = [f"keep {keep.name}; remove {', '.join(o.name for o in others[:3])}"
               + (f" +{len(others) - 3}" if len(others) > 3 else "") for keep, others in groups[:15]]
    base = {"op": "duplicates", "src": _label_of(ctx, folder), "groups": len(groups), "count": len(extra),
            "bytes": size, "looked": len(images)}
    if dry_run or not extra:
        return ActionResult(f"Will remove {len(extra)} near-duplicate photo(s) ({size / 2**20:.0f} MB); "
                            "they go to my trash", preview, kind="organize", data={**base, "dry": dry_run})
    trash = ctx.config.trash_dir / ctx.batch_id
    done, failed = safeops.transfer(ctx.store, ctx.batch_id, extra, trash, "trash", _unique_target, attempts=1)
    return ActionResult(f"Removed {len(done)} near-duplicate photo(s)", preview, kind="organize",
                        data={**base, "count": len(done), "failed": len(failed)})


def counts(moves: list[O.Move]) -> Counter:
    return Counter(m.dest for m in moves)
