"""File actions. Every mutating op journals its inverse so it can be undone."""
from __future__ import annotations

import re
import shutil
import time
from pathlib import Path

from ..dsl.grammar import Duration
from .. import filetypes
from ..safety import MAX_FILES_PER_ACTION, SafetyError, check_path
from . import safeops
from .base import ActionResult, Ctx


def _unique_target(dest_dir: Path, name: str) -> Path:
    target = dest_dir / name
    stem, suffix, i = target.stem, target.suffix, 1
    while target.exists():
        target = dest_dir / f"{stem} ({i}){suffix}"
        i += 1
    return target


_FROM = {"selected": "your selection", "results": "those results", "copied": "the files you copied"}


def _facts(args: dict, count: int, op: str = "list", dry: bool = False) -> dict:
    src = _FROM.get(args.get("_from", ""), str(args.get("src", "")))
    return {"op": op, "count": count, "dry": dry, "src": src,
            "dest": str(args["dest"]) if "dest" in args else (str(args["new_folder"]) if "new_folder" in args else None),
            "new_folder": "new_folder" in args,
            "ext": str(args["ext"]) if "ext" in args else None,
            "older_than": str(args["older_than"]) if "older_than" in args else None,
            "newer_than": str(args["newer_than"]) if "newer_than" in args else None,
            "name_contains": args.get("name_contains")}


def _chosen(ctx: Ctx, args: dict) -> tuple[Path, list[Path]]:
    """Files picked by "this"/"these" (phase 38): the Explorer selection, last results or copied files."""
    paths = [check_path(Path(p), ctx.config.allowed_roots) for p in args["_files"]]
    files = [p for p in paths if p.is_file()]
    folders = [p for p in paths if p.is_dir()]
    if not files:
        if folders:
            raise SafetyError("that's a folder; for now I move, copy and delete files, not whole folders. "
                              "Open it and select the files inside")
        raise FileNotFoundError(f"file not found: {paths[0] if paths else 'nothing selected'}")
    return files[0].parent, files


_HIDDEN = {"desktop.ini", "thumbs.db", ".ds_store"}


def hidden(p: Path) -> bool:
    """Windows' own housekeeping files (desktop.ini) and temporary Office files: never shown or moved."""
    n = p.name.lower()
    return n in _HIDDEN or n.startswith(("~$", "."))


def _keep(p: Path, args: dict) -> bool:
    ext = str(args["ext"]).lower().lstrip(".") if "ext" in args else None
    if ext and not filetypes.matches(p.suffix, ext):              # "video" = mp4, mkv, avi, mov, ...
        return False
    needle = str(args.get("name_contains", "")).lower()
    if needle and needle not in p.name.lower():
        return False
    older: Duration | None = args.get("older_than")
    newer: Duration | None = args.get("newer_than")
    if older or newer:
        try:
            age = time.time() - p.stat().st_mtime
        except OSError:
            return False
        if older and age < older.seconds():
            return False
        if newer and age > newer.seconds():
            return False
    return True


def _inside(src: Path, args: dict, depth: int = 3, cap: int = 200) -> list[Path]:
    """Matching files in a folder's folders ("show pdfs in downloads" when they were sorted into its Documents)."""
    out: list[Path] = []
    stack = [(d, 1) for d in sorted(src.iterdir(), reverse=True) if d.is_dir() and not hidden(d)]
    while stack and len(out) < cap:
        d, k = stack.pop()
        try:
            entries = sorted(d.iterdir())
        except OSError:
            continue
        out += [p for p in entries if p.is_file() and not hidden(p) and _keep(p, args)][:cap - len(out)]
        if k < depth:
            stack += [(x, k + 1) for x in reversed(entries) if x.is_dir() and not hidden(x)]
    return out


def select_files(ctx: Ctx, args: dict) -> tuple[Path, list[Path]]:
    if "_files" in args:
        src, candidates = _chosen(ctx, args)
    else:
        src = check_path(ctx.config.resolve_folder(str(args["src"])), ctx.config.allowed_roots)
        if not src.is_dir():
            raise FileNotFoundError(f"folder not found: {src}")
        candidates = [p for p in sorted(src.iterdir()) if p.is_file() and not hidden(p)]
    out = [p for p in candidates if _keep(p, args)]
    if len(out) > MAX_FILES_PER_ACTION:
        raise SafetyError(f"{len(out)} files matched; cap is {MAX_FILES_PER_ACTION}. Narrow the filter.")
    return src, out


def list_files(args: dict, ctx: Ctx, dry_run: bool) -> ActionResult:
    """What's in a folder. With a filter ("pdfs", "older than a month") the folders inside are searched too; without
    one, its folders are listed along with its loose files ("what's in downloads", "what folders are in downloads")."""
    src, files = select_files(ctx, args)
    filtered = any(k in args for k in ("ext", "older_than", "newer_than", "name_contains"))
    deep, folders = [], []
    if "_files" not in args:
        if filtered:
            deep = _inside(src, args)
        else:
            folders = [d for d in sorted(src.iterdir(), key=lambda d: d.name.lower()) if d.is_dir() and not hidden(d)]
    found = files + deep
    data = _facts(args, len(found))
    data["paths"] = [str(f) for f in (folders + found)[:200]]  # "open the second one" / "move these" afterwards
    data.update(folders=[d.name for d in folders], loose=len(files),
                where=sorted({str(f.parent.relative_to(src)) for f in deep}))
    one_place = len({f.parent for f in found}) == 1
    names = [f"{d.name}\\" for d in folders] + [f.name if f.parent == src or one_place else str(f.relative_to(src))
                                                 for f in found]
    return ActionResult(f"{len(folders)} folder(s), {len(found)} file(s) in {src}", names, kind="list", data=data)


def _transfer(args: dict, ctx: Ctx, dry_run: bool, copy: bool) -> ActionResult:
    src, files = select_files(ctx, args)
    if "new_folder" in args:                                  # "to a new folder videos": made inside the source
        name = re.sub(r'[<>:"/\\|?*]', "", str(args["new_folder"])).strip(" .") or "New folder"
        dest = check_path(src / name, ctx.config.allowed_roots)
    else:
        dest = check_path(ctx.config.resolve_dest(str(args["dest"])), ctx.config.allowed_roots)
    verb = "copy" if copy else "move"
    preview = [f"{f.name} -> {dest}" for f in files]
    if dry_run:
        return ActionResult(f"Will {verb} {len(files)} file(s) from {src} to {dest}", preview, kind="files",
                            data=_facts(args, len(files), op=verb, dry=True))
    done, failed = safeops.transfer(ctx.store, ctx.batch_id, files, dest, "copy" if copy else "move",
                                    _unique_target)
    data = _facts(args, len(done), op=verb)
    data.update(failed=failed, requested=len(files))
    return ActionResult(f"{verb.capitalize()}d {len(done)} of {len(files)} file(s) to {dest}"
                        + (f"; {len(failed)} failed" if failed else ""), preview, kind="files", data=data)


def move_files(args, ctx, dry_run):
    return _transfer(args, ctx, dry_run, copy=False)


def copy_files(args, ctx, dry_run):
    return _transfer(args, ctx, dry_run, copy=True)


def delete_files(args: dict, ctx: Ctx, dry_run: bool) -> ActionResult:
    """'Delete' moves files into Jarvis's own trash so it is always undoable."""
    src, files = select_files(ctx, args)
    preview = [f.name for f in files]
    if dry_run:
        return ActionResult(f"Will delete {len(files)} file(s) from {src} (recoverable via undo)", preview,
                            kind="files", data=_facts(args, len(files), op="delete", dry=True))
    trash = ctx.config.trash_dir / ctx.batch_id
    done, failed = safeops.transfer(ctx.store, ctx.batch_id, files, trash, "trash", _unique_target)
    data = _facts(args, len(done), op="delete")
    data.update(failed=failed, requested=len(files))
    return ActionResult(f"Deleted {len(done)} of {len(files)} file(s) (kept in Jarvis trash)", preview,
                        kind="files", data=data)


def apply_inverse(inv: dict) -> None:
    if inv["op"] == "move":
        src, dest = Path(inv["src"]), Path(inv["dest"])
        if not src.exists() and dest.exists():
            return                                       # already back where it was (an interrupted undo)
        dest.parent.mkdir(parents=True, exist_ok=True)
        target = dest if not dest.exists() else _unique_target(dest.parent, dest.name)
        safeops._retry(lambda: shutil.move(str(src), str(target)))
    elif inv["op"] == "remove":
        Path(inv["path"]).unlink(missing_ok=True)
    elif inv["op"] == "cancel_reminder":
        pass  # handled by the reminder store; kept for completeness
    else:
        raise ValueError(f"unknown inverse op {inv['op']}")
