"""Train the UI element detector on fake app screens rendered on the fly, export it to ONNX and grade it.

    python -m training.screen.train                 (train_screen.bat; ~40-60 min on the RTX 5070)
    python -m training.screen.train --steps 300     (quick check)

Grading runs the exported model through the same runtime Jarvis uses, on screens drawn with fonts the detector
never trained on. screen.json gets ready=true only if it finds clickable things well enough (precision and
recall at IoU 0.5); until then Jarvis finds things on screen by their text alone.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, IterableDataset

from jarvis.actions.training import wait_if_paused
from jarvis.screen.boxes import CLASSES, STRIDE, targets
from training.ocr.fonts import find_fonts
from training.ocr.render import FontBank

from .model import UIDetector, losses
from .render_ui import CLICKABLE, render_ui, split_fonts

W, H = 640, 384
BAR = {"precision": 0.8, "recall": 0.8, "alert_recall": 0.7}


def sample(r: random.Random, bank: FontBank):
    img, items = render_ui(r, bank, W, H)
    heat, wh, off, mask = targets(items, H, W)
    return img.transpose(2, 0, 1).astype(np.float32) / 255.0, heat, wh, off, mask


class Screens(IterableDataset):
    def __init__(self, fonts: list[str], seed: int):
        self.fonts, self.seed = fonts, seed

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        r = random.Random(self.seed + (info.id if info else 0) * 7919 + int(time.time()))
        bank = FontBank(self.fonts)
        while True:
            yield sample(r, bank)


def collate(batch):
    return tuple(torch.from_numpy(np.stack([b[i] for b in batch])) for i in range(5))


def grade(folder: Path, n: int = 300, seed: int = 9) -> dict:
    """Precision / recall per class through the ONNX runtime, on screens with held-out fonts."""
    from jarvis.screen.boxes import match
    from jarvis.screen.detector import Detector
    det = Detector.load(folder, require_ready=False)
    bank = FontBank(split_fonts(find_fonts(), "test"))
    r = random.Random(seed)
    tot: dict[str, list[int]] = {}
    t0 = time.perf_counter()
    for _ in range(n):
        img, items = render_ui(r, bank, W, H)
        for c, v in match(det.detect(img), items).items():
            s = tot.setdefault(c, [0, 0, 0])
            for i in range(3):
                s[i] += v[i]
    ms = (time.perf_counter() - t0) / n * 1000

    def pr(names):
        tp = sum(tot.get(c, [0, 0, 0])[0] for c in names)
        pred = sum(tot.get(c, [0, 0, 0])[1] for c in names)
        gold = sum(tot.get(c, [0, 0, 0])[2] for c in names)
        return round(tp / max(1, pred), 3), round(tp / max(1, gold), 3)
    p, rcl = pr(CLICKABLE)
    icons = [c for c in CLASSES if c.startswith("icon_")]
    res = {"precision": p, "recall": rcl, "alert_precision": pr(["alert"])[0], "alert_recall": pr(["alert"])[1],
           "icon_precision": pr(icons)[0], "icon_recall": pr(icons)[1], "dialog_recall": pr(["dialog"])[1],
           "per_class": {c: {"precision": pr([c])[0], "recall": pr([c])[1]} for c in CLASSES},
           "screens": n, "ms_per_screen": round(ms, 1)}
    res["ready"] = p >= BAR["precision"] and rcl >= BAR["recall"] and res["alert_recall"] >= BAR["alert_recall"]
    return res


def export(model: UIDetector, folder: Path) -> Path:
    from training.export_onnx import _export
    model = model.cpu().eval()
    path = folder / "screen_detector.onnx"
    with torch.no_grad():
        _export(model, (torch.rand(1, 3, H, W),), path, ["image"], ["heat", "wh", "off"],
                {"image": {2: "h", 3: "w"}, "heat": {2: "h4", 3: "w4"}, "wh": {2: "h4", 3: "w4"},
                 "off": {2: "h4", 3: "w4"}})
    return path


def main(argv=None) -> int:
    for stream in (sys.stdout, sys.stderr):               # Windows consoles can't print "₹": never crash on a sample
        try:
            stream.reconfigure(errors="replace")
        except (AttributeError, ValueError):
            pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=30_000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--workers", type=int, default=max(2, min(14, (os.cpu_count() or 8) - 2)))
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--grade", type=int, default=300, help="test screens to grade on")
    ap.add_argument("--out", type=Path, default=Path("checkpoints/screen_detector.pt"))
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args(argv)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        print("GPU:", torch.cuda.get_device_name(0), flush=True)
    fonts = split_fonts(find_fonts(), "train")
    r = random.Random(4243)
    bank = FontBank(fonts)
    vals = [sample(r, bank) for _ in range(64)]
    model = UIDetector().to(device)
    print(f"params: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M, {len(CLASSES)} kinds of element", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    warm = min(500, args.steps // 10)

    def lr_at(step):
        if step < warm:
            return args.lr * (step + 1) / warm
        p = (step - warm) / max(1, args.steps - warm)
        return args.lr * (0.03 + 0.97 * 0.5 * (1 + math.cos(math.pi * p)))

    @torch.no_grad()
    def val_loss():
        model.eval()
        tot = []
        for i in range(0, len(vals), 16):
            b = [t.to(device) for t in collate(vals[i:i + 16])]
            tot.append(losses(model(b[0]), *b[1:])[0].item())
        model.train()
        return sum(tot) / len(tot)

    loader = DataLoader(Screens(fonts, args.seed), batch_size=args.batch, collate_fn=collate,
                        num_workers=args.workers, persistent_workers=args.workers > 0,
                        prefetch_factor=4 if args.workers > 0 else None)
    folder = args.out.parent
    folder.mkdir(parents=True, exist_ok=True)
    best, step, t0 = float("inf"), 0, time.time()
    amp = dict(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda")
    model.train()
    for batch in loader:
        wait_if_paused(folder / "PAUSE")
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        x, heat, wh, off, mask = (t.to(device, non_blocking=True) for t in batch)
        with torch.autocast(**amp):
            out = model(x)
        loss, parts = losses(out, heat, wh, off, mask)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        step += 1
        if step % 100 == 0:
            el = time.time() - t0
            print(f"step {step:6d}/{args.steps}  loss {loss.item():.3f} (heat {parts['heat']:.3f} size {parts['size']:.3f})"
                  f"  {el / 60:.0f} min elapsed, ~{el / step * (args.steps - step) / 60:.0f} min left", flush=True)
        if step % args.eval_every == 0 or step == args.steps:
            v = val_loss()
            print(f"  validation loss {v:.3f}", flush=True)
            if v < best:
                best = v
                torch.save({"model": model.state_dict(), "step": step, "val": v}, args.out)
                print(f"  saved {args.out}", flush=True)
        if step >= args.steps:
            break
    model.load_state_dict(torch.load(args.out, map_location="cpu", weights_only=True)["model"])
    export(model, folder)
    meta = {"classes": CLASSES, "stride": STRIDE, "threshold": 0.35, "max_side": 1280, "ready": False,
            "trained": time.strftime("%Y-%m-%d %H:%M"), "steps": step}
    (folder / "screen.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print("exported checkpoints/screen_detector.onnx; grading it on screens with fonts it never saw...", flush=True)
    res = grade(folder, args.grade)
    meta.update(ready=res["ready"], eval=res)
    (folder / "screen.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "per_class"}, indent=1), flush=True)
    print(f"best score = {res['recall']:.4f}", flush=True)
    print(("READY: Jarvis now sees buttons, boxes, tabs and errors." if res["ready"] else
           f"Below the bar (precision {BAR['precision']:.0%}, recall {BAR['recall']:.0%}): Jarvis finds things on "
           "screen by their text alone."), flush=True)
    return 0 if res["ready"] else 5


if __name__ == "__main__":
    code = main()
    sys.stdout.flush()
    os._exit(code)          # the data workers render forever; don't wait for them
