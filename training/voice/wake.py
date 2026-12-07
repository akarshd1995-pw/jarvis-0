"""Train the wake word "Jarvis" from scratch, export it to ONNX and grade it.

    python -m training.voice.wake          (train_voice.bat runs it; ~20-30 minutes on the RTX 5070)

Yes: your recordings of "Jarvis" (record_voice.bat), each heard in many rooms, noises, speeds and microphones.
No: 100k other one-second words (Speech Commands), stretches of read books (LibriSpeech), your own commands read
aloud, the first half of "Jarvis" alone ("Jar..."), noise and silence.
Grade: on your recordings it never trained on (in noise), how often it wakes; on 5 hours of other people talking
(LibriSpeech dev-clean, streamed exactly as the live detector does), how often it wakes by mistake. The threshold is
set for at most one false wake-up every two hours of talking; wake.json gets ready=true only if it still hears at
least 85% of your held-out "Jarvis"es.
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
import torch.nn as nn
from torch.utils.data import DataLoader, IterableDataset

from jarvis.actions.training import wait_if_paused
from jarvis.voice.wake import N_MELS, WINDOW_S, Wake, count_wakes, stream_scores, window_features

from . import augment as A
from .data import ROOT, librispeech, load_audio, log, personal, speech_commands

RATE = 16000
N = int(RATE * WINDOW_S)
BAR = {"recall": 0.85, "false_per_hour": 0.5}


class DSCNN(nn.Module):
    """Depthwise-separable CNN over a 1 s log-mel window (101 x 40)."""

    def __init__(self, c: int = 96):
        super().__init__()

        def ds(cin, cout, stride=1):
            return nn.Sequential(nn.Conv2d(cin, cin, 3, stride, 1, groups=cin, bias=False), nn.BatchNorm2d(cin),
                                 nn.ReLU(inplace=True), nn.Conv2d(cin, cout, 1, bias=False), nn.BatchNorm2d(cout),
                                 nn.ReLU(inplace=True))
        self.net = nn.Sequential(nn.Conv2d(1, c, (10, 4), (2, 2), (5, 1), bias=False), nn.BatchNorm2d(c),
                                 nn.ReLU(inplace=True), ds(c, c), ds(c, c, 2), ds(c, c), ds(c, c, 2), ds(c, c),
                                 nn.Dropout(0.2))
        self.head = nn.Linear(c, 2)

    def forward(self, x):                                     # (N, 1, 101, 40) -> logits (N, 2)
        return self.head(self.net(x).mean(dim=(2, 3)))


def place(word: np.ndarray, rng: random.Random, end_room: tuple[float, float] = (0.02, 0.3)) -> np.ndarray:
    """The word inside a 1 s window, ending 20-300 ms before the window ends (when the live detector looks)."""
    word = word[-int(N * 0.95):]
    out = np.zeros(N, np.float32)
    end = N - int(RATE * rng.uniform(*end_room))
    start = max(0, end - len(word))
    out[start:start + min(len(word), N - start)] = word[: N - start]
    return out


class Pool:
    def __init__(self, root: Path, split_seed: int = 15):
        mine = personal(root, "wake")
        rng = random.Random(split_seed)
        rng.shuffle(mine)
        k = max(2, len(mine) // 5)
        self.test_yes = [A.trim(load_audio(r["path"])) for r in mine[:k]]
        self.yes = [A.trim(load_audio(r["path"])) for r in mine[k:]]
        self.words, noise_files = speech_commands(root)
        self.noises = [load_audio(p) for p in noise_files]
        self.books = [r["path"] for r in librispeech(root, "train-clean-100")[:4000]]
        self.cmds = [r["path"] for r in personal(root, "commands")]


class Windows(IterableDataset):
    def __init__(self, pool: Pool, seed: int, p_yes: float = 0.35):
        self.pool, self.seed, self.p_yes = pool, seed, p_yes

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        r = random.Random(self.seed + (info.id if info else 0) * 1009 + int(time.time()))
        P = self.pool
        babble = []
        while True:
            if len(babble) < 30 and P.books and r.random() < 0.05:
                babble.append(load_audio(r.choice(P.books)))
            k = r.random()
            if k < self.p_yes and P.yes:
                w = A.speed(r.choice(P.yes), r.uniform(0.88, 1.12))
                x, y = place(w, r), 1
            else:
                y = 0
                kind = r.random()
                if kind < 0.45 and P.words:
                    x = place(A.trim(load_audio(r.choice(P.words))), r, (0.0, 0.5))
                elif kind < 0.65 and P.books:
                    b = load_audio(r.choice(P.books))
                    s = r.randrange(0, max(1, len(b) - N))
                    x = np.pad(b[s:s + N], (0, max(0, N - len(b[s:s + N]))))
                elif kind < 0.75 and P.yes:                    # "Jar..." - only the start of the word
                    w = r.choice(P.yes)
                    x = place(w[: int(len(w) * r.uniform(0.25, 0.55))], r)
                elif kind < 0.85 and P.cmds:
                    c = load_audio(r.choice(P.cmds))
                    s = r.randrange(0, max(1, len(c) - N))
                    x = np.pad(c[s:s + N], (0, max(0, N - len(c[s:s + N]))))
                else:
                    x = np.zeros(N, np.float32)
            x = A.colour(x, r, P.noises, babble)
            yield window_features(x)[0], y


def collate(b):
    return torch.from_numpy(np.stack([x for x, _ in b])), torch.tensor([y for _, y in b])


def export(model: nn.Module, folder: Path) -> Path:
    from training.export_onnx import _export
    model = model.cpu().eval()
    path = folder / "wake.onnx"
    with torch.no_grad():
        _export(model, (torch.zeros(1, 1, 101, N_MELS),), path, ["feats"], ["logits"], {"feats": {0: "n"}, "logits": {0: "n"}})
    return path


def stream_dev(wake: Wake, files: list[str], max_hours: float) -> tuple[list[np.ndarray], float]:
    """Other people's speech, streamed as the live detector hears it: scores per 100 ms step, per file."""
    out, secs = [], 0.0
    for p in files:
        x = load_audio(p)
        out.append(stream_scores(wake.scores, x))
        secs += len(x) / RATE
        if secs > max_hours * 3600:
            break
    return out, secs / 3600


def grade(folder: Path, pool: Pool, dev_files: list[str], hours: float = 2.0, seed: int = 4) -> dict:
    wake = Wake.load(folder, require_ready=False)
    r = random.Random(seed)
    tests = [A.colour(place(w, r), r, pool.noises, p_noise=0.9) for w in pool.test_yes for _ in range(8)]
    p_yes = wake.scores(np.concatenate([window_features(t) for t in tests])) if tests else np.zeros(0)
    # pick the lowest threshold that keeps false wake-ups rare on other people's speech
    streams, h = stream_dev(wake, dev_files, hours)
    best = None
    for thr in (0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.98):
        fa = sum(count_wakes(s, thr) for s in streams)
        per_h = fa / max(h, 1e-6)
        if per_h <= BAR["false_per_hour"]:
            best = (thr, per_h, h)
            break
    thr, per_h, h = best or (0.99, float("nan"), hours)
    recall = float((p_yes >= thr).mean()) if len(p_yes) else 0.0
    res = {"threshold": thr, "recall": round(recall, 3), "false_per_hour": round(per_h, 3), "hours_checked": round(h, 2),
           "your_test_clips": len(pool.test_yes)}
    res["ready"] = bool(best) and recall >= BAR["recall"] and len(pool.test_yes) >= 4
    return res


def main(argv=None) -> int:
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(errors="replace")
        except (AttributeError, ValueError):
            pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=12_000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--workers", type=int, default=max(2, min(12, (os.cpu_count() or 8) - 2)))
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--out", type=Path, default=Path("checkpoints"))
    ap.add_argument("--grade-hours", type=float, default=2.0)
    args = ap.parse_args(argv)
    pool = Pool(args.root)
    if len(pool.yes) < 10:
        log(f"Only {len(pool.yes) + len(pool.test_yes)} recordings of 'Jarvis' found in {args.root / 'mine' / 'wake'}. "
            "Run record_voice.bat first (it asks you to say 'Jarvis' 40 times, about 3 minutes).")
        return 2
    log(f"{len(pool.yes)} of your 'Jarvis' recordings to learn from, {len(pool.test_yes)} kept to grade; "
        f"{len(pool.words):,} other words, {len(pool.noises)} noises, {len(pool.cmds)} of your commands")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DSCNN().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)
    loader = DataLoader(Windows(pool, 15), batch_size=args.batch, collate_fn=collate, num_workers=args.workers,
                        persistent_workers=args.workers > 0, prefetch_factor=4 if args.workers else None)
    t0 = time.time()
    model.train()
    step = 0
    for x, y in loader:
        wait_if_paused()
        lr = args.lr * min(1.0, (step + 1) / 300) * 0.5 * (1 + math.cos(math.pi * min(1.0, step / args.steps)))
        for g in opt.param_groups:
            g["lr"] = lr
        x, y = x.to(device), y.to(device)
        loss = loss_fn(model(x), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        step += 1
        if step % 200 == 0:
            el = time.time() - t0
            log(f"wake word step {step}/{args.steps}  loss {loss.item():.3f}  ~{el / step * (args.steps - step) / 60:.0f} min left")
        if step >= args.steps:
            break
    args.out.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "steps": step}, args.out / "wake.pt")
    export(model, args.out)
    meta = {"threshold": 0.9, "ready": False, "trained": time.strftime("%Y-%m-%d %H:%M"), "steps": step}
    (args.out / "wake.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    log("grading: your held-out 'Jarvis'es in noise, and other people talking (a few minutes)...")
    dev = [r["path"] for r in librispeech(args.root, "dev-clean")]
    random.Random(1).shuffle(dev)
    res = grade(args.out, pool, dev, args.grade_hours)
    meta.update(threshold=res["threshold"], ready=res["ready"], eval=res)
    (args.out / "wake.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    log(f"wake word: hears {res['recall']:.0%} of your held-out 'Jarvis'es (bar {BAR['recall']:.0%}); "
        f"{res['false_per_hour']} false wake-ups per hour of other people talking (threshold {res['threshold']})")
    log("READY: say 'Jarvis'." if res["ready"] else
        "Below the bar: use the push-to-talk hotkey for now; recording 20 more 'Jarvis'es usually fixes it.")
    return 0 if res["ready"] else 5


if __name__ == "__main__":
    sys.exit(main())
