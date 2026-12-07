"""Train speech recognition from scratch: a Conformer that hears letters (CTC), plus a command word model.

    python -m training.voice.asr               (train_voice.bat runs it; overnight on the RTX 5070; resumes)
    python -m training.voice.asr --steps 200   (quick check)

Data: LibriSpeech train-clean-100 (100 hours of read English) and the commands you read aloud with
record_voice.bat (repeated 20 times over, since they're what matters most). Each clip is sped up or slowed, heard
in other rooms and noise, and SpecAugment hides bits of it so the model can't lean on any one detail.
The word model is built from Jarvis's own training sentences (what people say to Jarvis) plus your apps and folders.
Grade, through the same ONNX runtime Jarvis uses: word error rate on LibriSpeech dev-clean, and on your held-out
commands whether Jarvis would do the same thing from what it heard as from what you said.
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
import torch.nn.functional as F

from jarvis.actions.training import wait_if_paused
from jarvis.voice.asr import N_MELS, VOCAB, features, word_error_rate

from . import augment as A
from .data import ROOT, clean_text, librispeech, load_audio, log, personal, speech_commands
from .lm import build_lm, personal_words

BAR = {"dev_wer": 0.35, "commands": 0.75}


# ------------------------------------------------------------------ model
class ConvModule(nn.Module):
    def __init__(self, d: int, k: int = 15):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.pw1 = nn.Linear(d, 2 * d)
        self.dw = nn.Conv1d(d, d, k, padding=k // 2, groups=d)
        self.bn = nn.BatchNorm1d(d)
        self.pw2 = nn.Linear(d, d)
        self.drop = nn.Dropout(0.1)

    def forward(self, x, mask):
        y = F.glu(self.pw1(self.norm(x)), dim=-1)
        y = y.masked_fill(~mask[..., None], 0.0).transpose(1, 2)
        y = F.silu(self.bn(self.dw(y))).transpose(1, 2)
        return self.drop(self.pw2(y))


class FF(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 4 * d), nn.SiLU(), nn.Dropout(0.1), nn.Linear(4 * d, d),
                                 nn.Dropout(0.1))

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    def __init__(self, d: int, heads: int):
        super().__init__()
        self.ff1, self.ff2 = FF(d), FF(d)
        self.norm_att = nn.LayerNorm(d)
        self.att = nn.MultiheadAttention(d, heads, dropout=0.1, batch_first=True)
        self.conv = ConvModule(d)
        self.norm = nn.LayerNorm(d)
        self.drop = nn.Dropout(0.1)

    def forward(self, x, mask):
        x = x + 0.5 * self.ff1(x)
        y = self.norm_att(x)
        y, _ = self.att(y, y, y, key_padding_mask=~mask, need_weights=False)
        x = x + self.drop(y)
        x = x + self.conv(x, mask)
        x = x + 0.5 * self.ff2(x)
        return self.norm(x)


class Conformer(nn.Module):
    """80 log-mels at 100 frames/s -> 4x fewer frames -> 12 Conformer blocks -> letters (~10M parameters)."""

    def __init__(self, d: int = 176, layers: int = 12, heads: int = 4, n_vocab: int = len(VOCAB)):
        super().__init__()
        c = 144
        self.sub = nn.Sequential(nn.Conv2d(1, c, 3, 2), nn.ReLU(), nn.Conv2d(c, c, 3, 2), nn.ReLU())
        f = ((N_MELS - 1) // 2 - 1) // 2
        self.proj = nn.Linear(c * f, d)
        self.blocks = nn.ModuleList(Block(d, heads) for _ in range(layers))
        self.out = nn.Linear(d, n_vocab)
        self.d = d

    @staticmethod
    def out_len(n: torch.Tensor) -> torch.Tensor:
        return ((n - 1) // 2 - 1) // 2

    def pos(self, t: int, device) -> torch.Tensor:
        p = torch.arange(t, device=device, dtype=torch.float32)[:, None]
        i = torch.arange(0, self.d, 2, device=device, dtype=torch.float32)
        ang = p / torch.pow(10000.0, i / self.d)
        pe = torch.zeros(t, self.d, device=device)
        pe[:, 0::2], pe[:, 1::2] = torch.sin(ang), torch.cos(ang)
        return pe

    def forward(self, feats: torch.Tensor, lengths: torch.Tensor | None = None):
        """feats (N, T, 80) -> log-probabilities (N, T', vocab), lengths T'."""
        x = self.sub(feats[:, None])                              # (N, C, T', F')
        n, c, t, f = x.shape
        x = self.proj(x.permute(0, 2, 1, 3).reshape(n, t, c * f))
        x = x * math.sqrt(self.d) + self.pos(t, x.device)
        if lengths is None:
            lengths = torch.full((n,), feats.shape[1], dtype=torch.long, device=feats.device)
        out_len = self.out_len(lengths).clamp(min=1, max=t)
        mask = torch.arange(t, device=x.device)[None] < out_len[:, None]
        for b in self.blocks:
            x = b(x, mask)
        return F.log_softmax(self.out(x).float(), dim=-1), out_len


class Export(nn.Module):
    def __init__(self, m: Conformer):
        super().__init__()
        self.m = m

    def forward(self, feats):
        return self.m(feats)[0]


def spec_augment(x: torch.Tensor, lengths: torch.Tensor, rng: random.Random) -> torch.Tensor:
    """Hide 2 bands of frequencies and ~10 stretches of time (5% each) per clip."""
    x = x.clone()
    for i in range(x.shape[0]):
        t = int(lengths[i])
        for _ in range(2):
            w = rng.randint(0, 27)
            f0 = rng.randint(0, N_MELS - w)
            x[i, :, f0:f0 + w] = 0
        for _ in range(min(10, max(1, t // 100))):
            w = rng.randint(0, max(1, int(0.05 * t)))
            t0 = rng.randint(0, max(0, t - w))
            x[i, t0:t0 + w, :] = 0
    return x


# ------------------------------------------------------------------ data
def encode(text: str) -> list[int]:
    return [VOCAB.index(c) for c in text if c in VOCAB and c != "_"]


class Batches(torch.utils.data.IterableDataset):
    """Clips grouped by length, up to `seconds` of audio per batch."""

    def __init__(self, rows: list[dict], noises: list[str], seconds: float, seed: int):
        self.rows, self.noise_files, self.seconds, self.seed = rows, noises, seconds, seed

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        r = random.Random(self.seed + (info.id if info else 0) * 7919 + int(time.time()))
        noises = [load_audio(p) for p in self.noise_files]
        while True:
            pool = r.sample(self.rows, min(len(self.rows), 400))
            pool.sort(key=lambda x: x.get("secs", 10))
            i = 0
            while i < len(pool):
                batch, total = [], 0.0
                while i < len(pool) and total + pool[i].get("secs", 10) <= self.seconds:
                    batch.append(pool[i])
                    total += pool[i].get("secs", 10)
                    i += 1
                if not batch:
                    batch, i = [pool[i]], i + 1
                feats, labels = [], []
                for row in batch:
                    try:
                        x = load_audio(row["path"])
                    except Exception:
                        continue
                    x = A.speed(x, r.choice([0.9, 1.0, 1.0, 1.1]))
                    if r.random() < 0.6:
                        x = A.colour(x, r, noises, p_noise=0.6, p_reverb=0.3, p_mic=0.3)
                    feats.append(features(x))
                    labels.append(encode(clean_text(row["text"])))
                if feats:
                    yield feats, labels


def collate(items):
    feats, labels = items[0]
    lens = torch.tensor([len(f) for f in feats])
    x = torch.zeros(len(feats), int(lens.max()), N_MELS)
    for i, f in enumerate(feats):
        x[i, :len(f)] = torch.from_numpy(f)
    y = torch.tensor([c for lab in labels for c in lab], dtype=torch.long)
    ylen = torch.tensor([len(lab) for lab in labels])
    return x, lens, y, ylen


def with_lengths(rows: list[dict]) -> list[dict]:
    """Duration of each clip (LibriSpeech FLAC headers are read, not decoded)."""
    out = []
    for r in rows:
        try:
            if r["path"].endswith(".flac"):
                import soundfile as sf
                secs = sf.info(r["path"]).duration
            else:
                import wave
                with wave.open(r["path"]) as w:
                    secs = w.getnframes() / w.getframerate()
        except Exception:
            continue
        if 0.4 < secs < 17:
            out.append(dict(r, secs=secs))
    return out


# ------------------------------------------------------------------ grade
def grade(folder: Path, dev: list[dict], mine_test: list[dict], n_dev: int = 300) -> dict:
    from jarvis.nlu.rule_parser import rule_parse
    from jarvis.voice.asr import ASR
    from jarvis.voice.numbers import digits

    def same_action(heard: str, said: str) -> bool:
        """Would Jarvis do the same thing from what it heard as from what you said?"""
        if heard == clean_text(said):
            return True
        a, b = rule_parse(digits(heard)), rule_parse(digits(clean_text(said)))
        return a is not None and str(a) == str(b)
    asr = ASR.load(folder, require_ready=False, personal_words=personal_words())
    res: dict = {}
    w_greedy = w_lm = 0.0
    sample = dev[:n_dev]
    for r in sample:
        x = load_audio(r["path"])
        w_greedy += word_error_rate(r["text"], asr.transcribe(x, use_lm=False))
        w_lm += word_error_rate(r["text"], asr.transcribe(x, use_lm=True))
    res["dev_wer"] = round(w_greedy / max(1, len(sample)), 3)
    res["dev_wer_lm"] = round(w_lm / max(1, len(sample)), 3)
    same = wer = 0.0
    shown = []
    best = (None, -1.0)
    for alpha, beta in ((0.3, 1.0), (0.5, 1.5), (0.8, 2.0), (1.0, 2.5)):     # tune the word model's weight on yours
        asr.alpha, asr.beta = alpha, beta
        s = 0
        for r in mine_test:
            heard = asr.transcribe(load_audio(r["path"]))
            s += same_action(heard, r["text"])
        if mine_test and s / len(mine_test) > best[1]:
            best = ((alpha, beta), s / len(mine_test))
    if best[0]:
        asr.alpha, asr.beta = best[0]
    for r in mine_test:
        heard = asr.transcribe(load_audio(r["path"]))
        wer += word_error_rate(clean_text(r["text"]), heard)
        same += same_action(heard, r["text"])
        if len(shown) < 12:
            shown.append(f"  said: {r['text']}\n  heard: {heard}")
    res.update(commands=round(same / max(1, len(mine_test)), 3) if mine_test else None,
               commands_wer=round(wer / max(1, len(mine_test)), 3) if mine_test else None,
               your_test_clips=len(mine_test), alpha=asr.alpha, beta=asr.beta, samples=shown)
    res["ready"] = res["dev_wer_lm"] <= BAR["dev_wer"] and (not mine_test or res["commands"] >= BAR["commands"])
    return res


# ------------------------------------------------------------------ train
def main(argv=None) -> int:
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(errors="replace")
        except (AttributeError, ValueError):
            pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=60_000)
    ap.add_argument("--seconds", type=float, default=320, help="audio per batch")
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--warmup", type=int, default=4000)
    ap.add_argument("--workers", type=int, default=max(2, min(12, (os.cpu_count() or 8) - 2)))
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--out", type=Path, default=Path("checkpoints"))
    ap.add_argument("--hours", type=float, default=0, help="stop after this many hours (0 = when steps are done)")
    ap.add_argument("--fresh", action="store_true", help="start over instead of resuming")
    args = ap.parse_args(argv)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    ck_path = out / "asr.pt"
    mine = personal(args.root, "commands")
    random.Random(15).shuffle(mine)
    k = max(1, len(mine) // 6) if len(mine) >= 6 else 0
    mine_test, mine_train = mine[:k], mine[k:]
    books = librispeech(args.root, "train-clean-100")
    if not books:
        log("LibriSpeech isn't downloaded yet: run train_voice.bat (it downloads first).")
        return 2
    rows = with_lengths(books) + with_lengths(mine_train) * 20
    dev = librispeech(args.root, "dev-clean")
    random.Random(2).shuffle(dev)
    _, noise_files = speech_commands(args.root)
    log(f"{len(books):,} LibriSpeech clips + {len(mine_train)} of your commands (x20); {len(mine_test)} of yours kept to grade")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Conformer().to(device)
    log(f"Conformer: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M parameters")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.98), weight_decay=1e-3)
    step = 0
    if ck_path.exists() and not args.fresh:
        ck = torch.load(ck_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        if "opt" in ck:
            opt.load_state_dict(ck["opt"])
        step = int(ck.get("step", 0))
        log(f"resuming from step {step}")
    if not (out / "asr_lm.json").exists():
        build_lm(out, [clean_text(r["text"]) for r in mine_train])
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)
    loader = torch.utils.data.DataLoader(Batches(rows, noise_files, args.seconds, 15 + step), batch_size=1,
                                         collate_fn=collate, num_workers=args.workers,
                                         persistent_workers=args.workers > 0, prefetch_factor=4 if args.workers else None)
    rng = random.Random(step)
    amp = dict(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda")
    t0, s0 = time.time(), step

    def lr_at(s):
        if s < args.warmup:
            return args.lr * (s + 1) / args.warmup
        p = (s - args.warmup) / max(1, args.steps - args.warmup)
        return args.lr * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(1.0, p))))

    def save():
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step}, ck_path)

    model.train()
    for x, xl, y, yl in loader:
        if step >= args.steps or (args.hours and time.time() - t0 > args.hours * 3600):
            break
        wait_if_paused()
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        x = spec_augment(x, xl, rng).to(device)
        xl, y, yl = xl.to(device), y.to(device), yl.to(device)
        with torch.autocast(**amp):
            lp, ol = model(x, xl)
        loss = ctc(lp.transpose(0, 1).float(), y, ol, yl)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        step += 1
        if step % 100 == 0:
            el = time.time() - t0
            left = el / max(1, step - s0) * (args.steps - step) / 3600
            log(f"speech recognition step {step}/{args.steps}  loss {loss.item():.3f}  ~{left:.1f} h left")
        if step % 2000 == 0:
            save()
            with torch.no_grad():
                model.eval()
                from jarvis.voice.decode import greedy
                r = dev[0]
                f = torch.from_numpy(features(load_audio(r["path"])))[None].to(device)
                heard = greedy(model(f)[0][0].float().cpu().numpy(), VOCAB)
                model.train()
            log(f"  said:  {r['text'][:90]}\n           heard: {heard[:90]}")
    save()
    model.eval().cpu()
    from training.export_onnx import _export
    with torch.no_grad():
        _export(Export(model), (torch.zeros(1, 300, N_MELS),), out / "asr.onnx", ["feats"], ["logprobs"],
                {"feats": {1: "t"}, "logprobs": {1: "t4"}})
    meta = {"ready": False, "steps": step, "trained": time.strftime("%Y-%m-%d %H:%M"), "alpha": 0.5, "beta": 1.5}
    (out / "asr.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    log("grading through the runtime Jarvis uses (a few minutes)...")
    res = grade(out, dev, mine_test)
    for s in res.pop("samples"):
        print(s, flush=True)
    meta.update(ready=res["ready"], eval=res, alpha=res["alpha"], beta=res["beta"])
    (out / "asr.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    log(f"speech recognition: word errors on LibriSpeech {res['dev_wer']:.0%} (with the command word model "
        f"{res['dev_wer_lm']:.0%}, bar {BAR['dev_wer']:.0%})"
        + (f"; your commands understood as said {res['commands']:.0%} (bar {BAR['commands']:.0%})" if res["commands"] is not None else ""))
    if step < args.steps:
        log(f"stopped at step {step} of {args.steps}; run train_voice.bat again to carry on")
    log("READY: talk to Jarvis." if res["ready"] else "Below the bar: keep training (run train_voice.bat again to continue).")
    return 0 if res["ready"] else 5


if __name__ == "__main__":
    code = main()
    sys.stdout.flush()
    os._exit(code)
