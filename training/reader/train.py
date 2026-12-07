"""Fine-tune Jarvis-LM's pretrained base into the document reader, export it, grade it.

    python -m training.reader.train            (train_reader.bat does this; about 30-60 minutes on the RTX 5070)

Data: generated personal documents (datagen/generate_docs_qa.py) plus SQuAD 2.0 when it can be downloaded. The
reader learns to write the answer copied from the passages, or "[none]". Loss is only on the answer.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import torch

from jarvis.actions.training import wait_if_paused
from jarvis.nlg.readfmt import encode_reading
from training.lm.data import State, lr_at, sft_batch
from training.lm.model import export_npz, load_checkpoint, save_checkpoint
from training.reader.grade import BAR, grade
from training.tokenizer import BPETokenizer


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S "), msg, flush=True)


def encode_rows(rows: list[dict], tok, max_len: int) -> list[tuple[list[int], list[int]]]:
    out = []
    for r in rows:
        ids, mask = encode_reading(tok, [tuple(p) for p in r["passages"]], r["question"], r["answer"])
        if len(ids) <= max_len:
            out.append((ids, mask))
    return out


def main(argv=None) -> int:
    for stream in (sys.stdout, sys.stderr):               # Windows consoles can't print "₹": never crash on a sample
        try:
            stream.reconfigure(errors="replace")
        except (AttributeError, ValueError):
            pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=Path, default=Path("checkpoints/lm_pretrain.pt"))
    ap.add_argument("--docs", type=Path, default=Path("data/docqa"))
    ap.add_argument("--squad", type=Path, default=Path("data/squad"))
    ap.add_argument("--no-squad", action="store_true")
    ap.add_argument("--tokenizer", type=Path, default=Path("checkpoints/lm_tokenizer.json"))
    ap.add_argument("--out", type=Path, default=Path("checkpoints/lm_reader.pt"))
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--n-docs", type=int, default=200_000)
    ap.add_argument("--seed", type=int, default=36)
    args = ap.parse_args(argv)
    folder = args.out.parent
    state = State(folder / "reader_state.json")
    tok = BPETokenizer.load(args.tokenizer)
    from datagen.generate_docs_qa import VERSION
    stamp = args.docs / "version.txt"
    if not (args.docs / "train.jsonl").exists() or not stamp.exists() or stamp.read_text().strip() != VERSION:
        log("writing practice documents...")
        from datagen import generate_docs_qa
        generate_docs_qa.main(["--n", str(args.n_docs), "--out", str(args.docs)])
        stamp.write_text(VERSION)
    rows = [json.loads(line) for line in open(args.docs / "train.jsonl", encoding="utf-8")]
    squad_rows: list[dict] = []
    squad_dev = None
    if not args.no_squad:
        try:
            from training.reader import squad
            files = squad.download(args.squad)
            sq = squad.examples(files["train"], seed=args.seed)
            squad_rows = sq
            squad_dev = files["dev"]
            log(f"added {len(sq):,} SQuAD 2.0 questions (CC BY-SA 4.0)")
        except Exception as e:                                   # offline is fine: documents alone
            log(f"SQuAD not available ({e}); training on the practice documents only")
    random.Random(args.seed).shuffle(rows)
    val = encode_rows([json.loads(line) for line in open(args.docs / "val.jsonl", encoding="utf-8")], tok, args.max_len)
    log(f"{len(rows):,} practice-document questions + {len(squad_rows):,} SQuAD (half each), {len(val):,} for validation, {args.steps} steps")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = load_checkpoint(args.base, device)
    opt = torch.optim.AdamW(model.param_groups(0.01), lr=args.lr, betas=(0.9, 0.95), fused=device.type == "cuda")
    amp = dict(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda")
    rng = random.Random(args.seed)
    state.update(stage="training", steps=args.steps)

    def sample(n):                       # encoded as needed: a few hundred thousand questions needn't wait up front
        out = []
        while len(out) < n:
            # half general reading (SQuAD: any text, any question), half your kind of documents
            pool = squad_rows if squad_rows and rng.random() < 0.5 else rows
            out += encode_rows([rng.choice(pool)], tok, args.max_len)
        return out

    def batch_loss(examples):
        x, y = sft_batch(examples, max_len=args.max_len)
        with torch.autocast(**amp):
            _, loss = model(torch.from_numpy(x).to(device), torch.from_numpy(y).to(device))
        return loss

    @torch.no_grad()
    def val_loss():
        model.eval()
        tot = [batch_loss(val[i:i + args.batch]).item() for i in range(0, min(len(val), 20 * args.batch), args.batch)]
        model.train()
        return sum(tot) / max(1, len(tot))

    log(f"before training: validation loss on answers {val_loss():.3f}")
    model.train()
    for step in range(args.steps):
        wait_if_paused()
        for g in opt.param_groups:
            g["lr"] = lr_at(step, args.steps, args.lr, 200)
        loss = batch_loss(sample(args.batch))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if (step + 1) % 50 == 0:
            left = int((args.steps - step - 1) * (time.time() - t0) / (step + 1) / 60) if step else 0
            log(f"step {step + 1}/{args.steps}  loss {loss.item():.3f}  ~{left} min left")
        if step == 0:
            t0 = time.time()
        if (step + 1) % 1000 == 0 or step + 1 == args.steps:
            log(f"validation loss on answers {val_loss():.3f}")
    save_checkpoint(args.out, model, None, step=args.steps)
    export_npz(model, folder / "lm_reader.npz")
    cfg = model.cfg
    meta = {**cfg.to_dict(), "ready": False, "trained": time.strftime("%Y-%m-%d %H:%M"), "params": cfg.params()}
    (folder / "reader.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    log("exported checkpoints/lm_reader.npz; grading it through the runtime Jarvis uses (a few minutes)...")
    res, samples = grade(folder, args.docs / "test.jsonl", squad_dev)
    meta.update(ready=res["ready"], eval=res, show_at=res["show_at"])
    (folder / "reader.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    state.update(stage="done", eval=res)
    for s in samples:
        print(s)
    print(f"best score = {res['exact']:.3f}", flush=True)
    log(f"new document types {res['exact_new_types']:.0%}, new layouts {res['exact_new_layouts']:.0%}; "
        f"misses: {res['misses']}; near-misses fixed from the document's words: {res['snapped']}")
    log(f"answers shown when at least {res['show_at']:.2f} sure: {res['shown']:.0%} of its answers, "
        f"{(res['shown_right'] or 0):.0%} of them right; below that Jarvis quotes the passage")
    log(f"exact {res['exact']:.0%} (bar {BAR['exact']:.0%})  abstains when it should {res['abstain']:.0%} "
        f"(bar {BAR['abstain']:.0%})  answered when it shouldn't {res['false']:.0%} (max {BAR['false_max']:.0%})"
        + (f"  SQuAD exact {res['squad_exact']:.0%}" if res["squad_exact"] is not None else ""))
    log("READY: ask Jarvis about your documents." if res["ready"] else
        "Below the bar: Jarvis shows the most relevant passage instead of an answer.")
    return 0 if res["ready"] else 5


if __name__ == "__main__":
    sys.exit(main())
