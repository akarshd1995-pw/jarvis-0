"""The command word model for speech recognition: what people say to Jarvis, plus your own names (no PyTorch)."""
from __future__ import annotations

import json
import random
from pathlib import Path

from .data import clean_text, log


def command_sentences(n: int = 150_000, seed: int = 15) -> list[str]:
    """What people say to Jarvis, from the intent model's own sentence generators (clean, no typos)."""
    from datagen.generate_intents import GENERATORS, Ctx, L, R
    gens = [g for g, _ in GENERATORS] if isinstance(GENERATORS[0], tuple) else GENERATORS
    weights = [w for _, w in GENERATORS] if isinstance(GENERATORS[0], tuple) else [1] * len(gens)
    rng = random.Random(seed)
    out = []
    for i in range(n):
        g = rng.choices(gens, weights)[0]
        c = Ctx(random.Random(rng.randrange(1 << 30)), "train")
        try:
            _, text, _ = g(c)
        except Exception:
            continue
        t = clean_text(text.replace(L, "").replace(R, ""))
        if t:
            out.append(t)
    return out


def personal_words() -> list[str]:
    """Your apps, folders and projects, as words the recogniser should know."""
    try:
        from jarvis.config import Config
        from jarvis.voice.words import personal_words as words
        return words(Path(Config.load(None).data_dir))
    except Exception:
        return []


def build_lm(out: Path, extra: list[str]) -> None:
    from jarvis.voice.decode import WordLM
    log("building the command word model from Jarvis's training sentences...")
    sents = command_sentences()
    lm = WordLM.build(sents + extra, extra_words=personal_words())
    lm.save(out / "asr_lm.json")
    log(f"  {len(lm.uni):,} words, {sum(len(v) for v in lm.bi.values()):,} word pairs")


