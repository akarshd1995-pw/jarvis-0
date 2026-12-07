"""Speech recognition: our own Conformer (~10M parameters) hears letters; the command word model picks words.

    asr = ASR.load(checkpoints)          # None until train_voice.bat has trained one that passed its grade
    asr.transcribe(samples_16k)          # -> "open spotify and play lofi"
"""
from __future__ import annotations

import json
import threading
from pathlib import Path

import numpy as np

from .audio import RATE
from .decode import WordLM, beam_search, greedy
from .features import log_mel, normalize

VOCAB = "_ abcdefghijklmnopqrstuvwxyz'"           # 0 = CTC blank
N_MELS = 80


def features(x: np.ndarray) -> np.ndarray:
    return normalize(log_mel(x, RATE, n_mels=N_MELS))


class ASR:
    def __init__(self, sess, meta: dict, lm: WordLM | None = None):
        self.sess, self.meta, self.lm = sess, meta, lm
        self.alpha = float(meta.get("alpha", 0.5))
        self.beta = float(meta.get("beta", 1.5))

    @classmethod
    def load(cls, folder: Path, require_ready: bool = True, personal_words=()) -> "ASR | None":
        folder = Path(folder)
        meta_p, onnx_p = folder / "asr.json", folder / "asr.onnx"
        if not (meta_p.exists() and onnx_p.exists()):
            return None
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        if require_ready and not meta.get("ready"):
            return None
        from ..onnxutil import session
        lm = WordLM.load(folder / "asr_lm.json")
        if lm is not None and personal_words:
            lm.add_words(personal_words)
        return cls(session(onnx_p, threads=4, int8=False, name="speech recognition"), meta, lm)

    def logprobs(self, x: np.ndarray) -> np.ndarray:
        f = features(x)[None]
        return self.sess.run(["logprobs"], {"feats": f})[0][0]

    def transcribe(self, x: np.ndarray, use_lm: bool = True) -> str:
        if len(x) < RATE // 4:
            return ""
        lp = self.logprobs(x)
        if use_lm and self.lm is not None:
            return beam_search(lp, VOCAB, self.lm, alpha=self.alpha, beta=self.beta)
        return greedy(lp, VOCAB)


_CACHE: dict = {}
_LOCK = threading.Lock()


def get_asr(folder: Path, personal_words=()) -> ASR | None:
    with _LOCK:
        key = str(folder)
        if key not in _CACHE:
            try:
                _CACHE[key] = ASR.load(folder, personal_words=personal_words)
            except Exception:
                _CACHE[key] = None
        return _CACHE[key]


def word_error_rate(ref: str, hyp: str) -> float:
    r, h = ref.split(), hyp.split()
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
            prev, d[j] = d[j], cur
    return d[len(h)] / max(1, len(r))
