"""The wake word "Jarvis": a tiny model (~60k parameters) looks at the last second of sound ten times a second.

It fires when two looks in a row are sure enough, then rests 1.5 s so one "Jarvis" is one wake-up. Quiet moments
aren't looked at (no one is talking), so it costs almost nothing while you work. The model is trained on your own
recordings of "Jarvis" against 100k other words, read books and noise (train_voice.bat), and only runs once it
passes its grade.
"""
from __future__ import annotations

import json
import threading
from pathlib import Path

import numpy as np

from .audio import RATE, Ring
from .features import log_mel, normalize, speech_level

WINDOW_S = 1.0
N_MELS = 40


def window_features(x: np.ndarray) -> np.ndarray:
    """(1, 1, 101, 40): the last second, padded at the front if shorter."""
    n = int(RATE * WINDOW_S)
    x = x[-n:]
    if len(x) < n:
        x = np.concatenate([np.zeros(n - len(x), np.float32), x])
    return normalize(log_mel(x, RATE, n_mels=N_MELS))[None, None]


class Wake:
    def __init__(self, sess, meta: dict):
        self.sess, self.meta = sess, meta
        self.threshold = float(meta.get("threshold", 0.8))

    @classmethod
    def load(cls, folder: Path, require_ready: bool = True) -> "Wake | None":
        folder = Path(folder)
        meta_p, onnx_p = folder / "wake.json", folder / "wake.onnx"
        if not (meta_p.exists() and onnx_p.exists()):
            return None
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        if require_ready and not meta.get("ready"):
            return None
        from ..onnxutil import session
        return cls(session(onnx_p, threads=1, int8=False, name="wake word"), meta)

    def scores(self, feats: np.ndarray) -> np.ndarray:
        """P("Jarvis") for a batch of windows (N, 1, 101, 40)."""
        logits = self.sess.run(["logits"], {"feats": feats.astype(np.float32)})[0]
        z = logits - logits.max(axis=1, keepdims=True)
        p = np.exp(z) / np.exp(z).sum(axis=1, keepdims=True)
        return p[:, 1]

    def detector(self) -> "Detector":
        return Detector(lambda f: float(self.scores(f)[0]), self.threshold)


class Detector:
    """Streaming: feed() 100 ms chunks; True once per "Jarvis"."""

    def __init__(self, score, threshold: float, need: int = 2, rest_s: float = 1.5, quiet_dbfs: float = -55.0):
        self.score, self.threshold, self.need = score, threshold, need
        self.ring = Ring(WINDOW_S + 0.3)
        self.hits, self.rest, self.quiet, self.rest_s = 0, 0.0, quiet_dbfs, rest_s
        self.last_p = 0.0
        self.lock = threading.Lock()

    def feed(self, chunk: np.ndarray) -> bool:
        with self.lock:
            self.ring.add(chunk)
            dt = len(chunk) / RATE
            if self.rest > 0:
                self.rest -= dt
                self.hits = 0
                return False
            x = self.ring.last(WINDOW_S)
            if speech_level(x) < self.quiet:                   # no one talking: don't even look
                self.hits, self.last_p = 0, 0.0
                return False
            self.last_p = p = self.score(window_features(x))
            self.hits = self.hits + 1 if p >= self.threshold else 0
            if self.hits >= self.need:
                self.hits, self.rest = 0, self.rest_s
                return True
            return False


def stream_scores(score_batch, x: np.ndarray, quiet_dbfs: float = -55.0, chunk: int = RATE // 10,
                  batch: int = 256) -> np.ndarray:
    """What the live detector would see every 100 ms over a long recording: P("Jarvis") per step (0 when quiet).
    Scored in batches, so grading many thresholds costs one pass."""
    n = int(RATE * WINDOW_S)
    ends = list(range(chunk, len(x) + 1, chunk))
    out = np.zeros(len(ends), np.float32)
    feats, idx = [], []
    for k, e in enumerate(ends):
        w = x[max(0, e - n):e]
        if speech_level(w) < quiet_dbfs:
            continue
        feats.append(window_features(w))
        idx.append(k)
        if len(feats) == batch:
            out[idx] = score_batch(np.concatenate(feats))
            feats, idx = [], []
    if feats:
        out[idx] = score_batch(np.concatenate(feats))
    return out


def count_wakes(scores: np.ndarray, threshold: float, need: int = 2, rest_steps: int = 15) -> int:
    """The live detector's rule (two looks in a row, then rest) replayed over precomputed scores."""
    n, hits, rest = 0, 0, 0
    for p in scores:
        if rest > 0:
            rest -= 1
            hits = 0
            continue
        hits = hits + 1 if p >= threshold else 0
        if hits >= need:
            n, hits, rest = n + 1, 0, rest_steps
    return n
