"""Log-mel spectrograms in NumPy: the one definition the wake word, speech recognition and the voice all use,
in training and at run time alike (so what a model learned from is exactly what it hears)."""
from __future__ import annotations

import functools

import numpy as np


@functools.lru_cache(maxsize=8)
def mel_filters(rate: int, n_fft: int, n_mels: int, fmin: float, fmax: float) -> np.ndarray:
    def hz_to_mel(f):
        return 2595.0 * np.log10(1.0 + f / 700.0)

    def mel_to_hz(m):
        return 700.0 * (10 ** (m / 2595.0) - 1.0)
    mels = np.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2)
    hz = mel_to_hz(mels)
    bins = np.fft.rfftfreq(n_fft, 1.0 / rate)
    fb = np.zeros((n_mels, len(bins)), np.float32)
    for i in range(n_mels):
        lo, mid, hi = hz[i], hz[i + 1], hz[i + 2]
        up = (bins - lo) / max(mid - lo, 1e-9)
        down = (hi - bins) / max(hi - mid, 1e-9)
        fb[i] = np.maximum(0, np.minimum(up, down))
    fb *= (2.0 / (hz[2:] - hz[:-2]))[:, None]                     # equal area (Slaney)
    return fb


@functools.lru_cache(maxsize=8)
def _window(n: int) -> np.ndarray:
    return np.hanning(n + 1)[:-1].astype(np.float32)


def log_mel(x: np.ndarray, rate: int = 16_000, n_mels: int = 80, win_ms: float = 25, hop_ms: float = 10,
            fmin: float = 20, fmax: float | None = None, n_fft: int | None = None, hop: int | None = None,
            win: int | None = None) -> np.ndarray:
    """(frames, n_mels) natural-log mel energies (floor 1e-5). Frames are centred: frame t covers t*hop."""
    win = win or int(rate * win_ms / 1000)
    hop = hop or int(rate * hop_ms / 1000)
    n_fft = n_fft or 1 << (win - 1).bit_length()
    x = np.asarray(x, np.float32)
    pad = n_fft // 2
    xp = np.pad(x, (pad, pad), mode="reflect") if len(x) > pad else np.pad(x, (pad, pad))
    n = 1 + (len(xp) - n_fft) // hop
    if n <= 0:
        return np.zeros((0, n_mels), np.float32)
    idx = np.arange(n_fft)[None, :] + hop * np.arange(n)[:, None]
    frames = xp[idx]
    w = np.zeros(n_fft, np.float32)
    off = (n_fft - win) // 2
    w[off:off + win] = _window(win)
    spec = np.abs(np.fft.rfft(frames * w, axis=1)) ** 2
    fb = mel_filters(rate, n_fft, n_mels, fmin, fmax or rate / 2)
    return np.log(np.maximum(spec @ fb.T, 1e-5)).astype(np.float32)


def normalize(feats: np.ndarray) -> np.ndarray:
    """Per-utterance mean/variance normalisation (microphones differ; this takes the difference out)."""
    if len(feats) == 0:
        return feats
    return ((feats - feats.mean(axis=0)) / (feats.std(axis=0) + 1e-5)).astype(np.float32)


def speech_level(x: np.ndarray) -> float:
    """Loudness in dBFS of the loudest 10% of 20 ms frames (a quick 'is anyone talking' measure)."""
    if len(x) < 320:
        return -100.0
    f = x[: len(x) // 320 * 320].reshape(-1, 320)
    e = np.sqrt((f ** 2).mean(axis=1) + 1e-12)
    top = np.sort(e)[-max(1, len(e) // 10):].mean()
    return float(20 * np.log10(top + 1e-12))
