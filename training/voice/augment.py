"""Making a few recordings sound like many: other rooms, other microphones, noise, faster and slower speech."""
from __future__ import annotations

import random

import numpy as np

from jarvis.voice.audio import resample


def speed(x: np.ndarray, factor: float) -> np.ndarray:
    """Faster (>1) or slower (<1) speech, pitch moving with it (like a tape)."""
    if abs(factor - 1) < 1e-3:
        return x
    return resample(x, int(16000 * factor), 16000)


def gain(x: np.ndarray, db: float) -> np.ndarray:
    return (x * 10 ** (db / 20)).astype(np.float32)


def rms(x: np.ndarray) -> float:
    return float(np.sqrt((x.astype(np.float64) ** 2).mean() + 1e-12))


def mix(x: np.ndarray, noise: np.ndarray, snr_db: float, rng: random.Random) -> np.ndarray:
    """x plus a random stretch of noise at the given signal-to-noise ratio."""
    if len(noise) < len(x):
        noise = np.tile(noise, len(x) // max(1, len(noise)) + 1)
    k = rng.randrange(0, len(noise) - len(x) + 1)
    n = noise[k:k + len(x)]
    scale = rms(x) / (rms(n) * 10 ** (snr_db / 20) + 1e-9)
    return (x + n * scale).astype(np.float32)


def reverb(x: np.ndarray, rng: random.Random, rate: int = 16000) -> np.ndarray:
    """A synthetic room: decaying noise as the impulse response (RT60 0.15-0.7 s)."""
    rt60 = rng.uniform(0.15, 0.7)
    n = int(rate * rt60)
    t = np.arange(n) / rate
    ir = np.random.default_rng(rng.randrange(1 << 30)).standard_normal(n) * np.exp(-6.9 * t / rt60)
    ir[0] = 1.0
    ir /= np.sqrt((ir ** 2).sum())
    y = np.fft.irfft(np.fft.rfft(x, len(x) + n) * np.fft.rfft(ir, len(x) + n), len(x) + n)[:len(x)]
    return (y * (rms(x) / (rms(y) + 1e-9))).astype(np.float32)


def phone_mic(x: np.ndarray, rng: random.Random) -> np.ndarray:
    """A cheaper microphone: less bass and treble (a band-pass in the spectrum)."""
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1 / 16000)
    lo, hi = rng.uniform(80, 300), rng.uniform(3400, 7500)
    X *= 1 / (1 + (lo / np.maximum(f, 1)) ** 2) / (1 + (f / hi) ** 4)
    return np.fft.irfft(X, len(x)).astype(np.float32)


def trim(x: np.ndarray, top_db: float = 35.0, pad_s: float = 0.08) -> np.ndarray:
    """Cut the quiet before and after the speech."""
    if len(x) < 320:
        return x
    f = x[: len(x) // 160 * 160].reshape(-1, 160)
    e = 20 * np.log10(np.sqrt((f ** 2).mean(axis=1)) + 1e-9)
    loud = np.nonzero(e > e.max() - top_db)[0]
    if len(loud) == 0:
        return x
    pad = int(pad_s * 100)
    a, b = max(0, loud[0] - pad), min(len(e), loud[-1] + 1 + pad)
    return x[a * 160:b * 160]


def colour(x: np.ndarray, rng: random.Random, noises: list[np.ndarray], babble: list[np.ndarray] | None = None,
           p_noise: float = 0.75, p_reverb: float = 0.35, p_mic: float = 0.3) -> np.ndarray:
    """A random mix of the above (each recording heard as if in a different place)."""
    if rng.random() < p_reverb:
        x = reverb(x, rng)
    if rng.random() < p_mic:
        x = phone_mic(x, rng)
    if rng.random() < p_noise and noises:
        x = mix(x, rng.choice(noises), rng.uniform(3, 30), rng)
    if babble and rng.random() < 0.25:
        x = mix(x, rng.choice(babble), rng.uniform(8, 25), rng)
    x = gain(x, rng.uniform(-18, 6))
    return np.clip(x, -1, 1).astype(np.float32)
