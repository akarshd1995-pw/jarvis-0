"""Sound in and out with nothing to install: WAV files, resampling, the microphone (Windows waveIn via ctypes)
and playback (winsound). All audio inside Jarvis is mono float32 in -1..1 at RATE Hz unless a function says so."""
from __future__ import annotations

import io
import sys
import threading
import time
import wave
from collections import deque
from typing import Callable

import numpy as np

RATE = 16_000                    # what the wake word and speech recognition hear


def read_wav(path_or_bytes) -> tuple[np.ndarray, int]:
    """(mono float32 samples, sample rate) from a 16/24/32-bit PCM or 8-bit WAV."""
    src = io.BytesIO(path_or_bytes) if isinstance(path_or_bytes, (bytes, bytearray)) else str(path_or_bytes)
    with wave.open(src, "rb") as w:
        n, ch, width, rate = w.getnframes(), w.getnchannels(), w.getsampwidth(), w.getframerate()
        raw = w.readframes(n)
    if width == 1:
        x = (np.frombuffer(raw, np.uint8).astype(np.float32) - 128) / 128
    elif width == 2:
        x = np.frombuffer(raw, "<i2").astype(np.float32) / 32768
    elif width == 3:
        b = np.frombuffer(raw, np.uint8).reshape(-1, 3)
        v = (b[:, 0].astype(np.int32) | (b[:, 1].astype(np.int32) << 8) | (b[:, 2].astype(np.int32) << 16))
        x = (np.where(v >= 1 << 23, v - (1 << 24), v)).astype(np.float32) / (1 << 23)
    else:
        x = np.frombuffer(raw, "<i4").astype(np.float32) / 2 ** 31
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    return x, rate


def wav_bytes(x: np.ndarray, rate: int = RATE) -> bytes:
    pcm = (np.clip(x, -1, 1) * 32767).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm.tobytes())
    return buf.getvalue()


def write_wav(path, x: np.ndarray, rate: int = RATE) -> None:
    with open(path, "wb") as f:
        f.write(wav_bytes(x, rate))


def resample(x: np.ndarray, src: int, dst: int) -> np.ndarray:
    """Band-limited resampling through the spectrum (exact for whole clips; fine for speech)."""
    if src == dst or len(x) == 0:
        return x.astype(np.float32)
    n = int(round(len(x) * dst / src))
    X = np.fft.rfft(x)
    m = n // 2 + 1
    Y = np.zeros(m, np.complex128)
    k = min(len(X), m)
    Y[:k] = X[:k]
    return (np.fft.irfft(Y, n) * (n / len(x))).astype(np.float32)


def play(x: np.ndarray, rate: int, wait: bool = True) -> None:
    """Play samples on the default speaker (Windows); a no-op elsewhere."""
    if sys.platform != "win32":
        return
    import winsound
    data = wav_bytes(x, rate)
    flags = winsound.SND_MEMORY | (0 if wait else winsound.SND_ASYNC)
    if not wait:                 # SND_ASYNC with SND_MEMORY isn't allowed: write a temp file
        import os
        import tempfile
        fd, path = tempfile.mkstemp(suffix=".wav", prefix="jarvis_say_")
        os.write(fd, data)
        os.close(fd)
        winsound.PlaySound(path, winsound.SND_FILENAME | winsound.SND_ASYNC)
        return
    winsound.PlaySound(data, flags)


def stop_playing() -> None:
    if sys.platform == "win32":
        import winsound
        winsound.PlaySound(None, 0)


class Mic:
    """The default microphone as a stream of 16 kHz mono chunks (Windows waveIn, no packages).

        with Mic(on_chunk) as mic: ...       on_chunk(np.ndarray float32, `chunk_ms` long) runs on a background thread
    """

    def __init__(self, on_chunk: Callable[[np.ndarray], None], chunk_ms: int = 100, device: int = -1):
        self.on_chunk, self.chunk = on_chunk, int(RATE * chunk_ms / 1000)
        self.device = device
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.error: str | None = None

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *exc):
        self.stop()

    def start(self) -> None:
        if sys.platform != "win32":
            self.error = "the microphone works on Windows only"
            return
        self._thread = threading.Thread(target=self._run, daemon=True, name="mic")
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)

    def _run(self) -> None:
        import ctypes
        from ctypes import wintypes
        winmm = ctypes.windll.winmm

        class WAVEFORMATEX(ctypes.Structure):
            _fields_ = [("wFormatTag", wintypes.WORD), ("nChannels", wintypes.WORD), ("nSamplesPerSec", wintypes.DWORD),
                        ("nAvgBytesPerSec", wintypes.DWORD), ("nBlockAlign", wintypes.WORD),
                        ("wBitsPerSample", wintypes.WORD), ("cbSize", wintypes.WORD)]

        class WAVEHDR(ctypes.Structure):
            pass
        WAVEHDR._fields_ = [("lpData", ctypes.c_void_p), ("dwBufferLength", wintypes.DWORD),
                            ("dwBytesRecorded", wintypes.DWORD), ("dwUser", ctypes.c_void_p),
                            ("dwFlags", wintypes.DWORD), ("dwLoops", wintypes.DWORD),
                            ("lpNext", ctypes.POINTER(WAVEHDR)), ("reserved", ctypes.c_void_p)]
        fmt = WAVEFORMATEX(1, 1, RATE, RATE * 2, 2, 16, 0)
        h = ctypes.c_void_p()
        winmm.waveInOpen.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint, ctypes.POINTER(WAVEFORMATEX),
                                     ctypes.c_void_p, ctypes.c_void_p, wintypes.DWORD]
        for f in ("waveInPrepareHeader", "waveInAddBuffer", "waveInUnprepareHeader"):
            getattr(winmm, f).argtypes = [ctypes.c_void_p, ctypes.POINTER(WAVEHDR), ctypes.c_uint]
        for f in ("waveInStart", "waveInStop", "waveInReset", "waveInClose"):
            getattr(winmm, f).argtypes = [ctypes.c_void_p]
        dev = ctypes.c_uint(self.device & 0xFFFFFFFF)                 # -1 = WAVE_MAPPER, the default mic
        rc = winmm.waveInOpen(ctypes.byref(h), dev, ctypes.byref(fmt), None, None, 0)
        if rc != 0:
            self.error = f"couldn't open the microphone (error {rc}); is one plugged in and allowed in Privacy settings?"
            return
        nbytes = self.chunk * 2
        bufs = [ctypes.create_string_buffer(nbytes) for _ in range(6)]
        hdrs = [WAVEHDR(ctypes.cast(b, ctypes.c_void_p), nbytes, 0, None, 0, 0, None, None) for b in bufs]
        size = ctypes.sizeof(WAVEHDR)
        try:
            for hd in hdrs:
                winmm.waveInPrepareHeader(h, ctypes.byref(hd), size)
                winmm.waveInAddBuffer(h, ctypes.byref(hd), size)
            winmm.waveInStart(h)
            i = 0
            while not self._stop.is_set():
                hd = hdrs[i]
                if hd.dwFlags & 0x1:                                     # WHDR_DONE
                    n = hd.dwBytesRecorded
                    x = np.frombuffer(ctypes.string_at(hd.lpData, n), "<i2").astype(np.float32) / 32768
                    hd.dwFlags &= ~0x1
                    winmm.waveInAddBuffer(h, ctypes.byref(hd), size)
                    i = (i + 1) % len(hdrs)
                    try:
                        self.on_chunk(x)
                    except Exception:                                    # a listener bug must not kill the mic
                        pass
                else:
                    time.sleep(0.01)
        finally:
            winmm.waveInStop(h)
            winmm.waveInReset(h)
            for hd in hdrs:
                winmm.waveInUnprepareHeader(h, ctypes.byref(hd), size)
            winmm.waveInClose(h)


class Ring:
    """The last `seconds` of audio, for the wake word to look back over."""

    def __init__(self, seconds: float):
        self.max = int(RATE * seconds)
        self.parts: deque[np.ndarray] = deque()
        self.n = 0

    def add(self, x: np.ndarray) -> None:
        self.parts.append(x)
        self.n += len(x)
        while self.n - len(self.parts[0]) >= self.max:
            self.n -= len(self.parts.popleft())

    def last(self, seconds: float) -> np.ndarray:
        if not self.parts:
            return np.zeros(0, np.float32)
        x = np.concatenate(list(self.parts))
        return x[-int(RATE * seconds):]
