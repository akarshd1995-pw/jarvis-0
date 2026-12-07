"""Listening: wake word or hotkey -> record until you stop talking -> recognise -> Jarvis acts -> spoken reply.

    l = Listener(on_text, asr_loader, wake_loader)       on_text(text) runs the command (and speaks the reply)
    l.start()            # opens the microphone; with a trained wake word, listens for "Jarvis"
    l.begin("hotkey")    # push-to-talk: listen for one command now

Endpointing: speech starts when the sound rises well above the room's own noise; the command ends after 0.8 s of
quiet (or 10 s at most). Nothing is recorded or kept: audio lives in memory only until it's turned into words.
"""
from __future__ import annotations

import logging
import threading
import time
from typing import Callable

import numpy as np

from .audio import RATE, Mic, Ring
from .features import speech_level
from .numbers import digits
from . import speak as S

log = logging.getLogger(__name__)


class Listener:
    def __init__(self, on_text: Callable[[str], None], asr_loader: Callable[[], object],
                 wake_loader: Callable[[], object] | None = None, mic_factory=Mic,
                 on_state: Callable[[str], None] | None = None, quiet_s: float = 0.8, max_s: float = 10.0,
                 wait_s: float = 5.0, chimes: bool = True):
        self.on_text, self.asr_loader, self.wake_loader = on_text, asr_loader, wake_loader
        self.mic_factory, self.on_state = mic_factory, on_state or (lambda s: None)
        self.quiet_s, self.max_s, self.wait_s, self.chimes = quiet_s, max_s, wait_s, chimes
        self.state = "off"
        self.mic = None
        self.detector = None
        self.pre = Ring(0.5)
        self.buf: list[np.ndarray] = []
        self.floor = -60.0                       # the room's own noise level (dBFS), learnt while waiting
        self.started = False
        self.heard_s = self.quiet_run = self.waited = 0.0
        self.lock = threading.Lock()
        self.error: str | None = None
        self.wake_on = False

    # ---------------------------------------------------------- control
    def start(self) -> bool:
        """Listen for the wake word (only if one is trained and passed its grade). False = push-to-talk only."""
        if self.wake_loader:
            w = self.wake_loader()
            if w is not None:
                self.detector = w.detector()
                self.wake_on = True
        if not self.wake_on:
            return False
        self.mic = self.mic_factory(self.feed)
        self.mic.start()
        self.error = getattr(self.mic, "error", None)
        self._set("waiting")
        return True

    def stop(self) -> None:
        if self.mic:
            self.mic.stop()
            self.mic = None
        self.wake_on = False
        self._set("off")

    def begin(self, source: str = "hotkey") -> None:
        """Listen for one command now (the wake word or the push-to-talk hotkey)."""
        if self.mic is None:                          # push-to-talk with the mic closed: open it for this command
            self.mic = self.mic_factory(self.feed)
            self.mic.start()
            self.error = getattr(self.mic, "error", None)
            if self.error:
                return
        with self.lock:
            if self.state in ("listening", "thinking"):
                return
            S.stop()                                  # talking over Jarvis stops it
            self.buf = [self.pre.last(0.25)] if source == "hotkey" else []
            self.started = False
            self.heard_s = self.quiet_run = self.waited = 0.0
            self._set("listening")
        if self.chimes:
            S.chime("start")

    def _set(self, state: str) -> None:
        self.state = state
        try:
            self.on_state(state)
        except Exception:
            pass

    # ---------------------------------------------------------- audio
    def feed(self, chunk: np.ndarray) -> None:
        """Every ~100 ms of microphone sound arrives here."""
        self.pre.add(chunk)
        level = speech_level(chunk) if len(chunk) >= 320 else -100.0
        dt = len(chunk) / RATE
        if self.state == "waiting":
            self.floor = 0.97 * self.floor + 0.03 * min(level, -20.0)          # slowly follow the room
            if self.detector is not None and self.detector.feed(chunk):
                self.begin("wake")
            return
        if self.state != "listening":
            return
        with self.lock:
            self.buf.append(chunk)
            self.heard_s += dt
            loud = level > max(self.floor + 12, -48)
            if loud:
                self.started, self.quiet_run = True, 0.0
            elif self.started:
                self.quiet_run += dt
            else:
                self.waited += dt
            done = (self.started and self.quiet_run >= self.quiet_s) or self.heard_s >= self.max_s
            gave_up = not self.started and self.waited >= self.wait_s
            if not (done or gave_up):
                return
            audio = np.concatenate(self.buf) if (done and self.started) else None
            self.buf = []
            self._set("thinking")
        if self.chimes:
            S.chime("stop")
        threading.Thread(target=self._understand, args=(audio,), daemon=True, name="voice-command").start()

    def _understand(self, audio: np.ndarray | None) -> None:
        try:
            if audio is None:
                return
            asr = self.asr_loader()
            if asr is None:
                self.on_text("")                      # the caller explains speech recognition isn't trained yet
                return
            t0 = time.perf_counter()
            text = digits(asr.transcribe(audio))
            log.info("heard %r in %.0f ms", text, (time.perf_counter() - t0) * 1000)
            self.on_text(text)
        except Exception as e:
            log.warning("voice command failed: %s", e)
        finally:
            if self.wake_on:
                self._set("waiting")
            else:                                     # push-to-talk only: the mic closes again
                if self.mic:
                    self.mic.stop()
                    self.mic = None
                self._set("off")
