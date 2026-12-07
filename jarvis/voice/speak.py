"""Jarvis's spoken replies.

Stage 2 of phase 15 trains Jarvis's own voice (a male Scottish voice, from scratch). Until that's ready, replies are
read by Windows' built-in voice (System.Speech, choosing a male English voice if one is installed) - the same way
the rules stand in until a model is trained. Speaking happens in the background and stops when you talk again.
"""
from __future__ import annotations

import re
import subprocess
import sys
import threading

_proc: subprocess.Popen | None = None
_lock = threading.Lock()
SPEAKING = threading.Event()


def for_speech(text: str) -> str:
    """What to read out: no markdown, links, file paths or emoji; long replies cut to their first sentences."""
    t = re.sub(r"https?://\S+", "a link", text)
    t = re.sub(r"[A-Za-z]:\\[^\s,]+", "that file", t)
    t = re.sub(r"[*_`#>|]", "", t)
    t = re.sub(r"[^\w\s.,!?;:'\"()%₹&/-]", "", t)
    t = t.replace("₹", "rupees ").replace("&", " and ")
    t = " ".join(t.split())
    if len(t) > 320:
        cut = t[:320]
        t = cut[: max(cut.rfind(". "), cut.rfind("? "), 200) + 1]
    return t.strip()


def say(text: str, rate: int = 1, wait: bool = False) -> None:
    """Read text aloud (Windows). Our own voice when it's trained (stage 2), else Windows' built-in one."""
    t = for_speech(text)
    if not t:
        return
    stop()
    if sys.platform != "win32":
        return
    ps = ("Add-Type -AssemblyName System.Speech; $s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
          "$v = $s.GetInstalledVoices() | Where-Object { $_.VoiceInfo.Gender -eq 'Male' -and "
          "$_.VoiceInfo.Culture.Name -like 'en-*' } | Select-Object -First 1; "
          "if ($v) { $s.SelectVoice($v.VoiceInfo.Name) }; "
          f"$s.Rate = {int(rate)}; $s.Speak([Console]::In.ReadToEnd())")
    global _proc
    with _lock:
        _proc = subprocess.Popen(["powershell", "-NoProfile", "-NonInteractive", "-Command", ps],
                                 stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                 creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        proc = _proc
    SPEAKING.set()
    try:
        proc.stdin.write(t.encode("utf-8"))
        proc.stdin.close()
    except OSError:
        pass

    def done():
        proc.wait()
        if proc is _proc:
            SPEAKING.clear()
    if wait:
        done()
    else:
        threading.Thread(target=done, daemon=True).start()


def stop() -> None:
    global _proc
    with _lock:
        p, _proc = _proc, None
    if p and p.poll() is None:
        try:
            p.kill()
        except OSError:
            pass
    SPEAKING.clear()


def chime(kind: str = "start") -> None:
    """A short tone: rising when Jarvis starts listening, falling when it stops."""
    import numpy as np
    from .audio import play
    rate = 22050
    seq = (660, 990) if kind == "start" else (880, 587)
    parts = []
    for f in seq:
        t = np.arange(int(rate * 0.07)) / rate
        env = np.minimum(1, np.minimum(t / 0.008, (t[-1] - t) / 0.02))
        parts.append(0.18 * np.sin(2 * np.pi * f * t) * env)
    play(np.concatenate(parts).astype(np.float32), rate, wait=False)
