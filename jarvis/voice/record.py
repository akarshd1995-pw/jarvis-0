"""Record your voice for training (record_voice.bat). Everything stays in data\\voice\\mine on this PC.

    python -m jarvis.voice.record wake        say "Jarvis" 40 times (about 3 minutes)
    python -m jarvis.voice.record commands    read 80 short commands aloud (about 8 minutes)
    python -m jarvis.voice.record check       see how loud your microphone hears you

Talk normally, at the distance you usually sit from the mic. Each recording starts when you speak and stops when
you pause. Press Ctrl+C to stop any time; what's recorded so far is kept, and running it again adds more.
"""
from __future__ import annotations

import json
import queue
import random
import sys
import time
from pathlib import Path

import numpy as np

from .audio import RATE, Mic, write_wav
from .features import speech_level
from .numbers import spoken

ROOT = Path("data/voice/mine")
COMMANDS = [
    "open chrome", "open spotify", "close this window", "minimize everything", "take a screenshot",
    "set volume to 50", "mute", "turn the volume up", "set brightness to 70", "lock my pc",
    "play some lofi music", "pause the music", "next song", "play arijit singh songs on youtube",
    "what's the weather today", "what time is it", "remind me in 10 minutes to drink water",
    "remind me at 9:30 to call mom", "what's on my plate today", "catch me up", "how is my pc doing",
    "show pdfs in downloads", "open my downloads folder", "sort my downloads", "find duplicate photos",
    "search for python tutorials", "open youtube", "open github website", "how far is koramangala",
    "take me to indiranagar", "add buy milk to my list", "what are my tasks", "mark the first one done",
    "note that the meeting moved to friday", "show my notes", "turn on do not disturb", "turn off wifi",
    "turn on night light", "start coding mode", "how much screen time today", "clean my downloads",
    "click submit", "click the second download button", "type hello world", "press enter",
    "copy the error", "what's on my screen", "scroll down", "go back", "open the second one",
    "according to my documents how old is the sender", "when is the rent due in my rent agreement",
    "how much was my electricity bill", "what can you do", "tell me a joke", "good morning",
    "thank you", "never mind", "stop", "yes", "no", "cancel that", "undo that",
    "spotify kholo", "gaana bajao", "volume kam karo", "downloads folder kholo", "kal ka weather kya hai",
    "mujhe 5 minute baad yaad dilana", "screen ka photo lo", "chrome band karo", "agla gaana",
    "every day at 9 pm remind me to drink water", "when my battery is low turn on battery saver",
    "open everway project", "open vs code", "what did I work on yesterday", "find my resume",
    "show photos from last week", "move these to documents", "rename it to final report",
]


def _record(prompt: str, max_s: float, mic_q: "queue.Queue[np.ndarray]", floor: float,
            fresh: bool = True) -> np.ndarray | None:
    """Wait for speech (6 s), then keep it until 0.7 s of quiet."""
    print(f"   >>  {prompt}", flush=True)
    while fresh and not mic_q.empty():                # what the mic heard before the prompt doesn't count
        mic_q.get_nowait()
    pre, buf, started, quiet, waited, total = [], [], False, 0.0, 0.0, 0.0
    while True:
        try:
            x = mic_q.get(timeout=2)
        except queue.Empty:
            print("   (no sound from the microphone)")
            return None
        lvl = speech_level(x)
        dt = len(x) / RATE
        if not started:
            pre = (pre + [x])[-3:]
            if lvl > max(floor + 14, -45):
                started, buf = True, pre[:]
            else:
                waited += dt
                if waited > 6:
                    print("   (didn't hear anything - skipping)")
                    return None
            continue
        buf.append(x)
        total += dt
        quiet = quiet + dt if lvl <= max(floor + 8, -50) else 0.0
        if quiet >= 0.7 or total >= max_s:
            return np.concatenate(buf)


def _floor(mic_q) -> float:
    print("   Measuring the room's quiet for 2 seconds - please don't talk...", flush=True)
    lv = []
    t0 = time.time()
    while time.time() - t0 < 2:
        try:
            lv.append(speech_level(mic_q.get(timeout=2)))
        except queue.Empty:
            break
    f = float(np.median(lv)) if lv else -60.0
    print(f"   Room noise {f:.0f} dBFS. Ready.\n")
    return f


def session(kind: str, n: int | None = None) -> int:
    folder = ROOT / kind
    folder.mkdir(parents=True, exist_ok=True)
    lst = folder / "list.jsonl"
    have = len(lst.read_text(encoding="utf-8").splitlines()) if lst.exists() else 0
    q: "queue.Queue[np.ndarray]" = queue.Queue()
    mic = Mic(q.put)
    mic.start()
    time.sleep(0.5)
    if mic.error:
        print(mic.error)
        return 2
    floor = _floor(q)
    saved = 0
    try:
        if kind == "wake":
            n = n or 40
            print(f"Say 'Jarvis' when you see the prompt ({n} times). Vary it a little: normal, quick, quiet, "
                  "a bit louder, as if calling from across the room.\n")
            prompts = [f"Jarvis   ({i + 1}/{n})" for i in range(n)]
            max_s = 2.5
        else:
            cmds = COMMANDS[:]
            random.shuffle(cmds)
            cmds = cmds[: n or len(cmds)]
            print(f"Read each command aloud as you'd say it to Jarvis ({len(cmds)} of them). Numbers: say them as "
                  "you normally would.\n")
            prompts = cmds
            max_s = 8.0
        for i, p in enumerate(prompts):
            x = _record(p, max_s, q, floor)
            if x is None:
                continue
            name = f"{kind}_{have + saved:04d}.wav"
            write_wav(folder / name, x)
            row = {"file": name, "secs": round(len(x) / RATE, 2)}
            if kind == "commands":
                row["text"] = spoken(p)
            with open(lst, "a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
            saved += 1
            time.sleep(0.25)
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        mic.stop()
    print(f"\nSaved {saved} recordings ({have + saved} in total) in {folder}.")
    return 0


def check() -> int:
    q: "queue.Queue[np.ndarray]" = queue.Queue()
    mic = Mic(q.put)
    mic.start()
    time.sleep(0.5)
    if mic.error:
        print(mic.error)
        return 2
    print("Talk for a few seconds (Ctrl+C to stop)...")
    try:
        t0 = time.time()
        while time.time() - t0 < 12:
            lvl = speech_level(q.get(timeout=2))
            bar = "#" * max(0, int((lvl + 70) / 2))
            print(f"\r{lvl:6.1f} dBFS  {bar:<35}", end="", flush=True)
    except (KeyboardInterrupt, queue.Empty):
        pass
    finally:
        mic.stop()
    print("\nSpeech around -30 to -15 dBFS is ideal; below -40, move closer or raise the mic level in Windows.")
    return 0


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    kind = argv[0] if argv else ""
    if kind == "check":
        return check()
    if kind in ("wake", "commands"):
        return session(kind, int(argv[1]) if len(argv) > 1 else None)
    print(__doc__)
    return 1


if __name__ == "__main__":
    sys.exit(main())
