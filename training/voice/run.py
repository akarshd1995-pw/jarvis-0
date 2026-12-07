"""train_voice.bat: download the speech data (once), train the wake word, then speech recognition (overnight).

    python -m training.voice.run                   everything (resumes where it stopped)
    python -m training.voice.run --only wake       just the wake word (~25 min)
    python -m training.voice.run --only asr        just speech recognition (resumes)
    python -m training.voice.run --hours 8         stop speech recognition after 8 hours (run again to continue)
"""
from __future__ import annotations

import argparse
import sys

from .data import ROOT, fetch_all, log, personal


def main(argv=None) -> int:
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(errors="replace")
        except (AttributeError, ValueError):
            pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["wake", "asr", "download"])
    ap.add_argument("--hours", type=float, default=0)
    args, rest = ap.parse_known_args(argv)
    try:
        import soundfile  # noqa: F401
    except ImportError:
        log("Reading LibriSpeech needs one package: pip install soundfile (train_voice.bat installs it).")
        return 2
    fetch_all(ROOT)
    if args.only == "download":
        return 0
    codes = []
    if args.only in (None, "wake"):
        n = len(personal(ROOT, "wake"))
        if n < 15:
            log(f"Skipping the wake word: {n} recordings of 'Jarvis' (need at least 15; run record_voice.bat). "
                "Push-to-talk (Ctrl+Alt+V) works without it.")
        else:
            from . import wake
            codes.append(wake.main(rest))
    if args.only in (None, "asr"):
        if len(personal(ROOT, "commands")) < 20:
            log("Tip: record_voice.bat commands (8 minutes) makes recognition of your voice and accent much better.")
        from . import asr
        codes.append(asr.main(rest + (["--hours", str(args.hours)] if args.hours else [])))
    return max(codes) if codes else 0


if __name__ == "__main__":
    import os
    code = main()
    sys.stdout.flush()
    os._exit(code)
