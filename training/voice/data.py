"""Speech data: resumable downloads, unpacking, and readers. All public and openly licensed:

    LibriSpeech train-clean-100 + dev-clean (CC BY 4.0): 100 hours of read English, for speech recognition
    Speech Commands v0.02 (CC BY 4.0): 105k one-second words + background noise, "not Jarvis" for the wake word
    data/voice/ (yours, never uploaded): your "Jarvis" recordings and the commands you read aloud (record_voice.bat)

    python -m training.voice.data            download and unpack everything (about 9 GB; resumes if stopped)
"""
from __future__ import annotations

import json
import os
import random
import re
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path("data/voice")
SOURCES = {
    "speech_commands": (["http://download.tensorflow.org/data/speech_commands_v0.02.tar.gz",
                         "https://storage.googleapis.com/download.tensorflow.org/data/speech_commands_v0.02.tar.gz"],
                        "speech_commands", 2_300_000_000),
    "dev-clean": (["http://www.openslr.org/resources/12/dev-clean.tar.gz",
                   "https://huggingface.co/datasets/k2-fsa/LibriSpeech/resolve/main/dev-clean.tar.gz"],
                  "librispeech", 337_000_000),
    "train-clean-100": (["http://www.openslr.org/resources/12/train-clean-100.tar.gz",
                         "https://huggingface.co/datasets/k2-fsa/LibriSpeech/resolve/main/train-clean-100.tar.gz"],
                        "librispeech", 6_300_000_000),
}


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S "), msg, flush=True)


def download(urls: list[str], dest: Path, expect: int = 0, opener=urllib.request.urlopen) -> Path:
    """Fetch to dest, resuming a partial .part file; tries each mirror in turn."""
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    last_err = None
    for url in urls:
        for attempt in range(4):
            have = part.stat().st_size if part.exists() else 0
            req = urllib.request.Request(url, headers={"User-Agent": "jarvis-0", **({"Range": f"bytes={have}-"} if have else {})})
            try:
                with opener(req, timeout=60) as r:
                    status = getattr(r, "status", 200)
                    if have and status == 200:               # the server ignored the range: start again
                        have = 0
                    total = int(r.headers.get("Content-Length") or 0) + have
                    with open(part, "ab" if have else "wb") as f:
                        got, t0, shown = have, time.time(), 0.0
                        while True:
                            chunk = r.read(1 << 20)
                            if not chunk:
                                break
                            f.write(chunk)
                            got += len(chunk)
                            if time.time() - shown > 30:
                                shown = time.time()
                                rate = (got - have) / max(1e-6, time.time() - t0)
                                left = (max(total, expect) - got) / max(rate, 1)
                                log(f"  {dest.name}: {got / 1e9:.2f} / {max(total, expect) / 1e9:.2f} GB, "
                                    f"~{left / 60:.0f} min left")
                if total and part.stat().st_size < total:
                    raise IOError(f"stopped at {part.stat().st_size} of {total} bytes")
                part.replace(dest)
                return dest
            except Exception as e:                           # network hiccup: resume from where it stopped
                last_err = e
                log(f"  {dest.name}: {e}; retrying" + (f" ({attempt + 1}/4)" if attempt < 3 else " from another mirror"))
                time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"couldn't download {dest.name}: {last_err}")


def unpack(archive: Path, into: Path, marker: str) -> None:
    done = into / f".{marker}.unpacked"
    if done.exists():
        return
    log(f"unpacking {archive.name} ...")
    into.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive) as t:
        for m in t:
            if m.name.startswith("/") or ".." in Path(m.name).parts or not (m.isfile() or m.isdir()):
                continue                                     # nothing that could escape the folder
            t.extract(m, into)
    done.write_text("ok")


def fetch_all(root: Path = ROOT, which=("speech_commands", "dev-clean", "train-clean-100")) -> None:
    for name in which:
        urls, folder, size = SOURCES[name]
        arch = root / "downloads" / Path(urls[0]).name
        if (root / folder / f".{name}.unpacked").exists():
            continue
        log(f"downloading {name} ({size / 1e9:.1f} GB) ...")
        download(urls, arch, size)
        unpack(arch, root / folder, name)
        if os.environ.get("JARVIS_KEEP_ARCHIVES") != "1":
            arch.unlink(missing_ok=True)                     # the unpacked files are what's used


# ------------------------------------------------------------------ readers
def load_audio(path: Path, rate: int = 16_000) -> np.ndarray:
    """Mono float32 at `rate`. WAV with the standard library; FLAC (LibriSpeech) needs `pip install soundfile`."""
    from jarvis.voice.audio import read_wav, resample
    path = Path(path)
    if path.suffix.lower() == ".flac":
        import soundfile as sf
        x, r = sf.read(str(path), dtype="float32", always_2d=False)
        if x.ndim > 1:
            x = x.mean(axis=1)
    else:
        x, r = read_wav(path)
    return resample(x, r, rate) if r != rate else x


def librispeech(root: Path, split: str) -> list[dict]:
    """[{"path", "text"}] for a LibriSpeech split (text lower-case)."""
    out = []
    base = root / "librispeech" / "LibriSpeech" / split
    for trans in sorted(base.rglob("*.trans.txt")):
        for line in trans.read_text(encoding="utf-8").splitlines():
            uid, _, text = line.partition(" ")
            out.append({"path": str(trans.parent / f"{uid}.flac"), "text": text.lower()})
    return out


def speech_commands(root: Path) -> tuple[list[str], list[str]]:
    """(one-second word clips, background noise files)."""
    base = root / "speech_commands"
    noise = sorted(str(p) for p in (base / "_background_noise_").glob("*.wav"))
    words = sorted(str(p) for p in base.glob("*/*.wav") if p.parent.name != "_background_noise_")
    return words, noise


def personal(root: Path, kind: str) -> list[dict]:
    """Your recordings: kind "wake" ([{"path"}]) or "commands" ([{"path", "text"}])."""
    f = root / "mine" / kind / "list.jsonl"
    if not f.exists():
        return []
    rows = [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines() if x.strip()]
    return [dict(r, path=str(f.parent / r["file"])) for r in rows if (f.parent / r["file"]).exists()]


def clean_text(text: str) -> str:
    """What speech recognition writes: lower-case letters, apostrophes and single spaces."""
    from jarvis.voice.asr import VOCAB
    from jarvis.voice.numbers import spoken
    t = spoken(text).lower().replace("’", "'")
    t = re.sub(r"[^a-z' ]+", " ", t)
    return " ".join(w for w in t.split() if any(c in VOCAB for c in w))


if __name__ == "__main__":
    fetch_all()
    sys.exit(0)
