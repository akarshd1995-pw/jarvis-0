"""Phase 15 stage 1: hearing. Audio files and features, spoken numbers, letters-to-words decoding with the command
word model, the wake word's streaming rule, endpointing, the recorder, downloads, and (where PyTorch is installed)
tiny training runs of the wake word and speech recognition."""
import io
import json
import queue
import random

import numpy as np
import pytest

from jarvis.voice.asr import VOCAB


def _tone(secs=1.0, f=440, amp=0.3, rate=16000):
    t = np.arange(int(secs * rate)) / rate
    return (amp * np.sin(2 * np.pi * f * t)).astype(np.float32)


def _quiet(n=1600):
    return (np.random.default_rng(0).standard_normal(n) * 0.0005).astype(np.float32)


# ---------------------------------------------------------------- audio and features
def test_wav_roundtrip_resample_and_features():
    from jarvis.voice.audio import read_wav, resample, wav_bytes
    from jarvis.voice.features import log_mel, speech_level
    x = _tone()
    y, rate = read_wav(wav_bytes(x))
    assert rate == 16000 and np.abs(y - x).max() < 1e-3
    z = resample(x, 16000, 22050)
    assert len(z) == 22050 and abs(z.std() - x.std()) < 0.01
    m = log_mel(x, n_mels=80)
    assert m.shape == (101, 80)
    assert speech_level(x) > -15 > -50 > speech_level(_quiet(16000))


# ---------------------------------------------------------------- numbers
@pytest.mark.parametrize("said,digits", [
    ("remind me in five minutes to sleep", "remind me in 5 minutes to sleep"),
    ("set volume to fifty", "set volume to 50"),
    ("remind me at nine thirty to call mom", "remind me at 9:30 to call mom"),
    ("set a timer for twenty five minutes", "set a timer for 25 minutes"),
    ("brightness seventy percent", "brightness 70%"),
    ("open the second one", "open the second one"),
    ("one hundred and twenty files", "120 files"),
])
def test_spoken_numbers_become_digits(said, digits):
    from jarvis.voice.numbers import digits as to_digits
    assert to_digits(said) == digits


def test_digits_become_spoken_for_the_word_model():
    from jarvis.voice.numbers import spoken
    assert spoken("remind me in 5 minutes at 9:30") == "remind me in five minutes at nine thirty"
    assert spoken("brightness 70%") == "brightness seventy percent"
    assert spoken("on 5th december") == "on fifth december"


def test_spoken_commands_reach_the_same_action():
    from jarvis.nlu.rule_parser import rule_parse
    from jarvis.voice.numbers import digits
    assert str(rule_parse(digits("set volume to fifty"))) == str(rule_parse("set volume to 50"))


# ---------------------------------------------------------------- decoding
def _ctc(text, soft_space_at=()):
    rows = []
    for i, ch in enumerate(text):
        for _ in range(2):
            p = np.full(len(VOCAB), 1e-3)
            if i in soft_space_at:
                p[VOCAB.index(" ")], p[0] = 0.45, 0.55
            else:
                p[VOCAB.index(ch)] = 1.0
            rows.append(p)
        p = np.full(len(VOCAB), 1e-3)
        p[0] = 1.0
        rows.append(p)
    a = np.array(rows)
    return np.log(a / a.sum(1, keepdims=True))


def test_greedy_and_beam_read_letters():
    from jarvis.voice.decode import beam_search, greedy
    lp = _ctc("open spotify")
    assert greedy(lp, VOCAB) == "open spotify" == beam_search(lp, VOCAB)
    assert greedy(_ctc("see"), VOCAB) == "see"                  # a double letter needs the blank between


def test_the_word_model_settles_close_calls_but_allows_new_words():
    from jarvis.voice.decode import WordLM, beam_search
    lm = WordLM.build(["open spotify", "open spotify and play lofi", "play lofi", "open chrome"] * 10)
    lp = _ctc("open spot ify", soft_space_at=(9,))
    assert beam_search(lp, VOCAB, None) == "open spot ify"
    assert beam_search(lp, VOCAB, lm) == "open spotify"
    assert beam_search(_ctc("play inthandham"), VOCAB, lm) == "play inthandham"     # a song it never heard of
    lm.add_words(["Everway"])
    assert lm.uni["everway"] > lm.unk


def test_word_model_saves_and_loads(tmp_path):
    from jarvis.voice.decode import WordLM
    lm = WordLM.build(["open chrome", "open chrome now"] * 3)
    lm.save(tmp_path / "lm.json")
    back = WordLM.load(tmp_path / "lm.json")
    assert back.score("open", "chrome") == lm.score("open", "chrome")


def test_word_error_rate():
    from jarvis.voice.asr import word_error_rate
    assert word_error_rate("open spotify now", "open spotify now") == 0
    assert word_error_rate("open spotify now", "open spot if i now") == 1.0


def test_command_sentences_are_clean_spoken_words():
    from training.voice.lm import command_sentences
    s = command_sentences(800)
    assert len(s) > 700 and all(t == t.lower() and not any(c.isdigit() for c in t) for t in s)
    assert any("minutes" in t for t in s)


# ---------------------------------------------------------------- the wake word's rule
def test_detector_needs_two_looks_then_rests():
    from jarvis.voice.wake import Detector
    seq = iter([0.1, 0.95, 0.96, 0.97, 0.99, 0.99, 0.1] + [0.99] * 30)
    det = Detector(lambda f: next(seq), 0.9)
    fired = [det.feed(_tone(0.1)) for _ in range(30)]
    assert fired[2] and sum(fired[:17]) == 1                  # once, then 1.5 s of rest
    assert not Detector(lambda f: 0.99, 0.9).feed(_quiet())   # silence isn't even looked at


def test_replaying_scores_matches_the_live_rule():
    from jarvis.voice.wake import count_wakes
    s = np.array([0.1, 0.95, 0.96, 0.97, 0.99] + [0.0] * 20 + [0.95, 0.95])
    assert count_wakes(s, 0.9) == 2 and count_wakes(s, 0.98) == 0


def test_stream_scores_skip_quiet_and_batch():
    from jarvis.voice.wake import stream_scores
    x = np.concatenate([_quiet(16000), _tone(1.0)])
    calls = []

    def score(f):
        calls.append(len(f))
        return np.full(len(f), 0.5, np.float32)
    out = stream_scores(score, x)
    assert len(out) == 20 and out[:5].max() == 0 and out[-1] == 0.5 and sum(calls) < 20


# ---------------------------------------------------------------- listening
class FakeMic:
    def __init__(self, cb):
        self.cb, self.error, self.open = cb, None, False

    def start(self):
        self.open = True

    def stop(self):
        self.open = False


def _listener(heard, asr=True, wake=None):
    from jarvis.voice.listener import Listener

    class ASR:
        def transcribe(self, x):
            return "set volume to fifty"
    return Listener(heard.append, (lambda: ASR()) if asr else (lambda: None), wake, mic_factory=FakeMic, chimes=False)


def _wait(lst, n=1):
    import time
    for _ in range(100):
        if len(lst) >= n:
            return
        time.sleep(0.02)


def test_push_to_talk_hears_one_command_then_closes_the_mic():
    heard = []
    l = _listener(heard)
    assert l.start() is False and l.mic is None                # no wake word: the mic stays closed
    l.begin("hotkey")
    assert l.mic.open and l.state == "listening"
    for _ in range(3):
        l.feed(_quiet())
    for _ in range(8):
        l.feed(_tone(0.1))
    for _ in range(9):
        l.feed(_quiet())
    _wait(heard)
    assert heard == ["set volume to 50"]                         # spoken numbers become digits
    _wait([1] if l.mic is None else [])
    assert l.mic is None and l.state == "off"


def test_nothing_said_gives_up_and_untrained_asr_says_so():
    heard = []
    l = _listener(heard)
    l.begin("hotkey")
    for _ in range(60):
        l.feed(_quiet())
    assert heard == [] and l.state in ("thinking", "off")
    heard2 = []
    l2 = _listener(heard2, asr=False)
    l2.begin("hotkey")
    for chunk in [_tone(0.1)] * 5 + [_quiet()] * 9:
        l2.feed(chunk)
    _wait(heard2)
    assert heard2 == [""]                                        # the caller explains it isn't trained yet


def test_wake_word_starts_listening():
    heard = []

    class W:
        def detector(self):
            class D:
                n = 0

                def feed(self, chunk):
                    D.n += 1
                    return D.n == 3
            return D()
    l = _listener(heard, wake=lambda: W())
    assert l.start() is True and l.state == "waiting"
    for _ in range(3):
        l.feed(_quiet())
    assert l.state == "listening"


# ---------------------------------------------------------------- recording, data, speech text
def test_recorder_keeps_speech_between_pauses():
    from jarvis.voice.record import _record
    q = queue.Queue()
    for c in [_quiet()] * 4 + [_tone(0.1)] * 6 + [_quiet()] * 10:
        q.put(c)
    x = _record("Jarvis", 2.5, q, -60.0, fresh=False)
    assert x is not None and 0.6 <= len(x) / 16000 <= 2.0


def test_download_resumes_a_partial_file(tmp_path):
    from training.voice.data import download
    data = bytes(range(256)) * 100
    (tmp_path / "x.tar.gz.part").write_bytes(data[:1000])

    class Resp(io.BytesIO):
        status = 206

        def __init__(self, req):
            start = int(req.headers.get("Range", "bytes=0-")[6:-1] or 0)
            super().__init__(data[start:])
            self.headers = {"Content-Length": str(len(data) - start)}

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False
    out = download(["http://example/x.tar.gz"], tmp_path / "x.tar.gz", opener=lambda req, timeout=60: Resp(req))
    assert out.read_bytes() == data


def test_personal_recordings_and_clean_text(tmp_path):
    from jarvis.voice.audio import write_wav
    from training.voice.data import clean_text, personal
    d = tmp_path / "mine" / "commands"
    d.mkdir(parents=True)
    write_wav(d / "commands_0000.wav", _tone(0.5))
    (d / "list.jsonl").write_text(json.dumps({"file": "commands_0000.wav", "text": "set volume to fifty"}) + "\n")
    rows = personal(tmp_path, "commands")
    assert rows and rows[0]["text"] == "set volume to fifty"
    assert clean_text("Remind me in 5 minutes!") == "remind me in five minutes"


def test_replies_are_cleaned_for_speaking():
    from jarvis.voice.speak import for_speech
    t = for_speech("**Done**, sir. Saved to C:\\Users\\me\\a.pdf - see https://x.com/a ₹500")
    assert "*" not in t and "C:" not in t and "https" not in t and "rupees" in t


# ---------------------------------------------------------------- training (PyTorch)
def _fake_root(tmp, sf):
    from jarvis.voice.audio import write_wav
    rng = np.random.default_rng(0)
    w = tmp / "mine" / "wake"
    w.mkdir(parents=True)
    rows = []
    for i in range(20):
        write_wav(w / f"wake_{i:04d}.wav", _tone(0.6, 300 + 10 * i))
        rows.append({"file": f"wake_{i:04d}.wav"})
    (w / "list.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    sc = tmp / "speech_commands"
    (sc / "yes").mkdir(parents=True)
    (sc / "_background_noise_").mkdir()
    for i in range(10):
        write_wav(sc / "yes" / f"{i}.wav", _tone(1.0, 900 + 50 * i, 0.2))
    write_wav(sc / "_background_noise_" / "white.wav", (rng.standard_normal(32000) * 0.05).astype(np.float32))
    for split in ("train-clean-100", "dev-clean"):
        d = tmp / "librispeech" / "LibriSpeech" / split / "1" / "2"
        d.mkdir(parents=True)
        lines = []
        for i in range(6):
            sf.write(str(d / f"1-2-{i:04d}.flac"), _tone(1.5, 200 + 30 * i), 16000)
            lines.append(f"1-2-{i:04d} OPEN SPOTIFY NOW")
        (d / "1-2.trans.txt").write_text("\n".join(lines))


def test_wake_and_asr_training_smoke(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    sf = pytest.importorskip("soundfile")
    from training.voice import asr, wake
    _fake_root(tmp_path, sf)
    monkeypatch.setattr(wake, "wait_if_paused", lambda *a, **k: None)
    monkeypatch.setattr(asr, "wait_if_paused", lambda *a, **k: None)
    monkeypatch.setattr(asr, "build_lm", lambda out, extra: __import__("jarvis.voice.decode", fromlist=["WordLM"])
                        .WordLM.build(["open spotify now"] * 3).save(out / "asr_lm.json"))
    out = tmp_path / "ck"
    code = wake.main(["--steps", "3", "--batch", "8", "--workers", "0", "--root", str(tmp_path), "--out", str(out),
                      "--grade-hours", "0.001"])
    assert code in (0, 5) and json.loads((out / "wake.json").read_text())["eval"]["your_test_clips"] >= 2
    from jarvis.voice.wake import Wake
    assert Wake.load(out, require_ready=False).scores(np.zeros((2, 1, 101, 40), np.float32)).shape == (2,)
    code = asr.main(["--steps", "2", "--seconds", "4", "--workers", "0", "--warmup", "1", "--root", str(tmp_path),
                     "--out", str(out)])
    assert code in (0, 5) and json.loads((out / "asr.json").read_text())["eval"]["dev_wer"] >= 0
    from jarvis.voice.asr import ASR
    assert isinstance(ASR.load(out, require_ready=False).transcribe(_tone(1.0)), str)
