"""Phase 13: screen understanding. The fake screens and their labels, the detector's box maths, finding what you
mean on a window, the rules and training data, and step-by-step actions on a pretend window (never the real screen).
Tests marked `torch` train a tiny detector and run wherever PyTorch is installed."""
import random

import numpy as np
import pytest

from jarvis.screen.see import Element, View, error_text, find, kind_of, similarity, understand


def _fonts():
    from training.ocr.fonts import find_fonts
    from training.ocr.render import FontBank
    return FontBank(find_fonts())


# ---------------------------------------------------------------- the fake screens
def test_rendered_screens_are_labelled_inside_the_picture():
    from jarvis.screen.boxes import CLASSES
    from training.screen.render_ui import render_ui
    bank, seen = _fonts(), set()
    for i in range(60):
        img, items = render_ui(random.Random(i), bank, 640, 384)
        assert img.shape == (384, 640, 3) and img.dtype == np.uint8
        for it in items:
            x0, y0, x1, y1 = it["box"]
            assert it["cls"] in CLASSES and 0 <= x0 < x1 <= 640 and 0 <= y0 < y1 <= 384
            seen.add(it["cls"])
    assert {"button", "input", "checkbox", "link", "tab", "alert"} <= seen


def test_test_screens_use_fonts_training_never_sees():
    from training.screen.render_ui import split_fonts
    fonts = [f"f{i}.ttf" for i in range(20)]
    assert not set(split_fonts(fonts, "train")) & set(split_fonts(fonts, "test"))


def test_targets_decode_back_to_the_same_boxes():
    from jarvis.screen.boxes import decode, match, targets
    items = [{"cls": "button", "box": (100, 40, 180, 72), "text": "Save"},
             {"cls": "icon_close", "box": (600, 4, 620, 24), "text": ""},
             {"cls": "dialog", "box": (150, 80, 500, 300), "text": "Error"},
             {"cls": "button", "box": (380, 250, 460, 280), "text": "OK"}]
    heat, wh, off, mask = targets(items, 384, 640)
    assert heat.shape == (20, 96, 160) and mask.sum() == 4
    logits = np.log(np.clip(heat, 1e-6, 1 - 1e-6) / (1 - np.clip(heat, 1e-6, 1 - 1e-6)))
    got = decode(logits, wh, off, thr=0.5)
    st = match(got, items)
    assert sum(v[0] for v in st.values()) == 4 and sum(v[1] for v in st.values()) == 4   # the button inside the dialog stays
    big = decode(logits, wh, off, thr=0.5, scale=3.0)
    assert any(abs(b[2][0] - 300) < 4 for b in big if b[0] == "button")                 # back in screenshot pixels


def test_detector_input_is_scaled_and_padded():
    from jarvis.screen.detector import prepare
    x, scale = prepare(np.zeros((1080, 1920, 3), np.uint8))
    assert x.shape[0] == 1 and x.shape[1] == 3 and x.shape[2] % 32 == 0 and x.shape[3] % 32 == 0
    assert max(x.shape[2:]) <= 1280 + 32 and abs(scale - 1.5) < 0.01


# ---------------------------------------------------------------- finding what you mean
LINES = [((10, 10, 40, 24), "File"), ((310, 205, 355, 219), "Submit"), ((410, 205, 460, 219), "Cancel"),
         ((20, 300, 220, 314), "Error: file not found"), ((20, 318, 200, 332), "Check the path and retry"),
         ((20, 100, 80, 114), "Search"), ((30, 130, 150, 144), "Type here"), ((48, 360, 140, 374), "Remember me"),
         ((310, 250, 380, 264), "Download"), ((410, 250, 480, 264), "Download"), ((20, 380, 300, 394), "Settings saved")]
DETS = [("button", 0.9, (300, 198, 365, 226)), ("button", 0.9, (400, 198, 470, 226)), ("input", 0.8, (20, 122, 300, 152)),
        ("checkbox", 0.8, (20, 358, 140, 376)), ("icon_close", 0.8, (570, 5, 590, 25)),
        ("button", 0.9, (300, 244, 390, 270)), ("button", 0.9, (400, 244, 490, 270)), ("icon_settings", 0.7, (540, 5, 560, 25))]


def _view(dets=DETS, lines=LINES):
    return understand(lines, dets, offset=(0, 0), rect=(0, 0, 600, 400))


def test_kind_words_and_icons():
    assert kind_of("the search box") == ("search", "input")
    assert kind_of("Save button") == ("save", "button")
    assert kind_of("the X") == ("", "icon_close")
    assert kind_of("three dots") == ("", "icon_more")
    assert kind_of("error") == ("", "alert")
    assert similarity("Sumbit", "Submit") > 0.72 > similarity("Banana", "Submit")
    assert similarity("download", "Download") == 1.0 and similarity("sign in", "Sign in with Google") > 0.85


def test_find_by_words_kind_order_and_slips():
    v = _view()
    assert find(v, "Submit")[0][0].kind == "button"
    assert find(v, "Sumbit")[0][0].text == "Submit"                          # an OCR or typing slip
    assert len(find(v, "Download")[0]) == 2                                  # which one?
    assert find(v, "Download", n=2)[0][0].box[0] == 400 and find(v, "Download", n=0)[0][0].box[0] == 400
    box = find(v, "the search box")[0][0]
    assert box.kind == "input" and box.label == "Search"                     # found by its caption
    assert find(v, "the X")[0][0].kind == "icon_close" and find(v, "gear icon")[0][0].kind == "icon_settings"
    tick = find(v, "Remember me", kind="checkbox")[0][0]
    assert tick.click_point()[0] < 48                                        # on the box, not the words
    hits, close = find(v, "Subnit please now")
    assert not hits or hits[0].text == "Submit"
    assert find(v, "Banana") == ([], [])


def test_a_dialog_in_front_wins():
    dets = DETS + [("dialog", 0.9, (250, 320, 560, 398)), ("button", 0.9, (460, 360, 530, 390))]
    lines = LINES + [((470, 365, 520, 379), "Cancel"), ((260, 325, 340, 339), "Delete file?")]
    v = _view(dets, lines)
    got = find(v, "Cancel")[0]
    assert len(got) == 1 and got[0].in_dialog


def test_the_error_with_and_without_the_detector():
    assert error_text(_view(dets=None)) == "Error: file not found\nCheck the path and retry"
    v = _view(DETS + [("alert", 0.8, (15, 296, 230, 336))])
    assert error_text(v).startswith("Error: file not found")
    assert error_text(_view(dets=None, lines=LINES[:3])) == ""


def test_without_the_detector_every_line_is_a_target():
    v = _view(dets=None)
    assert all(e.kind == "text" for e in v.elements)
    assert find(v, "Submit")[0][0].center == (332, 212)


# ---------------------------------------------------------------- understanding commands
@pytest.mark.parametrize("text,dsl", [
    ("click Submit", 'ui(action=click, target="Submit")'),
    ("click on the Save button", 'ui(action=click, target="Save button")'),
    ("click the second Download button", 'ui(action=click, n=2, target="Download button")'),
    ("double click report.pdf", 'ui(action=double_click, target="report.pdf")'),
    ("click File then Save As", 'ui(action=click, target="File") ; ui(action=click, target="Save As")'),
    ("press enter", "ui(action=press, key=enter)"),
    ("Submit pe click karo", 'ui(action=click, target="Submit")'),
    ("tick Remember me", 'ui(action=click, kind=checkbox, target="Remember me")'),
    ("type lofi beats in the search box", 'ui(action=type, target="search box", text="lofi beats")'),
    ("type hi and press enter", 'ui(action=type, text="hi") ; ui(action=press, key=enter)'),
    ("copy the error on screen", 'ui(action=copy, target="error")'),
    ("copy all the text on screen", "ui(action=copy)"),
    ("what's on my screen", "ui(action=read)"),
    ("what does the error say", 'ui(action=read, target="error")'),
    ("where is the settings button", 'ui(action=find, target="settings button")'),
    ("open chrome and click Sign in", 'open_app(name=chrome) ; ui(action=click, target="Sign in")'),
])
def test_rules_read_screen_commands(text, dsl):
    from jarvis.nlu.rule_parser import rule_parse
    assert str(rule_parse(text)) == dsl


@pytest.mark.parametrize("text", ["check the weather", "check for updates", "copy photo.png to documents",
                                  "where is koramangala", "click it", "press delete", "play lofi", "check disk space"])
def test_rules_leave_other_commands_alone(text):
    from jarvis.nlu.rule_parser import rule_parse
    got = rule_parse(text)
    assert got is None or not str(got).startswith("ui(")


def test_intent_data_teaches_screen_actions_word_for_word():
    from datagen.generate_intents import TEACHES, Ctx, gen_ui
    from jarvis.dsl.grammar import parse
    assert "screen_actions" in TEACHES
    for split in ("train", "test_ood"):
        for i in range(300):
            dsl, text, _ = gen_ui(Ctx(random.Random(i), split))
            args = parse(dsl).calls[0].args
            for k in ("target", "text"):
                if k in args:
                    assert str(args[k]).lower() in text.lower(), (dsl, text)


# ---------------------------------------------------------------- acting, on a pretend window
@pytest.fixture
def screen(tmp_path):
    from jarvis.actions import ui as UI
    from jarvis.config import Config
    from jarvis.daemon import Jarvis
    from jarvis.screen.desktop import FakeDesktop
    lines = LINES + [((290, 50, 390, 64), "Delete account")]
    dets = DETS + [("button", 0.9, (285, 44, 395, 70))]
    fd = FakeDesktop(np.full((400, 600, 3), 255, np.uint8), lines, dets, app="chrome.exe")
    UI.DESKTOP = fd
    answers = []
    cfg = Config(data_dir=tmp_path, encrypt_logs=False, persona_model=False, dialog_model=False, show_details=False,
                 model_backend="rules")
    j = Jarvis(cfg, confirm=lambda tier, q, items: answers.pop(0) if answers else False, data_root=tmp_path / "data")
    yield j, fd, answers
    UI.DESKTOP = None


def test_click_type_copy_and_read(screen):
    j, fd, _ = screen
    assert "Submit" in j.handle("click Submit") and fd.clicks[-1] == (432, 262, "left", False)   # window at (100, 50)
    assert "Search" in j.handle("type lofi beats in the search box") and fd.typed[-1] == "lofi beats"
    j.handle("type hi and press enter")
    assert fd.typed[-1] == "hi" and fd.pressed[-1] == "enter"
    r = j.handle("copy the error")
    assert fd.clipboard == "Error: file not found\nCheck the path and retry" and "file not found" in r
    assert "Submit" in j.handle("what's on my screen")
    assert "right" in j.handle("where is the cancel button")
    n = len(fd.clicks)
    j.handle("click File then Download")                                          # two steps, looking again before each
    assert "2" in j.handle("click Download") or "two" in j.handle("click Download").lower()


def test_risky_clicks_ask_first(screen):
    j, fd, answers = screen
    n = len(fd.clicks)
    r = j.handle("click Delete account")
    assert len(fd.clicks) == n and "left" in r.lower() and "alone" in r.lower()     # you said no
    answers.append(True)
    j.handle("click Delete account")
    assert len(fd.clicks) == n + 1


def test_not_found_suggests_what_is_there(screen):
    j, fd, _ = screen
    r = j.handle("click Subnit buton now")
    assert "Submit" in r or "can't see" in r.lower()
    assert "can't see banana" in j.handle("click Banana").lower()


def test_ocr_lines_keep_their_boxes():
    from jarvis.memory.ocr import OCR

    class FakeSess:
        def __init__(self, out):
            self.out = out

        def run(self, names, feeds):
            return [self.out(feeds)]
    ocr = OCR(None, None)
    ocr.find = lambda gray: [(0, 0, 40, 12), (0, 20, 40, 32)]
    ocr.read_boxes = lambda gray, boxes: ["Submit", ""]
    assert ocr.lines(np.zeros((40, 60), np.float32)) == [((0, 0, 40, 12), "Submit")]
    assert ocr.read_lines(np.zeros((40, 60), np.float32), [(0, 0, 40, 12), (0, 20, 40, 32)]) == ["Submit"]


# ---------------------------------------------------------------- training (PyTorch)
def test_detector_training_smoke(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    from training.screen import train
    monkeypatch.setattr(train, "wait_if_paused", lambda *a, **k: None)
    code = train.main(["--steps", "3", "--batch", "2", "--workers", "0", "--eval-every", "3", "--grade", "3",
                       "--out", str(tmp_path / "screen_detector.pt")])
    import json
    meta = json.loads((tmp_path / "screen.json").read_text())
    assert code == 5 and meta["ready"] is False and "recall" in meta["eval"]      # 3 steps: rightly below the bar
    from jarvis.screen.detector import Detector
    det = Detector.load(tmp_path, require_ready=False)
    assert isinstance(det.detect(np.zeros((300, 500, 3), np.uint8)), list)


def test_listing_sees_folders_and_files_sorted_into_them(tmp_path):
    """2026-12-07: after the organizer filed Downloads into folders, "show pdfs in downloads" said there were none
    and "what folders are there in downloads" listed only desktop.ini."""
    from jarvis.config import Config
    from jarvis.daemon import Jarvis
    dl = tmp_path / "home" / "Downloads"
    for sub in ("Archives", "Documents", "Images", "installers"):
        (dl / sub).mkdir(parents=True)
    (dl / "desktop.ini").write_text("x")
    (dl / "Documents" / "resume.pdf").write_text("x")
    (dl / "Documents" / "letter.pdf").write_text("x")
    cfg = Config(data_dir=tmp_path / "data", folders={"Downloads": str(dl)}, allowed_roots=[str(tmp_path / "home")],
                 encrypt_logs=False, persona_model=False, dialog_model=False, show_details=False, model_backend="rules")
    cfg.data_dir.mkdir()
    j = Jarvis(cfg, confirm=lambda *a: True, data_root=tmp_path / "data")
    r = j.handle("show pdfs in downloads")
    assert "two" in r.lower() and "letter.pdf" in r and "Documents" in r
    r = j.handle("list files in downloads")
    assert "Archives" in r and "installers" in r and "desktop.ini" not in r
    assert j.last_results[0]["title"] == "Archives"                            # click to open the folder
