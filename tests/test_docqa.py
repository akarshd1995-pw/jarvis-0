"""Phase 36: answers from your documents. Passage finding, the reader's format and safety net, the practice data,
the rules and the action. Tests marked `torch` train a tiny reader and run wherever PyTorch is installed."""
import json

import numpy as np
import pytest

from training.tokenizer import BPETokenizer

RENT = ("[[p1]] RENTAL AGREEMENT between Ramesh Rao (Landlord) and Akash Kumar (Tenant). " + "General terms apply. " * 40 +
        "[[p2]] PAYMENT. The monthly rent of Rs. 18,000 shall be paid on or before the 5th of every month. "
        "A security deposit of Rs. 1,00,000 has been paid. Either party may end it with two months notice. " +
        "Other clauses follow. " * 40)


def _tok(extra=()):
    texts = ["D: rent.pdf", "Q: when is the rent due", "A: [none]", RENT, *extra] * 10
    return BPETokenizer.train(texts, 500, verbose=False)


def _weights(vocab, d=32, layers=2, hidden=64, seed=0):
    r = np.random.default_rng(seed)
    w = {"tok_emb": r.normal(0, 0.3, (vocab, d)), "norm": 1 + r.normal(0, 0.1, d)}
    for i in range(layers):
        w.update({f"l{i}.attn_norm": 1 + r.normal(0, 0.1, d), f"l{i}.mlp_norm": 1 + r.normal(0, 0.1, d)})
        for k, shape in (("wq", (d, d)), ("wk", (d, d)), ("wv", (d, d)), ("wo", (d, d)), ("w1", (d, hidden)),
                         ("w3", (d, hidden)), ("w2", (hidden, d))):
            w[f"l{i}.{k}"] = r.normal(0, 0.2, shape)
    return w


# ---------------------------------------------------------------- finding the passage
def test_rank_finds_the_paragraph_and_its_page():
    from jarvis.docqa import excerpt, rank
    for q in ("when is the rent due in my rent agreement", "how much is the security deposit",
              "what is the notice period in my rent agreement"):
        ps = rank(q, [("rent_agreement.pdf", "C:/rent_agreement.pdf", RENT)])
        assert ps and ps[0].page == 2 and "5th of every month" in ps[0].text, q
    ps = rank("when is the rent due", [("rent_agreement.pdf", "x", RENT)])
    assert "5th of every month" in excerpt("when is the rent due in my rent agreement", ps[0].text, title="rent_agreement.pdf")
    assert rank("what is the capital of peru", [("rent.pdf", "x", RENT)]) == []
    assert sum(len(p.text) for p in rank("rent deposit notice", [("a", "a", RENT), ("b", "b", RENT)], top=3)) <= 1400


def test_index_returns_the_body_with_pdf_pages(tmp_path):
    from jarvis.docqa import find_passages
    from jarvis.memory.index import MemoryIndex
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "rent_agreement.txt").write_text(RENT, encoding="utf-8")
    (tmp_path / "docs" / "shopping.txt").write_text("milk eggs bread " * 20, encoding="utf-8")
    idx = MemoryIndex(tmp_path / "m.db")
    idx.crawl([tmp_path / "docs"])
    assert "5th of every month" in idx.body(str(tmp_path / "docs" / "rent_agreement.txt"))
    ps = find_passages("when is the rent due in my rent agreement", idx)
    assert ps and ps[0].title == "rent_agreement.txt" and ps[0].page == 2
    idx.db.close()


# ---------------------------------------------------------------- the reader's format and safety net
def test_reading_format_masks_only_the_answer_and_answers_must_be_in_the_text():
    from jarvis.nlg.readfmt import NONE, encode_reading, f1, found_in, norm
    tok = _tok()
    ids, mask = encode_reading(tok, [("rent.pdf", "rent is due on the 5th")], "when is rent due", "the 5th")
    said = tok.decode([t for t, m in zip(ids, mask) if m]).strip()
    assert said == "the 5th" and sum(mask) == len(tok.encode("the 5th")) + 1
    ids2, mask2 = encode_reading(tok, [("rent.pdf", "x")], "q", None)
    assert NONE in tok.decode([t for t, m in zip(ids2, mask2) if m])
    assert found_in("Rs. 18,000", ["nothing", "The rent of Rs. 18,000 shall"]) == 1
    assert found_in("Rs. 19,000", ["The rent of Rs. 18,000 shall"]) is None
    assert found_in("2026-11-22", ["Delivered on 2026-11-22. Thanks"]) == 0
    assert norm("\u20b918,000/-") == "rs 18,000" and f1("the 5th of every month", "5th of every month") > 0.8
    from jarvis.nlg.readfmt import snap
    assert snap("Rs 57300", ["Total Rs 57,300 for 2 guests"]) == (0, "Rs 57,300")      # its words, not the reader's
    assert snap("Rs 99", ["Total Rs 57,300"]) is None


def test_reader_never_shows_an_answer_the_document_lacks(tmp_path):
    from jarvis.docqa import Passage, Reader, get_reader
    from jarvis.nlg.chat import Decoder
    tok = _tok()
    reader = Reader(Decoder(_weights(tok.vocab_size), 32, 2, 4), tok, {})
    ps = [Passage("rent.pdf", "x", "The monthly rent of Rs. 18,000 is due on the 5th.", 2, 1.0)]
    reader.read = lambda q, p, max_new=28: ("Rs. 18,000", -0.1)
    text, p, conf = reader.answer("how much is the rent", ps)
    assert text == "Rs. 18,000" and p.page == 2 and 0 < conf <= 1
    reader.read = lambda q, p, max_new=28: ("Rs. 25,000", -0.1)       # made up: not in the passage
    assert reader.answer("how much is the rent", ps) is None and reader.stats["unverified"] == 1
    reader.read = lambda q, p, max_new=28: ("[none]", -0.1)
    assert reader.answer("who is the plumber", ps) is None and reader.stats["none"] == 1
    del reader.read
    out, _ = reader.read("how much is the rent", [(p.title, p.text) for p in ps], max_new=5)   # random weights still decode
    assert isinstance(out, str)
    np.savez(tmp_path / "lm_reader.npz", **{k: v.astype(np.float16) for k, v in _weights(tok.vocab_size).items()})
    tok.save(tmp_path / "lm_tokenizer.json")
    (tmp_path / "reader.json").write_text(json.dumps({"d_model": 32, "n_layer": 2, "n_head": 4, "ready": False}))
    assert get_reader(tmp_path) is None                                # not ready: Jarvis shows passages instead
    assert get_reader(tmp_path, require_ready=False) is not None


# ---------------------------------------------------------------- practice data
def test_practice_documents_are_word_for_word_and_hold_things_out(tmp_path):
    from datagen import generate_docs_qa
    from jarvis.nlg.readfmt import found_in
    generate_docs_qa.main(["--n", "3000", "--out", str(tmp_path)])
    rows = {s: [json.loads(x) for x in open(tmp_path / f"{s}.jsonl", encoding="utf-8")] for s in ("train", "val", "test")}
    for s, rs in rows.items():
        assert all(found_in(r["answer"], [p[1] for p in r["passages"]]) is not None for r in rs if r["answer"]), s
        none = sum(r["answer"] is None for r in rs) / len(rs)
        assert 0.1 < none < 0.35, (s, none)
    train_kinds = {r["kind"] for r in rows["train"] if r["answer"]}
    assert not generate_docs_qa.HELD_DOCS & train_kinds                # whole document types never trained on
    assert generate_docs_qa.HELD_DOCS & {r["kind"] for r in rows["test"]}
    assert any(" kitna " in r["question"] or " kab " in r["question"] for r in rows["train"])   # Hinglish
    import random as _r
    labels = {generate_docs_qa.form_text(_r.Random(i), "invoice", {"total": "Rs 5"}, "train").split("\n")[-1].split(":")[0]
              for i in range(200)}
    test_labels = {generate_docs_qa.form_text(_r.Random(i), "invoice", {"total": "Rs 5"}, "test").split("\n")[-1]
                   for i in range(200)}
    assert not any(t.startswith(("Invoice value", "INVOICE VALUE", "Net payable")) for t in labels)   # kept for testing


def test_squad_windows_keep_the_answer_whole(tmp_path):
    import random
    from training.reader.squad import examples, window
    ctx = "word " * 500 + "The answer is Lisbon city. " + "more " * 500
    start = ctx.index("Lisbon")
    piece, s = window(ctx, start, len("Lisbon city"), random.Random(0))
    assert len(piece) <= 1400 and piece[s:s + 11] == "Lisbon city"
    data = {"data": [{"title": "Portugal", "paragraphs": [{"context": ctx, "qas": [
        {"question": "capital?", "answers": [{"text": "Lisbon city", "answer_start": start}], "is_impossible": False},
        {"question": "king?", "answers": [], "is_impossible": True}]}]}]}
    (tmp_path / "s.json").write_text(json.dumps(data))
    rows = examples(tmp_path / "s.json")
    assert rows[0]["answer"] == "Lisbon city" and "Lisbon city" in rows[0]["passages"][0][1]
    assert rows[1]["answer"] is None and len(rows[1]["passages"][0][1]) <= 1400


# ---------------------------------------------------------------- understanding and the action
@pytest.mark.parametrize("text,question", [
    ("when is the rent due in my rent agreement", "when is the rent due in my rent agreement"),
    ("how much was my electricity bill", "how much was my electricity bill"),
    ("check my insurance policy for the expiry date", "the expiry date in my insurance policy"),
    ("according to my offer letter, what's the notice period", "what's the notice period in my offer letter"),
    ("rent agreement mein notice period kitna hai", "rent agreement mein notice period kitna hai"),
    ("meri policy kab expire hogi", "meri policy kab expire hogi"),
])
def test_rules_read_document_questions(text, question):
    from jarvis.nlu.rule_parser import rule_parse
    assert str(rule_parse(text)) == f'ask_docs(question="{question}")'


@pytest.mark.parametrize("text", ["find my offer letter", "remind me to pay my electricity bill", "where is my report",
                                  "what's in my documents folder", "how much space is left", "what are my tasks",
                                  "what is the policy of rbi", "organize my documents"])
def test_rules_leave_other_commands_alone(text):
    from jarvis.nlu.rule_parser import rule_parse
    got = rule_parse(text)
    assert got is None or "ask_docs" not in str(got)


def test_intent_data_teaches_document_questions(tmp_path):
    import random
    from datagen.generate_intents import TEACHES, Ctx, gen_ask_docs
    from jarvis.dsl.grammar import parse
    assert "doc_answers" in TEACHES
    for i in range(200):
        dsl, text, _ = gen_ask_docs(Ctx(random.Random(i), "train"))
        call = parse(dsl).calls[0]
        assert call.action == "ask_docs" and call.args["question"].lower() in text.lower()


def _jarvis(tmp_path, docs):
    from jarvis.config import Config
    from jarvis.daemon import Jarvis
    home = tmp_path / "home"
    folders = {n: home / n for n in ("Downloads", "Documents", "Desktop", "Pictures", "Music", "Videos")}
    for p in folders.values():
        p.mkdir(parents=True, exist_ok=True)
    for name, text in docs.items():
        (folders["Documents"] / name).write_text(text, encoding="utf-8")
    cfg = Config(data_dir=tmp_path / "data", folders={k: str(v) for k, v in folders.items()}, allowed_roots=[str(home)],
                 memory_folders=["Documents"], memory_browser=False, memory_ocr=False, memory_meaning=False,
                 encrypt_logs=False, persona_model=False, dialog_model=False, show_details=False, model_backend="rules")
    cfg.data_dir.mkdir(parents=True, exist_ok=True)
    j = Jarvis(cfg, confirm=lambda *a: True, data_root=tmp_path / "data")
    from jarvis.memory import index as MI
    MI.get(cfg.data_dir).crawl(j.memory_roots())
    return j, cfg


def test_ask_docs_shows_the_passage_until_the_reader_is_trained(tmp_path, monkeypatch):
    from jarvis import docqa
    from jarvis.memory import index as MI
    monkeypatch.setattr(docqa, "get_reader", lambda folder, require_ready=True: None)
    j, cfg = _jarvis(tmp_path, {"rent_agreement.txt": RENT, "groceries.txt": "milk eggs bread " * 30})
    r = j.handle("when is the rent due in my rent agreement")
    rows = j.take_results()
    assert "5th of every month" in r and "rent_agreement.txt" in r and "page 2" in r
    assert rows and rows[0]["title"] == "rent_agreement.txt"           # "open it" opens the agreement
    r2 = j.handle("how much is the premium in my insurance policy")
    assert "none of your documents" in r2.lower() or "couldn't find" in r2.lower() or "says" in r2.lower()
    MI.close(cfg.data_dir)


def test_ask_docs_answers_with_the_reader_and_names_the_source(tmp_path, monkeypatch):
    from jarvis import docqa
    from jarvis.memory import index as MI

    class FakeReader:
        stats = {}

        def answer(self, q, ps):
            return "the 5th of every month", ps[0], 0.93
    monkeypatch.setattr(docqa, "get_reader", lambda folder, require_ready=True: FakeReader())
    j, cfg = _jarvis(tmp_path, {"rent_agreement.txt": RENT})
    r = j.handle("when is the rent due in my rent agreement")
    assert "the 5th of every month" in r.lower() and "rent_agreement.txt, page 2" in r
    MI.close(cfg.data_dir)


# ---------------------------------------------------------------- training (PyTorch)
def test_reader_training_smoke(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    from datagen import generate_docs_qa
    from training.lm.config import PRESETS
    from training.lm.model import JarvisLM, save_checkpoint
    from training.reader import train
    monkeypatch.setattr(train, "wait_if_paused", lambda: None)
    generate_docs_qa.main(["--n", "300", "--out", str(tmp_path / "docqa")])
    (tmp_path / "docqa" / "version.txt").write_text(generate_docs_qa.VERSION)
    texts = [p[1] for x in open(tmp_path / "docqa" / "train.jsonl", encoding="utf-8")
             for p in json.loads(x)["passages"]][:300]
    tok = BPETokenizer.train(texts + ["Q: A: D: [none]"] * 5, 800, verbose=False)
    tok.save(tmp_path / "lm_tokenizer.json")
    save_checkpoint(tmp_path / "pre.pt", JarvisLM(PRESETS["tiny"]), None, step=0, tokens=0)
    code = train.main(["--base", str(tmp_path / "pre.pt"), "--docs", str(tmp_path / "docqa"), "--no-squad",
                       "--tokenizer", str(tmp_path / "lm_tokenizer.json"), "--out", str(tmp_path / "lm_reader.pt"),
                       "--steps", "4", "--batch", "4", "--max-len", "256"])
    meta = json.loads((tmp_path / "reader.json").read_text())
    assert code == 5 and meta["ready"] is False and "abstain" in meta["eval"]   # 4 steps: rightly below the bar
    assert (tmp_path / "lm_reader.npz").exists()


def test_past_mistakes_are_trained_on_and_stale_ones_dropped(tmp_path, monkeypatch):
    from training import loop
    data = tmp_path / "ft"
    data.mkdir()
    (data / "train.jsonl").write_text(json.dumps({"text": "open nasa website", "program": 'open_url(url="nasa")'}) + "\n")
    (data / "test_iid.jsonl").write_text(json.dumps({"text": "play lofi", "program": 'play_media(query="lofi", site=youtube)'}) + "\n")
    reg = tmp_path / "regression.jsonl"
    reg.write_text("\n".join(json.dumps(r) for r in [
        {"text": "open nasa website", "program": 'directions(destination="nasa")'},     # the skill changed: stale
        {"text": "play lofi", "program": 'play_media(query="lofi", site=youtube)'},       # in a test: not trained on
        {"text": "bro catch me up", "program": "briefing()"}]) + "\n")
    monkeypatch.setattr(loop, "REGRESSION", reg)
    n, stale = loop.past_mistakes_into_training(data)
    assert (n, stale) == (1, 1)
    assert len(reg.read_text().splitlines()) == 2
    lines = (data / "train.jsonl").read_text().splitlines()
    assert sum("catch me up" in x for x in lines) == 2 and not any("play lofi" in x for x in lines)


def test_model_extras_are_caught_and_cut_questions_finished():
    """2026-12 screenshot: ask_docs(question="... how old is N") ; organize(action=sort, src=this)."""
    from jarvis.dsl.grammar import parse
    from jarvis.nlu.brain import finish_question, plausible
    t = "according to my documents, how old is N. Lakshmi Dutt"
    assert not plausible(parse('ask_docs(question="x") ; organize(action=sort, src=this)'), t)
    assert not plausible(parse('ask_docs(question="x") ; ui(action=click, target="Dutt")'), t)
    assert plausible(parse('ask_docs(question="x")'), t)
    got = finish_question(parse('ask_docs(question="according to my documents, how old is N")'), t)
    assert str(got) == 'ask_docs(question="according to my documents, how old is N. Lakshmi Dutt")'
    assert plausible(parse("organize(action=sort, src=this)"), "where does this go")
    assert plausible(parse('directions(destination="jayanagar")'), "take me to jayanagar")


def test_no_training_example_is_called_implausible():
    import random
    from datagen.generate_intents import GENERATORS, Ctx, L, R
    from jarvis.nlu.brain import plausible
    from jarvis.dsl.grammar import parse
    gens = [g for g, _ in GENERATORS] if isinstance(GENERATORS[0], tuple) else GENERATORS
    bad = []
    for g in gens:
        for i in range(300):
            c = Ctx(random.Random(i), "train")
            c.hing = i % 5 == 0
            try:
                dsl, text, _ = g(c)
                p = parse(dsl)
            except Exception:
                continue
            if not plausible(p, text.replace(L, "").replace(R, "")):
                bad.append((text, dsl))
    assert not bad, bad[:5]


def test_the_word_search_best_file_is_always_read():
    """2026-12-05: with the meaning search on, six 'LOG.old' files pushed the letter out ("how old is ...")."""
    from jarvis.docqa import find_passages
    from jarvis.memory.index import Hit

    class Index:
        def search(self, q, where=None, embedder=None, limit=8):
            letter = Hit("letter.pdf", "C:/letter.pdf", "file", "pdf", 0, "", False, 1.0)
            logs = [Hit("LOG.old", f"C:/app/{i}/LOG.old", "file", "old", 0, "", False, 1.0) for i in range(6)]
            return logs if embedder is not None else [letter] + logs

        def body(self, path):
            return "From: N. Lakshmi Dutt Age: 83 years. I have written books." if "letter" in path else "old old log"
    ps = find_passages("how old is N. Lakshmi Dutt", Index(), embedder=object())
    assert ps and ps[0].title == "letter.pdf"


def test_rare_words_outweigh_repeated_ones():
    from jarvis.docqa import rank
    notes = ("tests " * 30 + "run the tests again ") * 5
    resume = "Veritas: payment recovery agent validated with 825 tests across 8 merchant runs."
    ps = rank("how many tests does Veritas have", [("notes.txt", "a", notes), ("resume.pdf", "b", resume)])
    assert ps[0].title == "resume.pdf"


def test_unsure_answers_become_passages_and_the_cutoff_is_calibrated():
    from jarvis.docqa import Passage, Reader
    from training.reader.grade import calibrate
    r = Reader(None, None, {"show_at": 0.85})
    ps = [Passage("resume.pdf", "x", "Veritas validated with 825 tests in 13 runs", None, 1.0)]
    r.read = lambda q, p, max_new=28: ("13", -0.65)                      # exp(-0.65) = 0.52 sure
    assert r.answer("how many tests does Veritas have", ps) is None and r.stats["unsure"] == 1
    assert r.answer("how many tests does Veritas have", ps, gate=False)[0] == "13"
    r.read = lambda q, p, max_new=28: ("825", -0.02)
    assert r.answer("how many tests does Veritas have", ps)[0] == "825"
    cal = calibrate([(0.99, True), (0.97, True), (0.9, True), (0.8, False), (0.6, False), (0.95, True)])
    assert cal["show_at"] == 0.9 and cal["shown_right"] == 1.0
    assert calibrate([])["show_at"] == 0.85


def test_training_logs_survive_a_windows_console(tmp_path):
    """2026-12-07: train_reader.bat crashed printing a sample answer with ₹ to a cp1252 console."""
    import subprocess
    import sys
    code = ("import sys\nfor s in (sys.stdout, sys.stderr): s.reconfigure(errors='replace')\n"
            "print('said: \\u20b918,000')\n")
    src = open("training/reader/train.py", encoding="utf-8").read()
    assert 'stream.reconfigure(errors="replace")' in src
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, env={**__import__("os").environ,
                         "PYTHONIOENCODING": "cp1252"})
    assert out.returncode == 0


def test_a_document_saved_a_minute_ago_is_found(tmp_path, monkeypatch):
    """The indexer runs every 20 minutes; a question first reads files added since."""
    import time
    from jarvis import docqa
    from jarvis.memory import index as MI
    monkeypatch.setattr(docqa, "get_reader", lambda folder, require_ready=True: None)
    j, cfg = _jarvis(tmp_path, {"groceries.txt": "milk eggs bread " * 30})
    idx = MI.get(cfg.data_dir)
    idx.db.execute("INSERT OR REPLACE INTO meta VALUES ('last_crawl', ?)", (str(time.time() - 600),))
    (tmp_path / "home" / "Documents" / "rent_agreement.txt").write_text(RENT, encoding="utf-8")   # just saved
    r = j.handle("when is the rent due in my rent agreement")
    assert "5th of every month" in r
    MI.close(cfg.data_dir)
