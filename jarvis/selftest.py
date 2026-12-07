"""End-to-end self-test (phase 42): every action, in a throwaway folder, without touching your PC.

    python -m jarvis.selftest          (the updater runs this on a new version before switching to it)
    /selftest                          (the same, from the command bar)

Runs for real, inside a temporary home folder: listing, moving, copying, deleting (to Jarvis's trash), new
folders, undo, "move these" (context references), reminders, memory search, follow-ups, settings save/load.
Runs as a preview (dry run) only: everything that would reach outside that folder (opening apps and sites,
media keys, volume, Wi-Fi, power, windows, screenshots, directions...). It also checks that every action in
the command language has a handler and that every reply can be written.
Exit code 0 when everything passed.
"""
from __future__ import annotations

import os
import shutil
import sys
import tempfile
import time
import traceback
import webbrowser
from dataclasses import dataclass
from pathlib import Path

# A preview program for every action that must not really run here
DRY = {
    "open_app": 'open_app(name=notepad)', "open_url": 'open_url(url="example.com")',
    "open_folder": "open_folder(path=Downloads)", "search_web": 'search_web(query="jarvis", site=google)',
    "play_media": 'play_media(query="lofi beats", site=youtube)', "system": "system(action=mute)",
    "window": "window(action=minimize_all)", "desktop": "desktop(action=new)", "media": "media(action=play_pause)",
    "brightness": "brightness(level=50)", "set_volume": "set_volume(level=30)",
    "radio": "radio(kind=wifi, state=on)", "screenshot": "screenshot(mode=full)",
    "screen_record": "screen_record(action=start)", "power": "power(action=sleep)",
    "directions": 'directions(destination="airport")', "maintenance": "maintenance(action=health_check)",
    "briefing": "briefing(kind=morning)", "training": "training(action=status)",
    "unsupported": 'unsupported(request="order a pizza")', "unknown": "unknown()",
    "mood": "mood(kind=happy)", "open_result": "open_result(n=1)",
    "workspace": 'workspace(action=start, name="coding")',
    "focus": "focus(action=start, minutes=25, block=yes)", "gaming": "gaming(action=on)",
    "task": 'task(action=add, text="selftest", due="friday")',
    "vocab": "vocab(action=list)",
    "screen_time": "screen_time(action=report)", "breaks": "breaks(action=status)",
    "care": "care(action=temps)",
    "automate": 'automate(when="every friday at 6 pm", do="show my tasks")',
    "automation": "automation(action=list)",
    "organize": "organize(action=large)",
    "ask_docs": 'ask_docs(question="when is the rent due")',
    "ui": 'ui(action=click, target="Submit")',
}
LIVE_ACTIONS = {"list_files", "move_files", "copy_files", "delete_files", "remind", "search_memory", "undo",
                "open_result", "note", "find_notes", "delete_note"}


class FakeRegistry:
    """Stands in for the Windows registry so the self-test never changes your real startup apps."""

    def __init__(self, data: dict):
        self.data = {k: dict(v) for k, v in data.items()}

    def values(self, hive, key):
        return dict(self.data.get((hive, key), {}))

    def set_binary(self, hive, key, name, value):
        d = self.data.setdefault((hive, key), {})
        if value is None:
            d.pop(name, None)
        else:
            d[name] = value


@dataclass
class Check:
    name: str
    ok: bool
    detail: str = ""


class _NoOutside:
    """While the self-test runs, nothing may open on your screen."""

    def __enter__(self):
        self.opened = []
        self._sf = getattr(os, "startfile", None)
        self._wb = webbrowser.open
        os.startfile = lambda p, *a: self.opened.append(str(p))     # type: ignore[attr-defined]
        webbrowser.open = lambda u, *a, **k: self.opened.append(u) or True
        return self

    def __exit__(self, *exc):
        if self._sf is None:
            del os.startfile                                         # type: ignore[attr-defined]
        else:
            os.startfile = self._sf                                  # type: ignore[attr-defined]
        webbrowser.open = self._wb


def _sandbox(root: Path):
    from .config import Config
    home = root / "home"
    folders = {n: home / n for n in ("Downloads", "Documents", "Desktop", "Pictures", "Music", "Videos")}
    folders["Archive"] = home / "Documents" / "Archive"
    for p in folders.values():
        p.mkdir(parents=True, exist_ok=True)
    dl = folders["Downloads"]
    old = time.time() - 60 * 86400
    for name in ("invoice_march.pdf", "notes.pdf", "photo.png", "song.mp3", "setup.exe", "clip.mp4"):
        (dl / name).write_text(f"selftest {name}")
    os.utime(dl / "notes.pdf", (old, old))
    cfg = Config(data_dir=root / "data", folders={k: str(v) for k, v in folders.items()},
                 allowed_roots=[str(home)], watch_folders=["Downloads"], memory_folders=["Downloads", "Documents"],
                 memory_browser=False, memory_ocr=False, memory_meaning=False, encrypt_logs=False,
                 persona_model=False, dialog_model=False, show_details=False, learn_from_usage=True,
                 model_backend="rules")             # the rules only: the same result every time
    cfg.data_dir.mkdir(parents=True, exist_ok=True)
    cfg.trash_dir.mkdir(parents=True, exist_ok=True)
    return cfg, folders


def run(log=print) -> list[Check]:
    from .context import Explorer, ScreenContext
    from .daemon import Jarvis
    from .dsl.grammar import SCHEMA, parse
    from .executor import REGISTRY
    checks: list[Check] = []

    def check(name, fn):
        try:
            r = fn()
            ok, detail = (r if isinstance(r, tuple) else (bool(r) if r is not None else True, ""))
        except Exception as e:
            ok, detail = False, f"{type(e).__name__}: {e}"
            if os.environ.get("JARVIS_SELFTEST_TRACE"):
                detail += "\n" + traceback.format_exc()
        checks.append(Check(name, ok, detail))
        log(f"  {'ok  ' if ok else 'FAIL'} {name}" + (f"  ({detail})" if detail and not ok else ""))
        return ok

    root = Path(tempfile.mkdtemp(prefix="jarvis-selftest-"))
    saved_registry = dict(REGISTRY)            # the test Jarvis registers its own handlers: put yours back after
    try:
        with _NoOutside() as outside:
            cfg, F = _sandbox(root)
            dl, arc = F["Downloads"], F["Archive"]
            j = Jarvis(cfg, confirm=lambda *a: True, data_root=root / "project-data")
            j.screen._explorer = lambda h: None
            j.screen._clip = lambda: ([], "")
            names = lambda p: sorted(x.name for x in p.iterdir() if x.is_file())     # noqa: E731

            def reply_ok(text):
                r = j.handle(text)
                bad = ("went wrong" in r.lower()) or ("couldn't" in r.lower() and "find" not in r.lower())
                return (not bad, r[:120])

            # 1. wiring: every action has a handler
            own = {"undo", "mood"}             # undo: the executor itself; mood: handled before anything runs
            check("every action has a handler", lambda: (not (set(SCHEMA) - set(REGISTRY) - own),
                                                         ", ".join(sorted(set(SCHEMA) - set(REGISTRY) - own))))
            covered = set(DRY) | LIVE_ACTIONS
            check("the self-test covers every action", lambda: (not (set(SCHEMA) - covered),
                                                                ", ".join(sorted(set(SCHEMA) - covered))))
            # 2. files, for real, in the sandbox
            check("list files", lambda: reply_ok("list_files(src=Downloads, ext=pdf)"))
            check("move old pdfs to Archive", lambda: (reply_ok("move_files(src=Downloads, ext=pdf, older_than=30d, "
                                                                "dest=Archive)")[0] and names(arc) == ["notes.pdf"],
                                                       str(names(arc))))
            check("undo the move", lambda: (reply_ok("undo()")[0] and "notes.pdf" in names(dl) and not names(arc),
                                            str(names(dl))))
            check("copy videos into a new folder", lambda: (
                reply_ok('copy_files(src=Downloads, ext=video, new_folder="Clips")')[0]
                and names(dl / "Clips") == ["clip.mp4"] and "clip.mp4" in names(dl), ""))
            check("delete (to Jarvis's trash) and undo", lambda: (
                reply_ok("delete_files(src=Downloads, ext=exe)")[0] and "setup.exe" not in names(dl)
                and reply_ok("undo()")[0] and "setup.exe" in names(dl), str(names(dl))))
            check("a sentence understood by the rules", lambda: (
                reply_ok("move the mp3 files in downloads to music")[0] and names(F["Music"]) == ["song.mp3"],
                str(names(F["Music"]))))
            check("follow-up: 'again' repeats safely", lambda: reply_ok("again")[0])
            # 3. context: "these" = the files selected in File Explorer
            j.screen._explorer = lambda h: Explorer(str(dl), [str(dl / "photo.png")])
            check("'move these to Pictures' (Explorer selection)", lambda: (
                reply_ok("move these to pictures")[0] and names(F["Pictures"]) == ["photo.png"],
                str(names(F["Pictures"]))))
            j.screen._explorer = lambda h: None
            check("'open the second one' after a list", lambda: (
                reply_ok("list_files(src=Downloads)")[0] and reply_ok("open the second one")[0]
                and len(outside.opened) == 1, str(outside.opened)))
            # 4. reminders and memory search
            check("reminder", lambda: (reply_ok('remind(text="selftest", after=10m)')[0]
                                       and j.store.upcoming_reminders(time.time(), 10)[-1][1] == "selftest", ""))

            def memory():
                from .memory import index as MI
                idx = MI.get(cfg.data_dir)
                idx.crawl(j.memory_roots())
                r = j.handle('search_memory(query="invoice")')
                rows = j.take_results()
                MI.close(cfg.data_dir)
                return any("invoice" in x["title"] for x in rows), r[:120]
            check("memory search finds a file by name", memory)

            def doc_answer():                                # phase 36: a question answered from a document
                from .memory import index as MI
                (F["Documents"] / "rent_agreement.txt").write_text(
                    "RENTAL AGREEMENT between Ramesh Rao (Landlord) and the Tenant. General terms apply to both parties. "
                    "PAYMENT. The monthly rent of Rs. 18,000 shall be paid on or before the 5th of every month. "
                    "A security deposit of Rs. 1,00,000 has been paid. Either party may end it with two months notice.",
                    encoding="utf-8")
                idx = MI.get(cfg.data_dir)
                idx.crawl(j.memory_roots())
                r = j.handle("when is the rent due in my rent agreement")
                rows = j.take_results()
                MI.close(cfg.data_dir)
                return "5th of every month" in r and any("rent_agreement" in x["title"] for x in rows), r[:160]
            check("answers a question from your documents", doc_answer)

            def screen_steps():                              # phase 13: on a pretend window, never your real screen
                import numpy as np
                from .actions import ui as UI
                from .screen.desktop import FakeDesktop
                fd = FakeDesktop(np.full((300, 500, 3), 255, np.uint8),
                                 [((20, 10, 50, 24), "File"), ((210, 205, 255, 219), "Submit"),
                                  ((20, 100, 80, 114), "Search"), ((30, 130, 120, 144), "Type here"),
                                  ((20, 250, 240, 264), "Error: upload failed")],
                                 [("button", 0.9, (200, 198, 265, 226)), ("input", 0.9, (20, 122, 300, 152))])
                UI.DESKTOP = fd
                try:
                    ok = reply_ok("type selftest in the search box")[0] and reply_ok("click Submit")[0] and \
                        reply_ok("copy the error")[0]
                    return (ok and fd.typed == ["selftest"] and fd.clicks[-1][:2] == (332, 262)
                            and fd.clipboard == "Error: upload failed"), f"{fd.clicks} {fd.typed} {fd.clipboard!r}"
                finally:
                    UI.DESKTOP = None
            check("screen: types in a box, clicks a button, copies the error", screen_steps)

            def voice_turn():                               # phase 15: a pretend microphone and recogniser
                import time as _t
                import numpy as np
                from .voice.listener import Listener
                replies = []

                class Mic:
                    def __init__(self, cb):
                        self.error = None

                    def start(self):
                        pass

                    def stop(self):
                        pass

                class Heard:
                    def transcribe(self, x):
                        return "what time is it"
                lst = Listener(lambda text: replies.append(j.handle(text)), lambda: Heard(), mic_factory=Mic,
                               chimes=False)
                lst.begin("hotkey")
                loud = (0.3 * np.sin(np.arange(1600) / 3)).astype(np.float32)
                for chunk in [loud] * 6 + [np.zeros(1600, np.float32)] * 10:
                    lst.feed(chunk)
                for _ in range(100):
                    if replies:
                        break
                    _t.sleep(0.05)
                return bool(replies) and any(c.isdigit() for c in replies[0]), (replies or ["(nothing)"])[0][:80]
            check("voice: a spoken command is heard, understood and answered", voice_turn)

            # notes and journal (phase 30)
            def notes():
                ok1 = reply_ok('note(text="call the bank about the card")')[0]
                ok2 = reply_ok('note(text="finished the installer", kind=journal)')[0]
                r = j.handle('find_notes(query="bank")')
                found = "call the bank" in r
                gone = reply_ok('delete_note(query="bank")')[0] and \
                    "No notes" in j.handle('find_notes(query="bank")')
                back = reply_ok("undo()")[0] and "call the bank" in j.handle('find_notes(query="bank")')
                return all((ok1, ok2, found, gone, back)), r[:100]
            check("notes: save, find, delete, undo", notes)

            def focus():                                    # phase 32: a session, its status, undo ends it
                a = reply_ok("focus(action=start, minutes=30)")[0] and j.focus.session is not None
                b = "left" in j.handle("focus(action=status)")
                c = reply_ok("undo()")[0] and j.focus.session is None
                return a and b and c, ""
            check("focus: start, status, undo", focus)

            def tasks():                                    # phase 33: add with a deadline, list, tick off, undo
                a = reply_ok('task(action=add, text="send the selftest report", due="tomorrow 5 pm")')[0]
                b = "send the selftest report" in j.handle("task(action=list)")
                c = reply_ok('task(action=done, text="selftest report")')[0] and not j.store.tasks()
                d = reply_ok("undo()")[0] and len(j.store.tasks()) == 1
                return a and b and c and d, ""
            check("tasks: add, list, done, undo", tasks)

            def words():                                    # phase 43: a nickname works at once; Devanagari reads
                steps = {"teach": reply_ok('vocab(action=teach, word="dl", means="downloads")')[0],
                         "nickname used": j.read_as("dl kholo") == "downloads kholo",
                         "Devanagari": j.read_as("डाउनलोड्स खोलो") == "downloads kholo",
                         "undo": reply_ok("undo()")[0] and j.read_as("dl kholo") == "dl kholo"}
                bad = [k for k, ok in steps.items() if not ok]
                return not bad, "failed: " + ", ".join(bad) if bad else ""
            check("your words: nickname, Devanagari, undo", words)

            def wellbeing():                                # phase 34: a limit, the report, undo removes it
                steps = {"limit": reply_ok('screen_time(action=limit, app="youtube", minutes=60)')[0]
                         and cfg.screen_limits.get("youtube") == 60,
                         "report": "youtube" in j.handle("screen_time(action=report)").lower(),
                         "undo": reply_ok("undo()")[0] and "youtube" not in cfg.screen_limits}
                bad = [k for k, ok in steps.items() if not ok]
                return not bad, "failed: " + ", ".join(bad) if bad else ""
            check("wellbeing: screen-time limit, report, undo", wellbeing)

            def system_care():                              # phase 37: clear an old temp file, undo; a startup app
                from .actions import care as CA
                temp = root / "fake-temp"
                (temp / "cache").mkdir(parents=True)
                old = temp / "cache" / "old.tmp"
                old.write_bytes(b"x" * 4096)
                os.utime(old, (time.time() - 5 * 86400,) * 2)
                cfg.care_temp_dir = str(temp)
                reg, saved = FakeRegistry({("HKCU", CA.C.RUN): {"SelftestApp": r"C:\\x\\selftest.exe"}}), (CA.REG, CA.FOLDERS)
                CA.REG, CA.FOLDERS = reg, {}
                try:
                    steps = {"cleanup": reply_ok("care(action=cleanup, what=temp)")[0] and not old.exists(),
                             "undo cleanup": reply_ok("undo()")[0] and old.exists(),
                             "startup off": reply_ok('care(action=startup_off, name="selftestapp")')[0]
                             and not CA.C.startup_items(reg, {})[0].enabled,
                             "undo startup": reply_ok("undo()")[0] and CA.C.startup_items(reg, {})[0].enabled}
                finally:
                    CA.REG, CA.FOLDERS = saved
                    cfg.care_temp_dir = ""
                bad = [k for k, ok in steps.items() if not ok]
                return not bad, "failed: " + ", ".join(bad) if bad else ""
            check("system care: temp cleanup, startup app, undo", system_care)

            def chat_model():                               # phase 27: loads and answers within the rules, if trained
                if not j.chat:
                    return True, "not trained yet (fixed small-talk lines in use)"
                from .nlg.chatfmt import problems
                out = j.chat.reply("hello", [], name="Jarvis", address="sir", tone="butler", hour=10)
                ok = out is None or out[0] in ("web", "cmd") or not problems(out[1])
                return ok, f"{out} in {j.chat.stats['ms']:.0f} ms"
            check("chat model (Jarvis-LM)", chat_model)

            def automations():                               # phase 12: make, run, pause, delete, undo; a file rule
                eng = j.automations
                inbox = root / "home" / "Inbox"
                done_dir = inbox / "Done"
                done_dir.mkdir(parents=True)
                cfg.folders["Inbox"] = str(inbox)
                steps = {"make": reply_ok('automate(when="every day at 9", do="screen time today")')[0]
                         and len(eng.rules) == 1}
                steps["run now"] = reply_ok('automation(action=run, name="screen time")')[0] and eng.rules[0].runs == 1
                steps["pause"] = reply_ok('automation(action=pause, name="screen time")')[0] and not eng.rules[0].enabled
                steps["delete"] = reply_ok('automation(action=delete, name="screen time")')[0] and not eng.rules
                steps["undo delete"] = reply_ok("undo()")[0] and len(eng.rules) == 1
                ok, _ = reply_ok('automate(when="when a pdf lands in inbox", do="move it to Inbox\\\\Done")')
                eng.due(folders={"Inbox": inbox})                        # first look: existing files don't count
                pdf = inbox / "bill.pdf"
                pdf.write_bytes(b"%PDF-1.4 test")
                os.utime(pdf, (time.time() - 10,) * 2)
                for rule, files in eng.due(folders={"Inbox": inbox}):
                    j._run_rule(rule, files)
                steps["file rule"] = ok and (done_dir / "bill.pdf").exists()
                bad = [k for k, v in steps.items() if not v]
                return not bad, "failed: " + ", ".join(bad) if bad else ""
            check("automations: make, run, pause, delete, undo, file rule", automations)

            def organizer():                                  # phase 9: learn, sort (learned + by type), undo, photos
                home = root / "home"
                bills, sortme, dupes = home / "Documents" / "Bills", home / "Sortme", home / "Dupes"
                for d in (bills, sortme, dupes):
                    d.mkdir(parents=True, exist_ok=True)
                cfg.folders.update({"Sortme": str(sortme), "Dupes": str(dupes)})
                for n in ("invoice_jan.pdf", "invoice_feb.pdf", "invoice_mar.pdf", "invoice_apr.pdf"):
                    (bills / n).write_text("bill")
                old = time.time() - 86400
                for n in ("invoice_june.pdf", "chart.png", "setup.exe"):
                    (sortme / n).write_text("x")
                    os.utime(sortme / n, (old, old))
                (sortme / "fresh.pdf").write_text("just downloaded")
                steps = {"learn": reply_ok("organize(action=learn)")[0]}
                sorted_ok, said = reply_ok("organize(action=sort, src=Sortme)")
                steps["sort"] = sorted_ok and \
                    (bills / "invoice_june.pdf").exists() and (sortme / "Images" / "chart.png").exists() and \
                    (sortme / "Installers" / "setup.exe").exists() and (sortme / "fresh.pdf").exists()
                steps["undo sort"] = reply_ok("undo()")[0] and (sortme / "invoice_june.pdf").exists() and \
                    (sortme / "chart.png").exists()
                try:
                    from PIL import Image
                    big = Image.new("RGB", (64, 64))
                    big.putdata([(x * 4, y * 4, (x + y) * 2) for y in range(64) for x in range(64)])
                    big.save(dupes / "sunset.png")
                    big.resize((32, 32)).save(dupes / "sunset (1).png")
                    other = Image.new("RGB", (64, 64))
                    other.putdata([((x * 37) % 255, (y * 91) % 255, (x * y) % 255) for y in range(64) for x in range(64)])
                    other.save(dupes / "different.png")
                    steps["photos"] = reply_ok("organize(action=duplicates, src=Dupes)")[0] and \
                        (dupes / "sunset.png").exists() and not (dupes / "sunset (1).png").exists() and \
                        (dupes / "different.png").exists()
                    steps["undo photos"] = reply_ok("undo()")[0] and (dupes / "sunset (1).png").exists()
                except ImportError:
                    pass
                bad = [k for k, v in steps.items() if not v]
                return not bad, ("failed: " + ", ".join(bad) + f" (sort said: {said})") if bad else ""
            check("organizer: learn, sort, undo, duplicate photos", organizer)
            # 5. everything else as a preview
            from .actions.base import Ctx
            ctx = Ctx(cfg, j.store, "selftest")
            check("mood: a kind reply, nothing run", lambda: reply_ok("i'm in a great mood today"))
            for action, program in DRY.items():
                if action in ("open_result", "mood"):
                    continue

                def dry(program=program):
                    call = parse(program).calls[0]
                    if call.action == "maintenance":
                        return j.handle("/doctor") != "", ""            # the health check reads only
                    res = REGISTRY[call.action](dict(call.args), ctx, True)
                    j.persona.result(res)                              # the reply can be written
                    return True, res.summary[:80]
                check(f"preview: {action}", dry)
            check("nothing opened on screen during previews", lambda: (len(outside.opened) == 1, str(outside.opened)))
            # 6. settings survive a restart
            from .config import Config

            def settings():
                cfg.places = {"home": "Selftest Road", "work": ""}
                p = cfg.save()
                return Config.load(p).places.get("home") == "Selftest Road", ""
            check("settings are saved and loaded", settings)
            j.store._db.close()
    except Exception as e:
        checks.append(Check("self-test ran", False, f"{type(e).__name__}: {e}"))
        log(f"  FAIL self-test crashed: {e}")
    finally:
        REGISTRY.clear()
        REGISTRY.update(saved_registry)
        shutil.rmtree(root, ignore_errors=True)
    return checks


def summary(checks: list[Check]) -> str:
    bad = [c for c in checks if not c.ok]
    if not bad:
        return f"Self-test passed: {len(checks)} checks, every action works."
    return (f"Self-test: {len(bad)} of {len(checks)} checks failed:\n"
            + "\n".join(f"  - {c.name}: {c.detail}" for c in bad))


def main() -> int:
    print("Jarvis self-test (a throwaway folder; nothing on your PC is touched)")
    checks = run()
    print(summary(checks))
    return 0 if all(c.ok for c in checks) else 1


if __name__ == "__main__":
    sys.exit(main())
