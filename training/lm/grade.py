"""Grade a tuned Jarvis-LM through the runtime Jarvis actually uses (NumPy, no PyTorch needed).

    python -m training.lm.grade                    # re-grade checkpoints/lm_chat.npz against data/chat/test.jsonl

Checks, on phrasing the model never trained on:
- handoff: factual questions go to [web], missed commands to [cmd], chat gets a reply;
- reply_rate: chat prompts that produced a reply the filter accepts;
- name: "who are you" answers use the persona's name (60 different personas);
- on_topic: the reply fits what was said (not a stock line from another topic).
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import numpy as np

BAR = {"handoff": 0.85, "reply_rate": 0.85, "name": 0.8, "on_topic": 0.7}


def grade(folder: Path, test_file: Path, n: int = 300, seed: int = 7) -> dict:
    """Score the exported model through the runtime Jarvis actually uses."""
    from datagen.generate_chat import name_probes, persona_from_head, replies_for
    from jarvis.nlg.chat import ChatModel
    model = ChatModel.load(folder, require_ready=False)
    model.rng = np.random.default_rng(seed)
    rows = [json.loads(line) for line in open(test_file, encoding="utf-8")]
    random.Random(seed).shuffle(rows)
    rows = [r for r in rows if r.get("tag") != "name"][:n] + name_probes(60)
    hand_ok = hand_n = said = chat_n = name_ok = name_n = topic_ok = 0
    samples = []
    for ex in rows:
        name, address, tone, part = ex["head"].split("|")
        hour = {"morning": 9, "afternoon": 14, "evening": 19, "night": 23}[part]
        turns = [tuple(t) for t in ex["turns"]]
        hist, user = turns[:-2], turns[-2][1]                   # the last exchange is the one being graded
        out = model.reply(user, hist, name=name, address=address, tone=tone, hour=hour)
        kind = out[0] if out else "none"
        want = ex["kind"]
        hand_n += 1
        hand_ok += (kind == want) or (want == "chat" and kind in ("say", "none"))
        if want == "chat":
            chat_n += 1
            said += kind == "say"
            topic_ok += kind == "say" and out[1] in replies_for(ex.get("tag", ""), persona_from_head(ex["head"]))
            if ex.get("tag") == "name":
                name_n += 1
                name_ok += kind == "say" and name.lower() in out[1].lower()
        if len(samples) < 15:
            samples.append(f"[{name}/{tone}] U: {user}\n    J: {out[1] if out and out[0] == 'say' else kind}")
    res = {"handoff": round(hand_ok / max(1, hand_n), 3), "reply_rate": round(said / max(1, chat_n), 3),
           "name": round(name_ok / max(1, name_n), 3) if name_n else 1.0, "graded": hand_n,
           "on_topic": round(topic_ok / max(1, said), 3),
           "ms_per_reply": model.stats["ms"]}
    res["ready"] = all(res[k] >= v for k, v in BAR.items())
    return res, samples



def main(argv=None) -> int:
    folder = Path("checkpoints")
    res, samples = grade(folder, Path("data/chat/test.jsonl"))
    for s in samples:
        print(s)
    print(json.dumps(res, indent=1))
    meta = json.loads((folder / "lm_chat.json").read_text(encoding="utf-8"))
    meta.update(ready=res["ready"], eval=res)
    (folder / "lm_chat.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return 0 if res["ready"] else 5


if __name__ == "__main__":
    sys.exit(main())
