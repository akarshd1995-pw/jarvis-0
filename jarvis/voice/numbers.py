"""Numbers between how they're written and how they're said: "in 5 minutes" <-> "in five minutes", "9:30" <->
"nine thirty". Speech recognition hears words; Jarvis's understanding reads digits."""
from __future__ import annotations

import re

ONES = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve",
        "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"]
TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]
SCALE = {"hundred": 100, "thousand": 1000, "lakh": 100_000, "million": 1_000_000}
VALUE = {w: i for i, w in enumerate(ONES)} | {w: 10 * i for i, w in enumerate(TENS) if w}
UNITS = r"(?:seconds?|minutes?|mins?|hours?|hrs?|days?|weeks?|months?|years?|percent|%|times|am|pm|o'?clock|rupees?|songs?|files?)"


def say_number(n: int) -> str:
    if n < 0:
        return "minus " + say_number(-n)
    if n < 20:
        return ONES[n]
    if n < 100:
        return TENS[n // 10] + ("" if n % 10 == 0 else " " + ONES[n % 10])
    if n < 1000:
        return ONES[n // 100] + " hundred" + ("" if n % 100 == 0 else " " + say_number(n % 100))
    if n < 1_000_000:
        return say_number(n // 1000) + " thousand" + ("" if n % 1000 == 0 else " " + say_number(n % 1000))
    return say_number(n // 1_000_000) + " million" + ("" if n % 1_000_000 == 0 else " " + say_number(n % 1_000_000))


def say_time(h: int, m: int) -> str:
    if m == 0:
        return say_number(h) + " o'clock"
    return say_number(h) + " " + ("oh " + ONES[m] if m < 10 else say_number(m))


def spoken(text: str) -> str:
    """Digits written out as words ("in 5 minutes" -> "in five minutes"; "9:30" -> "nine thirty"; "50%" -> "fifty
    percent")."""
    t = re.sub(r"\b(\d{1,2}):(\d{2})\b", lambda m: say_time(int(m.group(1)), int(m.group(2))), text)
    t = re.sub(r"(\d+)\s*%", lambda m: say_number(int(m.group(1))) + " percent", t)
    t = re.sub(r"\b(\d+)(st|nd|rd|th)\b", lambda m: _ordinal(int(m.group(1))), t)
    t = re.sub(r"\d[\d,]*", lambda m: say_number(int(m.group(0).replace(",", ""))) if m.group(0).replace(",", "").isdigit()
               and len(m.group(0).replace(",", "")) < 10 else m.group(0), t)
    return t


_ORD = {"one": "first", "two": "second", "three": "third", "five": "fifth", "eight": "eighth", "nine": "ninth",
        "twelve": "twelfth"}


def _ordinal(n: int) -> str:
    words = say_number(n).split()
    last = words[-1]
    words[-1] = _ORD.get(last, last[:-1] + "ieth" if last.endswith("y") else last + "th")
    return " ".join(words)


def _parse(words: list[str]) -> int | None:
    total, cur = 0, 0
    for w in words:
        if w in VALUE:
            cur += VALUE[w]
        elif w in SCALE:
            cur = max(cur, 1) * SCALE[w]
            if SCALE[w] >= 1000:
                total, cur = total + cur, 0
        else:
            return None
    return total + cur


def digits(text: str) -> str:
    """Spoken numbers back to digits for Jarvis's understanding: "in five minutes" -> "in 5 minutes", "at nine thirty"
    -> "at 9:30", "volume to fifty" -> "volume to 50". A lone "one" ("the second one") stays a word."""
    words = text.split()
    out, i = [], 0
    num = set(VALUE) | set(SCALE) | {"and"}
    while i < len(words):
        if words[i] in VALUE or (words[i] in SCALE and i and words[i - 1] == "a"):
            j = i
            while j < len(words) and (words[j] in VALUE or words[j] in SCALE or
                                      (words[j] == "and" and j + 1 < len(words) and words[j + 1] in VALUE and j > i)):
                j += 1
            span = [w for w in words[i:j] if w != "and"]
            nxt = words[j] if j < len(words) else ""
            prev = words[i - 1] if i else ""
            if span == ["one"] and not re.fullmatch(UNITS, nxt):
                out.append("one")
                i += 1
                continue
            # "at nine thirty" / "at seven fifteen": a clock time
            if prev in ("at", "by", "till", "until", "around") and len(span) >= 2 and span[0] in ONES[1:13]:
                minutes = _parse(span[1:])
                if minutes is not None and 0 < minutes < 60 and (span[1] in TENS or span[1] in ONES[10:]):
                    out.append(f"{VALUE[span[0]]}:{minutes:02d}")
                    i = j
                    continue
            n = _parse(span)
            if n is None:
                out.append(words[i])
                i += 1
                continue
            if nxt in ("percent",):
                out.append(f"{n}%")
                i = j + 1
                continue
            if nxt in ("o'clock", "oclock"):
                out.append(f"{n}:00")
                i = j + 1
                continue
            out.append(str(n))
            i = j
            continue
        out.append(words[i])
        i += 1
    return " ".join(out)
