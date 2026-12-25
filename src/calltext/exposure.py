"""What can still be read in a transcript: the test that decides whether a personal value got out.

It is stricter than comparing strings. Numbers count whether they are written or spoken, names count if they sound the same in
Spanish ("Echevarría" gives away "Etxeberria"), and a value counts as *partly* readable if a useful piece of it is there.
"""

from __future__ import annotations

import re

from .numbers_es import fold, numbers, runs, slips, tokens

MASK = re.compile(r"\[[A-Z_]+\]")


def sound(word: str) -> str:
    """A key that is equal for Spanish spellings that sound alike."""
    w = fold(word)
    for a, b in (("tx", "ch"), ("tz", "z"), ("x", "s"), ("qu", "k"), ("gue", "ge"), ("gui", "gi"), ("ph", "f"), ("ll", "y"), ("ch", "C")):
        w = w.replace(a, b)
    w = re.sub(r"c(?=[ei])", "z", w).replace("c", "k").replace("h", "").replace("v", "b").replace("w", "b").replace("z", "s")
    w = re.sub(r"g(?=[ei])", "j", w)
    w = re.sub(r"(?<!^)y(?![aeiou])", "i", w)
    return re.sub(r"(.)\1+", r"\1", w)


def _digit_runs(text: str) -> list[str]:
    return [r.digits for piece in MASK.split(text) for r in runs(piece)]


def _sounds(text: str) -> set[str]:
    return {sound(t.text) for piece in MASK.split(text) for t in tokens(piece)}


STREET_WORDS = {"calle", "avenida", "plaza", "paseo", "camino", "ronda", "travesia", "de", "del", "la", "las", "los", "el"}


def untangle(text: str) -> str:
    """Whisper sometimes writes "treinta y nueve" as "30 y 9". A person reads 39, so this does too."""
    return re.sub(r"(\d*[1-9])0 y ([1-9])(?!\d)", r"\1\2", text)


def leaks(value: dict, text: str, loose: bool = False) -> str:
    """Like `readable`, giving the reader the benefit of every doubt: used to decide whether a value got out.
    `loose` also understands misspelled numbers ("nove"); the second round is scored with it, the first was not."""
    texts = [text, untangle(text)] + ([spell_numbers(text)] if loose else [])
    return max((readable(value, t) for t in texts), key=("no", "part", "whole").index)


def spell_numbers(text: str) -> str:
    """The text with misspelled number words put right."""
    for t, fixed in reversed([(a, b) for a, b in zip(tokens(text), slips(tokens(text))) if a.text != b.text]):
        text = text[:t.start] + fixed.text + text[t.end:]
    return text


def readable(value: dict, text: str) -> str:
    """"whole", "part" or "no": how much of a value is in the text as it is written."""
    kind, key = value["kind"], value["key"]
    if kind in ("phone", "dni", "iban", "order"):
        d, found = key["digits"], _digit_runs(text)
        if any(d in r for r in found):
            return "whole"
        tail = d[-10:] if kind == "iban" else d          # the first digits of an IBAN are only the bank and branch
        return "part" if any(tail[i:i + 4] in r for r in found for i in range(len(tail) - 3)) else "no"
    if kind == "amount":
        nums = [n.digits for piece in MASK.split(text) for n in numbers(piece)]
        hit = any(a == str(key["euros"]) and b == str(key["cents"]) for a, b in zip(nums, nums[1:]))
        return "whole" if hit else "part" if str(key["euros"]) in nums else "no"
    heard = _sounds(text)
    if kind == "name":
        said = value.get("spoken", "").split() or key["words"]      # "Mihai" may come back as "Mijái"
        hits = [sound(w) in heard or sound(s) in heard for w, s in zip(key["words"], said)]
    elif kind == "address":
        words = [w for w in fold(key["street"]).split() if w not in STREET_WORDS]
        street = all(sound(w) in heard for w in words)
        number = any(str(key["number"]) == n.digits for piece in MASK.split(text) for n in numbers(piece))
        return "whole" if street and number else "part" if street else "no"
    elif kind == "email":
        joined = {sound(w) for piece in MASK.split(text) for w in re.findall(r"[^\W\d_]+", fold(piece))}
        a, b = (sound(w) for w in key["words"])
        glued = any(sound("".join(key["words"])) in j for j in joined)
        both = glued or (a in heard and b in heard)
        number = any(str(key["number"]) == n.digits for piece in MASK.split(text) for n in numbers(piece))
        return "whole" if both and number else "part" if both or a in heard or b in heard else "no"
    elif kind == "birth_date":
        nums = {n.digits for piece in MASK.split(text) for n in numbers(piece)}
        day, year = str(key["day"]) in nums, str(key["year"]) in nums or any(str(key["year"]) in r for r in _digit_runs(text))
        month = sound(key["month"]) in heard
        return "whole" if day and month and year else "part" if year or (day and month) else "no"
    else:
        raise ValueError(kind)
    return "whole" if all(hits) else "part" if any(hits) else "no"
