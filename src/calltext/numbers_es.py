"""Read numbers in Spanish text whether they are written ("612 34") or spoken ("seis uno dos, treinta y cuatro").

A recogniser may write a phone number as "612345678", "6, 12, 34" or "seis uno dos treinta y cuatro". A rule that only knows
the first form misses the other two, so everything here works on *runs*: neighbouring numbers read as one string of digits.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

UNITS = {"cero": 0, "un": 1, "uno": 1, "una": 1, "dos": 2, "tres": 3, "cuatro": 4, "cinco": 5, "seis": 6, "siete": 7,
         "ocho": 8, "nueve": 9}
TEENS = {"diez": 10, "once": 11, "doce": 12, "trece": 13, "catorce": 14, "quince": 15, "dieciseis": 16, "diecisiete": 17,
         "dieciocho": 18, "diecinueve": 19, "veinte": 20, "veintiuno": 21, "veintiun": 21, "veintiuna": 21, "veintidos": 22,
         "veintitres": 23, "veinticuatro": 24, "veinticinco": 25, "veintiseis": 26, "veintisiete": 27, "veintiocho": 28,
         "veintinueve": 29}
TENS = {"treinta": 30, "cuarenta": 40, "cincuenta": 50, "sesenta": 60, "setenta": 70, "ochenta": 80, "noventa": 90}
HUNDREDS = {"cien": 100, "ciento": 100, "doscientos": 200, "trescientos": 300, "cuatrocientos": 400, "quinientos": 500,
            "seiscientos": 600, "setecientos": 700, "ochocientos": 800, "novecientos": 900}
HUNDREDS |= {k[:-2] + "as": v for k, v in HUNDREDS.items() if k.endswith("os")}
WORDS = UNITS | TEENS | TENS | HUNDREDS
LETTERS = {"a": "A", "be": "B", "ce": "C", "de": "D", "e": "E", "efe": "F", "ge": "G", "hache": "H", "i": "I", "jota": "J",
           "ka": "K", "ele": "L", "eme": "M", "ene": "N", "pe": "P", "cu": "Q", "erre": "R", "ese": "S", "te": "T", "u": "U",
           "uve": "V", "equis": "X", "ye": "Y", "zeta": "Z"}
# what the recognisers write for a number when they slip into another language or swallow a letter
SLIPS = {"nove": "nueve", "sete": "siete", "oito": "ocho", "otto": "ocho", "zero": "cero", "cinque": "cinco", "quatro": "cuatro", "seite": "siete",
         "sesientos": "seiscientos", "sietecientos": "setecientos", "nuevecientos": "novecientos", "novesientos": "novecientos"}
FILLERS = {"eh", "em", "ehm", "mmm", "este", "a", "ver", "y", "guion", "espacio"}
TOKEN = re.compile(r"\d+|[^\W\d_]+", re.UNICODE)


def fold(text: str) -> str:
    """Lower case without accents (ñ kept), same length as the input so that offsets still match."""
    out = []
    for c in text:
        base = c if c in "ñÑ" else unicodedata.normalize("NFD", c)[0]
        out.append(base.lower() if len(base.lower()) == 1 else base)
    return "".join(out)


@dataclass(frozen=True)
class Token:
    text: str
    start: int
    end: int


@dataclass(frozen=True)
class Number:
    digits: str
    start: int
    end: int


@dataclass(frozen=True)
class Run:
    """Neighbouring numbers with nothing between them but punctuation and hesitation words."""

    digits: str
    start: int
    end: int
    parts: tuple[Number, ...]


def tokens(text: str) -> list[Token]:
    f = fold(text)
    return [Token(f[m.start():m.end()], m.start(), m.end()) for m in TOKEN.finditer(f)]


def _close(a: str, b: str) -> bool:
    """One letter added, dropped or changed."""
    if abs(len(a) - len(b)) > 1:
        return False
    i = next((k for k, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    return a[i + 1:] == b[i + 1:] or a[i + 1:] == b[i:] or a[i:] == b[i + 1:]


def slips(toks: list[Token]) -> list[Token]:
    """Number words with a spelling slip, put right. A word that is only similar counts if there is a number on both sides."""
    out = [Token(SLIPS.get(t.text, t.text), t.start, t.end) for t in toks]
    for i in range(1, len(out) - 1):
        t = out[i]
        if len(t.text) < 4 or t.text in WORDS or t.text in FILLERS or t.text.isdigit():
            continue
        if all(n.text in WORDS or n.text.isdigit() for n in (out[i - 1], out[i + 1])):
            near = [w for w in WORDS if len(w) >= 4 and _close(t.text, w)]
            if near:
                out[i] = Token(near[0], t.start, t.end)
    return out


def _group(toks: list[Token], i: int) -> tuple[int, int] | None:
    """Value under 1000 that starts at i, and the index after it."""
    value, j, room = 0, i, 1000
    if i < len(toks) and toks[i].text.isdigit() and len(toks[i].text) <= 3:          # "94 millones 419 mil 920"
        return int(toks[i].text), i + 1
    while j < len(toks):
        w = toks[j].text
        if w in HUNDREDS and room == 1000:
            value, room = value + HUNDREDS[w], 100
        elif w in TENS and room >= 100:
            value += TENS[w]
            if j + 2 < len(toks) and toks[j + 1].text == "y" and 0 < UNITS.get(toks[j + 2].text, 0):
                return value + UNITS[toks[j + 2].text], j + 3
            return value, j + 1
        elif w in TEENS and room >= 100:
            return value + TEENS[w], j + 1
        elif w in UNITS and (room == 1000 or UNITS[w] > 0):
            return value + UNITS[w], j + 1
        else:
            break
        j += 1
    return (value, j) if j > i else None


def numbers(text: str, loose: bool = False) -> list[Number]:
    """Every number in the text, as digits. "doble cero" is 00; "tres mil doscientos" is 3200. `loose` also reads misspelled ones."""
    toks, out, i = slips(tokens(text)) if loose else tokens(text), [], 0
    while i < len(toks):
        t = toks[i]
        if t.text.isdigit() and not (len(t.text) <= 3 and i + 1 < len(toks) and toks[i + 1].text in ("mil", "millon", "millones")):
            out.append(Number(t.text, t.start, t.end))
            i += 1
            continue
        if t.text in ("doble", "triple") and i + 1 < len(toks) and toks[i + 1].text in UNITS:
            n = 2 if t.text == "doble" else 3
            out.append(Number(str(UNITS[toks[i + 1].text]) * n, t.start, toks[i + 1].end))
            i += 2
            continue
        total, j, matched = 0, i, False
        for scale_words, scale in ((("millon", "millones"), 1_000_000), (("mil",), 1000)):
            g = _group(toks, j)
            if scale == 1_000_000 and g and g[1] + 1 < len(toks) and toks[g[1]].text == "mil" and (h := _group(toks, g[1] + 1)):
                if h[1] < len(toks) and toks[h[1]].text in scale_words:
                    g = (g[0] * 1000 + h[0], h[1])
            if g and g[1] < len(toks) and toks[g[1]].text in scale_words:
                total, j, matched = total + g[0] * scale, g[1] + 1, True
            elif scale == 1000 and j < len(toks) and toks[j].text == "mil":
                total, j, matched = total + 1000, j + 1, True
        g = _group(toks, j)
        if g and (not matched or toks[j].text != "cero"):
            total, j, matched = total + g[0], g[1], True
        if matched:
            out.append(Number(str(total), t.start, toks[j - 1].end))
            i = j
        else:
            i += 1
    return out


def runs(text: str, loose: bool = False) -> list[Run]:
    found, out, cur = numbers(text, loose), [], []
    f = fold(text)
    for n in found:
        if cur:
            gap = f[cur[-1].end:n.start]
            words = [w.text for w in tokens(gap)]
            if len(words) > 2 or any(w not in FILLERS for w in words) or re.search(r"[;:?!\n\[\]]", gap) or "€" in gap:
                out.append(cur)
                cur = []
        cur.append(n)
    if cur:
        out.append(cur)
    return [Run("".join(p.digits for p in r), r[0].start, r[-1].end, tuple(r)) for r in out]


def after_letter(text: str, end: int) -> tuple[str, int] | None:
    """The control letter of a DNI said or written after its digits: "Z", "zeta", "zeta de Zaragoza"."""
    toks = [t for t in tokens(text[end:end + 40])]
    if toks and toks[0].text == "letra":
        toks = toks[1:]
    if not toks or re.search(r"[?!\n\[]", text[end:end + toks[0].start]):
        return None
    t = toks[0]
    letter = LETTERS.get(t.text) or (t.text.upper() if len(t.text) == 1 and t.text.isalpha() and t.text != "y" else None)
    if not letter or t.text in ("a", "de", "e", "u") and len(toks) > 1 and not re.match(r"\s*[.,]", text[end + t.end:end + 40]):
        return None
    stop = t.end
    if t.text == "uve" and len(toks) > 1 and toks[1].text == "doble":
        return "W", end + toks[1].end
    if len(toks) > 2 and toks[1].text == "de" and toks[2].text[0].upper() == letter:
        stop = toks[2].end
    return letter, end + stop


def digit_words(text: str) -> str:
    """The text with every number written digit by digit, used to compare transcripts that write numbers differently."""
    out, last, f = [], 0, fold(text)
    for n in numbers(text):
        out += [f[last:n.start], " ", " ".join(n.digits), " "]
        last = n.end
    return "".join(out + [f[last:]])


def scoring_words(text: str) -> list[str]:
    """Words for the word error rate: no case, accents or punctuation, and numbers as single digits."""
    f = digit_words(text.replace("€", " euros ").replace("%", " por ciento "))
    return re.findall(r"\d|[^\W\d_]+", f)
