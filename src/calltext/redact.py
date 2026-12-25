"""Take the personal data out of a transcript. Three layers that can be switched on one by one.

* `rules`: what a document pipeline uses. Patterns for written e-mails, phones, IBAN and DNI, with their checksums.
* `model`: OpenAI's privacy-filter, a small token classifier that runs on the CPU (Apache-2.0).
* `spoken`: this project's layer for text that came out of a recogniser. It reads spoken numbers, does not trust checksums
  (one wrong digit breaks them and the other eight are still personal), and uses what was asked to decide what was answered.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, replace

import numpy as np

from .assets import fetch
from .exposure import sound
from .numbers_es import FILLERS, WORDS, Run, Token, after_letter, fold, runs, tokens


@dataclass(frozen=True)
class Span:
    start: int
    end: int
    label: str
    source: str


# ---------------------------------------------------------------- written patterns

DNI_LETTERS = "TRWAGMYFPDXBNJZSQVHLCKE"
WRITTEN = {
    "EMAIL": re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+"),
    "IBAN": re.compile(r"\bES\d{2}(?:[ -]?\d{4}){5}\b", re.I),
    "DNI": re.compile(r"\b(?:\d{8}|\d{2}\.\d{3}\.\d{3})[ -]?[A-Z]\b", re.I),
    "PHONE": re.compile(r"(?<![\d.,])(?:\+34[ -]?)?[6789](?:[ .-]?\d){8}(?!\d)"),
}


def valid(label: str, text: str) -> bool:
    d = re.sub(r"\D", "", text)
    if label == "DNI":
        return DNI_LETTERS[int(d) % 23] == text[-1].upper()
    if label == "IBAN":
        return int(d[2:] + "1428" + d[:2]) % 97 == 1
    return True


def written_rules(text: str) -> list[Span]:
    return [Span(m.start(), m.end(), label, "rules") for label, rx in WRITTEN.items() for m in rx.finditer(text) if valid(label, m.group())]


# ---------------------------------------------------------------- model

MODEL_LABELS = {"private_person": "NAME", "private_address": "ADDRESS", "private_email": "EMAIL", "private_phone": "PHONE",
                "account_number": "NUMBER", "private_date": "DATE", "private_url": "URL", "secret": "SECRET"}


class PrivacyFilter:
    """Token classifier with BIOES labels, decoded with Viterbi so that every span opens and closes properly."""

    def __init__(self, threads: int = 2):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        d = fetch("privacy-filter")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        self.session = ort.InferenceSession(str(d / "onnx/model_q4.onnx"), opts)
        self.tokenizer = Tokenizer.from_file(str(d / "tokenizer.json"))
        names = json.loads((d / "config.json").read_text())["id2label"]
        self.labels = [names[str(i)] for i in range(len(names))]
        self.moves = np.array([[0.0 if self._follows(a, b) else -np.inf for b in self.labels] for a in self.labels])
        self.first = np.array([0.0 if x[0] in "OBS" else -np.inf for x in self.labels])
        self.last = np.array([0.0 if x[0] in "OES" else -np.inf for x in self.labels])

    @staticmethod
    def _follows(a: str, b: str) -> bool:
        return b[0] in "OBS" if a[0] in "OES" else b[0] in "IE" and a[2:] == b[2:]

    def __call__(self, text: str) -> list[Span]:
        enc = self.tokenizer.encode(text, add_special_tokens=False)
        if not enc.ids:
            return []
        ids = np.array([enc.ids], dtype=np.int64)
        logits = self.session.run(None, {"input_ids": ids, "attention_mask": np.ones_like(ids)})[0][0].astype(np.float64)
        score, back = logits[0] + self.first, []
        for row in logits[1:]:
            m = score[:, None] + self.moves
            back.append(m.argmax(0))
            score = m.max(0) + row
        path = [int((score + self.last).argmax())]
        for b in reversed(back):
            path.append(int(b[path[-1]]))
        spans, start = [], 0
        for label, (a, b) in zip((self.labels[i] for i in reversed(path)), enc.offsets):
            if label[0] in "BS":
                start = a
            if label[0] in "ES":
                raw = text[start:b]
                lead = len(raw) - len(raw.lstrip())
                spans.append(Span(start + lead, b, MODEL_LABELS[label[2:]], "model"))
        return spans


# ---------------------------------------------------------------- spoken layer

MONTHS = "enero|febrero|marzo|abril|mayo|junio|julio|agosto|septiembre|setiembre|octubre|noviembre|diciembre"
ASKS = {
    "NAME": r"me llamo|mi nombre|su nombre|nombre completo|nombre y apellidos?|a nombre de|como se llama|con quien hablo|titular|apellidos",
    "DNI": r"\bdni\b|\bde ene i\b|documento|identidad|identificacion|\bcarne\b|\bnif\b|\bnie\b|pasaporte",
    "PHONE": r"telefono|movil|numero de contacto|\bllamar(?:le|me)?\b",
    "IBAN": r"\biban\b|numero de cuenta|la cuenta\b|cuenta (?:nueva|bancaria|corriente)|otra cuenta|tarjeta",
    "ADDRESS": r"direccion|domicilio|vivienda|\bvivo en\b|codigo postal|donde vive",
    "EMAIL": r"correo|e-?mail|arroba",
    "BIRTH_DATE": r"nacimiento|\bnaci\b|\bnacio\b|cuando nacio",
}
ASKS = {k: re.compile(v) for k, v in ASKS.items()}
KEEP_BEFORE = re.compile(r"(pedido|referencia|expediente|incidencia|factura|contrato)\b[^\d.?]{0,25}$")
MONEY = re.compile(r"^(?:[.,]\d{1,2})?\s*(€|euros?\b|con\b|centimos)")
STREET = re.compile(r"\b(calle|avenida|avda|plaza|paseo|camino|ronda|carretera|travesia|urbanizacion|glorieta|pasaje)\b")
FLOOR = {"numero", "piso", "planta", "puerta", "portal", "escalera", "letra", "bajo", "atico", "primero", "segundo", "tercero", "cuarto", "quinto",
         "sexto", "primera", "segunda", "tercera", "cuarta", "quinta", "izquierda", "derecha", "codigo", "postal"}
NAME_STOP = {"y", "mi", "el", "la", "es", "si", "no", "que", "con", "su", "en", "por", "para", "gracias", "vale", "dni", "mucho", "muy", "bien",
             "perfecto", "cuando", "cual", "documento", "necesito", "tengo", "nombre", "apellidos", "completo", "llamo", "se", "un", "una", "lo", "yo",
             "señor", "señora", "nacio", "naci", "fecha", "correo", "telefono", "direccion", "a", "de", "del", "claro", "buenos", "buenas", "hola"}
PARTICLES = {"de", "del", "la", "los", "las"}
MAIL_WORDS = {"punto", "guion", "bajo", "medio", "arroba", "todo", "junto", "minuscula", "minusculas"}
TLD = re.compile(r"\b(com|es|org|net|eu|cat|gal|info)\b")


def _number_spans(text: str, f: str) -> list[Span]:
    out, rs = [], runs(text)
    joined: list[Run] = []
    for r in rs:                                    # "780 y 447, ese es, 265": one number broken by a couple of words
        if joined and MONEY.match(f[r.end:]) is None and KEEP_BEFORE.search(f[:joined[-1].start]) is None:
            gap = f[joined[-1].end:r.start]
            if len(tokens(gap)) <= 2 and not re.search(r"[?!\n]|euro|pedido|€", gap) and len(joined[-1].digits) + len(r.digits) <= 24 and (
                    len(joined[-1].digits) >= 3 and len(r.digits) >= 2):
                joined[-1] = Run(joined[-1].digits + r.digits, joined[-1].start, r.end, joined[-1].parts + r.parts)
                continue
        joined.append(r)
    for r in joined:
        n, before = len(r.digits), f[max(0, r.start - 90):r.start]
        if MONEY.match(f[r.end:]) and n < 7 or n < 7 and KEEP_BEFORE.search(before):
            continue
        asked = [k for k in ("DNI", "PHONE", "IBAN", "ADDRESS") if ASKS[k].search(before)]
        if n < 7 and not (n >= 4 and asked or n >= 2 and asked and "?" in before[-45:]):
            continue
        end, label = r.end, "NUMBER"
        letter = after_letter(text, r.end) if n >= 5 else None
        if letter:
            end = letter[1]
        if letter and 7 <= n <= 9:
            label = "DNI"
        elif n >= 14 or asked[-1:] == ["IBAN"]:
            label = "IBAN"
        elif n == 9:
            label = "PHONE"
        elif asked:
            label = asked[-1]
        out.append(Span(r.start, end, label, "spoken"))
    return out


def _email_spans(text: str, f: str) -> list[Span]:
    out, toks = [], tokens(text)
    for m in re.finditer(r"arroba|@", f):
        i = next((k for k, t in enumerate(toks) if t.start >= m.start()), len(toks))
        start, n = m.start(), 0
        for t in reversed(toks[:i]):
            gap = f[t.end:start]
            if n >= 7 or re.search(r"[?!:;\n]", gap) or t.text in {"es", "correo", "apunte", "con", "si", "el", "vale", "email", "mail", "electronico"}:
                break
            start, n = t.start, n + 1
        end = m.end()
        tail = TLD.search(f, m.end(), min(len(f), m.end() + 45))
        end = tail.end() if tail else min(len(f), m.end() + 20)
        out.append(Span(start, end, "EMAIL", "spoken"))
    return out


def _name_spans(text: str, f: str) -> list[Span]:
    out = []
    for m in re.finditer(r"me llamo|mi nombre es|a nombre de|\bsoy(?: yo)?\b|la hice yo|señora?\b", f):
        words, title = [], f[m.start():m.end()].startswith("señor")
        for t in tokens(text[m.end():m.end() + 70]):
            gap = f[m.end() + (words[-1].end if words else 0):m.end() + t.start]
            cap = text[m.end() + t.start].isupper()
            if re.search(r"[?!\n;]" if not words else r"[.?!\n;]", gap) or len(words) >= (3 if title else 5):
                break
            if t.text in PARTICLES and words:
                words.append(t)
                continue
            if t.text in NAME_STOP or t.text.isdigit() or not cap:
                break
            words.append(t)
        while words and words[-1].text in PARTICLES:
            words.pop()
        if words:
            out.append(Span(m.end() + words[0].start, m.end() + words[-1].end, "NAME", "spoken"))
    return out


def _address_spans(text: str, f: str) -> list[Span]:
    out, rs = [], runs(text)
    for m in STREET.finditer(f):
        near = [r for r in rs if m.end() <= r.start <= m.end() + 60 and not re.search(r"[?!\n]", f[m.end():r.start])]
        if not near:
            words = [t for t in tokens(text[m.end():m.end() + 40]) if not re.search(r"[.,?!\n]", text[m.end():m.end() + t.start])]
            caps = [t for t in words if text[m.end() + t.start].isupper()]
            if caps:
                out.append(Span(m.start(), m.end() + caps[-1].end, "ADDRESS", "spoken"))
            continue
        end = near[0].end
        while True:                                 # floor, door, postcode and city that follow the number
            rest = tokens(text[end:end + 60])
            more = next((r for r in rs if r.start >= end and all(t.text in FLOOR | FILLERS | {"de", "del"} or len(t.text) <= 2 or t.text in ("uve", "efe", "ele", "eme", "ene", "ese")
                                                                 for t in tokens(text[end:r.start])) and r.start - end <= 45 and not re.search(r"[?!\n]", f[end:r.start])), None)
            if more and not MONEY.match(f[more.end:]):
                end = more.end
                continue
            if rest and rest[0].text in FLOOR and not re.search(r"[?!\n]", text[end:end + rest[0].start]):
                end += rest[0].end
                door = tokens(text[end:end + 12])
                if door and (len(door[0].text) == 1 or door[0].text in ("be", "ce", "de")) and not re.search(r"[.?!\n]", text[end:end + door[0].start]):
                    end += door[0].end
                continue
            break
        out.append(Span(m.start(), end, "ADDRESS", "spoken"))
    return out


def _birth_spans(text: str, f: str) -> list[Span]:
    out, rs = [], runs(text)
    for m in re.finditer(rf"\b({MONTHS})\b", f):
        before = next((r for r in reversed(rs) if r.end <= m.start() and m.start() - r.end <= 5), None)
        after = next((r for r in rs if r.start >= m.end() and r.start - m.end() <= 6), None)
        born = ASKS["BIRTH_DATE"].search(f[max(0, m.start() - 90):m.start()])
        old = after and (len(after.digits) == 4 and 1920 <= int(after.digits) <= 2012 or len(after.digits) == 2)
        if born or (before and old):
            out.append(Span(before.start if before else m.start(), after.end if after else m.end(), "BIRTH_DATE", "spoken"))
    return out


def _repeat_spans(text: str, spans: list[Span]) -> list[Span]:
    """A name found once is masked everywhere it sounds the same ("señor Castro", said later by the agent)."""
    known = {sound(t.text) for s in spans if s.label == "NAME" for t in tokens(text[s.start:s.end]) if len(t.text) >= 4 and t.text not in NAME_STOP}
    return [Span(t.start, t.end, "NAME", "spoken") for t in tokens(text) if len(t.text) >= 4 and sound(t.text) in known]


def _drop_business_numbers(text: str, f: str, spans: list[Span]) -> list[Span]:
    """The model marks some order numbers and prices as personal. Short numbers right after "pedido" or before "euros" stay."""
    out = []
    for s in spans:
        body = text[s.start:s.end]
        only_number = s.source == "model" and not [t for t in tokens(body) if not t.text.isdigit() and t.text not in FILLERS and not runs(t.text)]
        n = sum(len(r.digits) for r in runs(body))
        if only_number and n < 7 and (KEEP_BEFORE.search(f[max(0, s.start - 60):s.start]) or MONEY.match(f[s.end:])):
            continue
        out.append(s)
    return out


def merge(spans: list[Span], text: str) -> list[Span]:
    """Join spans that overlap, or that carry the same label with only punctuation (or, in a name, one capitalised word) between them."""
    out: list[Span] = []
    for s in sorted(spans, key=lambda s: (s.start, -s.end)):
        gap = text[out[-1].end:s.start] if out else ""
        if out and (s.start < out[-1].end or s.label == out[-1].label and (
                not gap.strip(" ,.-") or s.label == "NAME" and re.fullmatch(r" ?[^\W\d_a-z][^\W\d_]*\.? ?", gap))):
            out[-1] = replace(out[-1], end=max(out[-1].end, s.end))
        else:
            out.append(s)
    return out


def written_form(text: str) -> str:
    """The text with spoken numbers and e-mails written the usual way: the simple fix, so that ordinary detectors can read them."""
    f, edits = fold(text), []
    for s in _email_spans(text, f):
        said = f[s.start:s.end]
        said = re.sub(r"\s*,?\s*(?:arroba|@)\s*,?\s*", "@", said)
        said = re.sub(r"\s*,?\s*punto\s+", ".", re.sub(r"\s*guion bajo\s+", "_", said))
        for r in reversed(runs(said)):
            said = said[:r.start] + r.digits + said[r.end:]
        edits.append((s.start, s.end, re.sub(r"\s+", "", said)))
    for r in runs(text):
        if not any(a < r.end and b > r.start for a, b, _ in edits):
            if len(r.digits) < 7:                       # prices and short references keep their shape: "386 euros con 41"
                edits += [(n.start, n.end, n.digits) for n in r.parts]
                continue
            letter = after_letter(text, r.end) if len(r.digits) <= 9 else None
            edits.append((r.start, letter[1] if letter else r.end, r.digits + (letter[0] if letter else "")))
    for a, b, new in sorted(edits, reverse=True):
        text = text[:a] + new + text[b:]
    return text


# ---------------------------------------------------------------- cautious layer (second round)

SPOKEN_TLD = re.compile(r"(?:\bpunto\s+|\.\s?)(com|es|org|net|eu|cat|gal|info)\b(?!\s+(?:que|el|la|muy|un|una)\b)")
ORDER_NEAR = re.compile(r"(pedido|referencia|expediente|incidencia|factura|contrato|localizador)\b")


def _domain_spans(text: str, f: str) -> list[Span]:
    """An e-mail whose "arroba" was lost still ends like one: "mirlo blanco 23 ejemplo punto com"."""
    out, toks = [], tokens(text)
    for m in SPOKEN_TLD.finditer(f):
        start, n = m.start(), 0
        for t in reversed([t for t in toks if t.end <= m.start()]):
            if n >= 8 or re.search(r"[?!:;\n]", f[t.end:start]) or t.text in {"es", "correo", "apunte", "con", "si", "el", "vale", "email", "mail", "electronico"}:
                break
            start, n = t.start, n + 1
        if n >= 2 or (n and re.search(r"[.@_-]", f[start:m.start()])):
            out.append(Span(start, m.end(), "EMAIL", "cautious"))
    return out


def _loose_number_spans(text: str, f: str) -> list[Span]:
    """Numbers with misspelled words, short ones that end in a control letter, and any other of five digits that is not an order or a price."""
    out = []
    for r in runs(text, loose=True):
        n = len(r.digits)
        if MONEY.match(f[r.end:]) and n < 7 or n < 7 and ORDER_NEAR.search(f[max(0, r.start - 60):r.start]):
            continue
        letter = after_letter(text, r.end) if 5 <= n <= 9 else None
        if n >= 5 or letter:
            out.append(Span(r.start, letter[1] if letter else r.end, "DNI" if letter else "PHONE" if n == 9 else "NUMBER", "cautious"))
    return out


def _whole_names(text: str, spans: list[Span]) -> list[Span]:
    """The model sometimes marks one word of a name. The capitalised words that touch it belong to the same person."""
    toks, out = tokens(text), []
    for s in (s for s in spans if s.label == "NAME"):
        a, b = s.start, s.end
        for t in reversed([t for t in toks if t.end <= a]):
            if text[t.end:a] != " " or not text[t.start].isupper() or t.text in NAME_STOP:
                break
            a = t.start
        for t in (t for t in toks if t.start >= b):
            if text[b:t.start] != " " or not text[t.start].isupper() or t.text in NAME_STOP:
                break
            b = t.end
        out.append(Span(a, b, "NAME", "cautious"))
    return out


def _capital_pairs(text: str) -> list[Span]:
    """Two or more capitalised words in a row are taken for a name, unless they are ordinary words of a call."""
    out, row = [], []
    for t in tokens(text) + [Token("", len(text) + 9, len(text) + 9)]:
        cap = t.text and not t.text.isdigit() and text[t.start].isupper() and len(t.text) > 1 and t.text not in NAME_STOP and t.text not in WORDS
        if cap and row and text[row[-1].end:t.start] == " ":
            row.append(t)
            continue
        if len(row) > 1:
            out.append(Span(row[0].start, row[-1].end, "NAME", "cautious"))
        row = [t] if cap else []
    return out


def _nameless_streets(text: str, f: str) -> list[Span]:
    """ "ahora estamos en Cayamarque, número ciento diez": the street word was lost, the number that follows was not."""
    out, rs, toks = [], runs(text, loose=True), tokens(text)
    for m in re.finditer(r"\bnumero\b", f):
        r = next((r for r in rs if 0 <= r.start - m.end() <= 3), None)
        if not r or ORDER_NEAR.search(f[max(0, m.start() - 40):m.start()]):
            continue
        start = m.start()
        for t in reversed([t for t in toks if t.end <= m.start()][-4:]):
            if re.search(r"[.?!:;\n]", f[t.end:start]) or t.text in {"en", "a", "la", "el", "es"}:
                break
            start = t.start
        out.append(Span(start, r.end, "ADDRESS", "cautious"))
    return out


def unanswered(text: str, spans: list[Span], reach: int = 90) -> list[Span]:
    """Something personal was asked for and nothing of that kind was masked in the answer: the answer itself goes, whatever it says."""
    f, out = fold(text), []
    for label, rx in ASKS.items():
        for m in rx.finditer(f):
            if any(s.start <= m.start() < s.end for s in spans):
                continue
            stop = re.search(r"[?\n]", f[m.end():m.end() + 45])
            if not stop or stop.group() != "?":           # only after a question; a mention ("le mando un correo") is left to the reviewer
                continue
            a = m.end() + stop.end()
            nxt = re.search(r"[?¿\n]", f[a + 3:a + reach])
            b = a + 3 + nxt.start() if nxt else min(len(text), a + reach)
            if any(a - 5 <= s.start <= b and s.label in ANSWERS[label] for s in spans):
                continue
            b = min([b] + [s.start for s in spans if a <= s.start < b])
            words = tokens(text[a:b])
            if words:
                out.append(Span(a + words[0].start, a + words[-1].end, "ANSWER", "cautious"))
    return out

LAYERS = {"rules": ("rules",), "model": ("model",), "rules+model": ("rules", "model"), "rules+model+spoken": ("rules", "model", "spoken")}
CAUTIOUS = ("rules", "model", "spoken", "cautious")


class Redactor:
    def __init__(self, layers: tuple[str, ...] = LAYERS["rules+model+spoken"], model: PrivacyFilter | bool | None = None):
        """`model=False` keeps the layer and expects its answers in `spans(text, model_spans)`, so stored answers can be reused."""
        self.layers = layers
        self.model = PrivacyFilter() if model is None and "model" in layers else model

    def spans(self, text: str, model_spans: list[Span] | None = None) -> list[Span]:
        f, found = fold(text), []
        if "rules" in self.layers:
            found += written_rules(text)
        if "model" in self.layers:
            found += self.model(text) if model_spans is None else model_spans
        if "spoken" in self.layers:
            found = _drop_business_numbers(text, f, found)
            found += _number_spans(text, f) + _email_spans(text, f) + _address_spans(text, f) + _birth_spans(text, f) + _name_spans(text, f)
            if "cautious" in self.layers:
                found += _domain_spans(text, f) + _loose_number_spans(text, f) + _capital_pairs(text) + _nameless_streets(text, f)
                found += _whole_names(text, found)
            found += _repeat_spans(text, found)
        found = merge(found, text)
        return merge(found + unanswered(text, found), text) if "cautious" in self.layers else found


def mask(text: str, spans: list[Span]) -> str:
    out, last = [], 0
    for s in spans:
        out += [text[last:s.start], f"[{s.label}]"]
        last = s.end
    return "".join(out + [text[last:]])


ANSWERS = {"NAME": {"NAME"}, "EMAIL": {"EMAIL", "URL"}, "ADDRESS": {"ADDRESS"}, "BIRTH_DATE": {"BIRTH_DATE", "DATE", "NUMBER"},
           "DNI": {"DNI", "NUMBER", "PHONE", "IBAN"}, "PHONE": {"DNI", "NUMBER", "PHONE", "IBAN"}, "IBAN": {"DNI", "NUMBER", "PHONE", "IBAN"}}


def doubts(text: str, spans: list[Span]) -> list[str]:
    """Reasons to send the call to a person: something personal was mentioned and nothing of that kind was masked after it."""
    f, reasons = fold(text), []
    for label, rx in ASKS.items():
        for m in rx.finditer(f):
            inside = any(s.start <= m.start() < s.end for s in spans)
            if not inside and not any(m.start() <= s.start <= m.end() + 140 and s.label in ANSWERS[label] for s in spans):
                reasons.append(f"{label} was mentioned and nothing like it was masked")
                break
    rest = mask(text, spans)
    g = fold(rest)
    for r in runs(rest):
        if len(r.digits) >= 4 and not KEEP_BEFORE.search(g[max(0, r.start - 60):r.start]) and not MONEY.match(g[r.end:]):
            reasons.append("a number of four or more digits is still there")
            break
    return reasons
