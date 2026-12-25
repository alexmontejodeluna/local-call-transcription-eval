"""Build the data and audio of the web page in docs/ from the results of the study."""

from __future__ import annotations

import json
import subprocess

import numpy as np

from . import mute
from .assets import ROOT
from .calls import KEEP
from .channel import RATE
from .experiments import PAD, RESULTS, WORK, load_wav, read_jsonl
from .exposure import leaks, sound
from .numbers_es import fold, runs, tokens
from .recognisers import NAMES, Transcript, Word
from .redact import LAYERS, Redactor, mask
from .study import call_texts, model_spans

PICKED = ["test-01", "test-14", "test-39", "test-04", "test-05", "test-06"]      # one per situation; 14 and 39 because something gets through
MODES = {"ordinary": "rules+model", "project": "rules+model+spoken"}
DOCS = ROOT / "docs"


def places(value: dict, text: str) -> list[tuple[int, int]]:
    """Where a personal value can be read in a text, to mark it on the page."""
    key, out = value["key"], []
    if d := key.get("digits"):
        tail = d[-10:] if value["kind"] == "iban" else d
        grams = {tail[i:i + 4] for i in range(len(tail) - 3)}
        return [(r.start, r.end) for r in runs(text) if any(g in r.digits for g in grams)]
    words = {"name": key.get("words", []) + value.get("spoken", "").split() if value["kind"] == "name" else [],
             "email": key.get("words", []), "address": [w for w in fold(key.get("street", "")).split()[1:] if len(w) > 3]}.get(value["kind"], [])
    heard = {sound(w) for w in words}
    out = [(t.start, t.end) for t in tokens(text) if sound(t.text) in heard]
    if value["kind"] == "birth_date":
        out += [(r.start, r.end) for r in runs(text) if str(key["year"]) in r.digits]
    return out


def ranges(flags: np.ndarray) -> list[list[int]]:
    edge = np.flatnonzero(np.diff(np.concatenate([[0], flags.astype(int), [0]])))
    return [[int(a), int(b)] for a, b in zip(edge[::2], edge[1::2])]


def build() -> None:
    metrics = json.loads((RESULTS / "metrics.json").read_text())
    calls = {c["id"]: c for c in read_jsonl(RESULTS / "calls.jsonl")}
    heard = {(t["call"], t["recogniser"]): t for t in read_jsonl(RESULTS / "call_transcripts.jsonl") if t["call"] in PICKED}
    names = ["whisper-turbo", "parakeet-v3"]
    rows = call_texts([], [heard[(i, n)] for i in PICKED for n in names])
    spans, out = model_spans(rows), []
    (DOCS / "audio").mkdir(parents=True, exist_ok=True)
    for i in PICKED:
        call = calls[i]
        x = load_wav(WORK / "calls" / f"{i}.wav")
        entry = {"id": i, "seconds": call["recording"]["seconds"], "noise_db": call["recording"]["snr_db"], "peaks": peaks(x), "heard": {}}
        save(x, DOCS / "audio" / f"{i}.mp3")
        for n in names:
            t = heard[(i, n)]
            tr = Transcript(t["text"], [Word(*w) for w in t["words"]])
            personal = [v for v in call["values"] if v["kind"] not in KEEP]
            show = {"text": t["text"], "times": [[a, b, round(s, 2), round(e, 2)] for a, b, s, e in mute.word_offsets(tr)], "modes": {}}
            where = np.zeros(len(t["text"]) + 1, bool)
            for v in personal:
                for a, b in places(v, t["text"]):
                    where[a:b] = True
            show["personal"] = ranges(where)
            show["modes"]["none"] = {"masked": [], "left": [v["kind"] for v in personal if leaks(v, t["text"]) != "no"]}
            for m, layers in MODES.items():
                found = Redactor(LAYERS[layers], model=False).spans(t["text"], spans[(i, n)])
                hidden = mask(t["text"], found)
                show["modes"][m] = {"masked": [[s.start, s.end, s.label] for s in found], "left": [v["kind"] for v in personal if leaks(v, hidden) != "no"]}
                if m == "project":
                    w = mute.windows(tr, found, PAD)
                    show["silenced"] = [[round(a, 2), round(b, 2)] for a, b in w]
                    save(mute.silence(x, w, tone=True), DOCS / "audio" / f"{i}-{n}.mp3")
            show["values"] = [v["kind"] for v in personal]
            entry["heard"][n] = show
        out.append(entry)
    second = json.loads((RESULTS / "round2" / "metrics.json").read_text())
    data = {"calls": out, "second": second, "names": {n: NAMES[n] for n in names}, "metrics": metrics}
    (DOCS / "data.js").write_text("window.DATA = " + json.dumps(data, ensure_ascii=False, separators=(",", ":")) + ";\n")


def peaks(x: np.ndarray, n: int = 400) -> list[int]:
    m = len(x) // n
    p = np.abs(x[: m * n].reshape(n, m)).max(1)
    return [int(round(v)) for v in 100 * p / p.max()]


def save(x: np.ndarray, path) -> None:
    pcm = (np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes()
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "s16le", "-ar", str(RATE), "-ac", "1", "-i", "-", "-b:a", "32k", str(path)], input=pcm, check=True)
