"""Score the transcripts: word errors, values written correctly, and personal values left after each redactor."""

from __future__ import annotations

import json

from .calls import KEEP
from .experiments import RESULTS, append, read_jsonl
from .exposure import leaks, readable
from .redact import LAYERS, PrivacyFilter, Redactor, Span, doubts, mask, written_form

REWRITTEN = "written form, then rules+model"
SOURCES = ["written", "spoken"]      # the two forms of the perfect transcript


def call_texts(calls: list[dict], transcripts: list[dict]) -> list[dict]:
    """One row per call and text source: the perfect transcript in both forms, and what each recogniser heard."""
    rows = [{"call": c["id"], "source": f"perfect, {s}", "text": "\n".join(t[s] for t in c["turns"])} for c in calls for s in SOURCES]
    return rows + [{"call": t["call"], "source": t["recogniser"], "text": t["text"]} for t in transcripts]


def model_spans(rows: list[dict]) -> dict[tuple[str, str], list[Span]]:
    """The model's answer for every text, kept on disk because it is the only slow layer."""
    path = RESULTS / "model_spans.jsonl"
    seen = {(r["call"], r["source"]): r for r in read_jsonl(path)}
    model = None
    for r in rows + [{"call": r["call"], "source": r["source"] + " | written form", "text": written_form(r["text"])} for r in rows]:
        k = (r["call"], r["source"])
        if k in seen:
            continue
        model = model or PrivacyFilter()
        row = {"call": r["call"], "source": r["source"], "spans": [[s.start, s.end, s.label] for s in model(r["text"])]}
        append(path, row)
        seen[k] = row
    return {k: [Span(a, b, label, "model") for a, b, label in r["spans"]] for k, r in seen.items()}


def score(calls: list[dict], rows: list[dict], spans: dict) -> tuple[list[dict], list[dict]]:
    """Per value: readable before and after each redactor. Per call: review flags."""
    by_id, values, flags = {c["id"]: c for c in calls}, [], []
    redactors = {name: Redactor(layers, model=False) for name, layers in LAYERS.items()}
    for r in rows:
        call = by_id[r["call"]]
        found = {n: red.spans(r["text"], spans[(r["call"], r["source"])]) for n, red in redactors.items()}
        hidden = {n: mask(r["text"], s) for n, s in found.items()}
        again = written_form(r["text"])
        hidden[REWRITTEN] = mask(again, redactors["rules+model"].spans(again, spans[(r["call"], r["source"] + " | written form")]))
        for v in call["values"]:
            values.append({"call": r["call"], "split": call["split"], "source": r["source"], "kind": v["kind"], "keep": v["kind"] in KEEP,
                           "frequent": v["key"].get("frequent"), "heard": readable(v, r["text"]), "before": leaks(v, r["text"]),
                           **{n: (readable if v["kind"] in KEEP else leaks)(v, t) for n, t in hidden.items()}})
        flags.append({"call": r["call"], "split": call["split"], "source": r["source"],
                      "doubts": doubts(r["text"], found["rules+model+spoken"])})
    return values, flags


def show(split: str = "dev", source: str | None = None, redactor: str = "rules+model+spoken") -> None:
    """Print what got through, to read it. Used on the development calls only."""
    calls = [c for c in read_jsonl(RESULTS / "calls.jsonl") if c["split"] == split]
    rows = call_texts(calls, [t for t in read_jsonl(RESULTS / "call_transcripts.jsonl") if t["split"] == split])
    rows = [r for r in rows if source is None or r["source"] == source]
    spans = model_spans(rows)
    red, by_id = Redactor(LAYERS[redactor], model=False), {c["id"]: c for c in calls}
    left = total = 0
    for r in rows:
        text = mask(r["text"], red.spans(r["text"], spans[(r["call"], r["source"])]))
        for v in by_id[r["call"]]["values"]:
            got = leaks(v, text)
            if v["kind"] in KEEP:
                if readable(v, text) != readable(v, r["text"]):
                    print("LOST ", r["call"], r["source"], v["kind"], v["written"])
                continue
            total += 1
            if got != "no":
                left += 1
                print("LEFT ", r["call"], r["source"], v["kind"], got, json.dumps(v["key"], ensure_ascii=False))
    print(f"{left} of {total} personal values left")
