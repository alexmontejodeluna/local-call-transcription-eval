"""Second round: fix what the first one found and score it on 60 calls that no rule has seen.

The first round's test calls became development data here. The first system (rules + model + spoken, one pass, only the masked
words silenced) and the second (a second pass over skipped speech, the cautious layer, unwritten speech silenced) get the same
new calls, so the difference is measured call by call. Results are in results/round2/ and leave the first round as it was.
"""

from __future__ import annotations

import json

from . import calls, experiments, mute, recognisers
from .calls import KEEP, KINDS
from .experiments import PAD, RESULTS, SEED, WORK, append, load_wav, read_jsonl
from .exposure import leaks, readable
from .recognisers import Transcript, Word
from .redact import CAUTIOUS, LAYERS, PrivacyFilter, Redactor, Span, doubts, mask

OUT = RESULTS / "round2"
PER_SCENARIO = 10
RECOGNISERS = ["parakeet-v3", "whisper-turbo"]
SYSTEMS = {"first": LAYERS["rules+model+spoken"], "second": CAUTIOUS}


def fresh_calls() -> list[dict]:
    return calls.build("fresh", PER_SCENARIO, SEED)


def record() -> None:
    import soundfile as sf

    from .voices import Speaker, record as make

    done = {c["id"] for c in read_jsonl(OUT / "calls.jsonl")}
    speaker, people = Speaker(), experiments.crowd()
    for call in fresh_calls():
        wav = WORK / "calls" / f"{call['id']}.wav"
        if call["id"] in done and wav.exists():
            continue
        x, info = make(call, speaker, people, SEED)
        sf.write(wav, x, 16000, subtype="PCM_16")
        if call["id"] not in done:
            append(OUT / "calls.jsonl", call | {"recording": info})


def listen() -> None:
    """First pass and second pass of each recogniser, with the model's answer for both texts."""
    path = OUT / "transcripts.jsonl"
    done = {(r["call"], r["recogniser"]) for r in read_jsonl(path)}
    model = None
    for name in RECOGNISERS:
        rec = None
        for call in read_jsonl(OUT / "calls.jsonl"):
            if (call["id"], name) in done:
                continue
            rec, model = rec or recognisers.load(name), model or PrivacyFilter()
            x = load_wav(WORK / "calls" / f"{call['id']}.wav")
            one = recognisers.transcribe(rec, x, times=True)
            two = recognisers.second_pass(rec, x, one)
            row = {"call": call["id"], "recogniser": name, "audio_seconds": round(len(x) / 16000, 2)}
            for key, t in (("first", one), ("second", two)):
                row[key] = {"text": t.text, "words": [[w.text, round(w.start, 2), round(w.end, 2)] for w in t.words], "seconds": round(t.seconds, 2),
                            "model": [[s.start, s.end, s.label] for s in model(t.text)]}
            append(path, row)


def found(row: dict, system: str) -> tuple[Transcript, list[Span]]:
    side = row[system]
    t = Transcript(side["text"], [Word(*w) for w in side["words"]], side["seconds"])
    return t, Redactor(SYSTEMS[system], model=False).spans(t.text, [Span(a, b, label, "model") for a, b, label in side["model"]])


def silence_and_listen(recogniser: str = "parakeet-v3", listeners: tuple[str, ...] = ("whisper-turbo", "parakeet-v3")) -> None:
    path = OUT / "silenced.jsonl"
    done = {(r["call"], r["system"], r["listener"]) for r in read_jsonl(path)}
    rows = [r for r in read_jsonl(OUT / "transcripts.jsonl") if r["recogniser"] == recogniser]
    for listener in listeners:
        rec = None
        for r in rows:
            for system in SYSTEMS:
                if (r["call"], system, listener) in done:
                    continue
                rec = rec or recognisers.load(listener)
                x = load_wav(WORK / "calls" / f"{r['call']}.wav")
                t, spans = found(r, system)
                where = mute.windows(t, spans, PAD)
                if system == "second":
                    where = mute.union(where + mute.unheard(x, t))
                out = recognisers.transcribe(rec, mute.silence(x, where))
                append(path, {"call": r["call"], "recogniser": recogniser, "system": system, "listener": listener,
                              "silenced": [[round(a, 2), round(b, 2)] for a, b in where], "text": out.text})


def run() -> None:
    record()
    listen()
    silence_and_listen()


def build() -> dict:
    """results/round2/metrics.json: both systems on the same new calls."""
    import numpy as np

    from .report import mcnemar, ratio_ci

    made = {c["id"]: c for c in read_jsonl(OUT / "calls.jsonl")}
    ids = list(made)
    personal = {i: [v for v in made[i]["values"] if v["kind"] not in KEEP] for i in ids}
    total = sum(len(v) for v in personal.values())
    m: dict = {"calls": len(ids), "minutes": round(sum(c["recording"]["seconds"] for c in made.values()) / 60, 1), "values": total, "text": {}, "audio": {}}
    held: dict = {}
    for name in RECOGNISERS:
        rows = {r["call"]: r for r in read_jsonl(OUT / "transcripts.jsonl") if r["recogniser"] == name}
        entry: dict = {}
        leaking = {}
        for system in SYSTEMS:
            left, n, before, kept, could, kinds, doubt = {}, 0, 0, 0, 0, dict.fromkeys(KINDS, 0), set()
            for i in ids:
                t, spans = found(rows[i], system)
                hidden = mask(t.text, spans)
                if doubts(t.text, spans):
                    doubt.add(i)
                for v in made[i]["values"]:
                    if v["kind"] in KEEP:
                        could += readable(v, t.text) == "whole"
                        kept += readable(v, t.text) == "whole" and readable(v, hidden) == "whole"
                        continue
                    before += leaks(v, t.text, loose=True) != "no"
                    if leaks(v, hidden, loose=True) != "no":
                        n += 1
                        kinds[v["kind"]] += 1
                        left[i] = left.get(i, 0) + 1
            leaking[system], held[(name, system)] = [i in left for i in ids], doubt
            entry[system] = {"readable_before": before, "left": n, "left_share": ratio_ci(np.array([left.get(i, 0) for i in ids]), np.array([len(personal[i]) for i in ids])),
                             "calls_with_something_left": len(left), "left_by_kind": kinds, "business_values_kept": kept, "business_values_heard": could,
                             "released": len(ids) - len(doubt), "released_with_something_left": len(set(left) - doubt)}
        entry["calls_test"] = mcnemar(leaking["first"], leaking["second"])
        entry["second_pass_seconds_per_call"] = round(sum(r["second"]["seconds"] - r["first"]["seconds"] for r in rows.values()) / len(ids), 2)
        m["text"][name] = entry
    rows = read_jsonl(OUT / "silenced.jsonl")
    for listener in dict.fromkeys(r["listener"] for r in rows):
        by = {(r["call"], r["system"]): r for r in rows if r["listener"] == listener}
        # what the listener hears in the untouched recording is its own first pass
        by |= {(r["call"], "untouched"): {"text": r["first"]["text"], "silenced": []} for r in read_jsonl(OUT / "transcripts.jsonl") if r["recogniser"] == listener}
        entry, leaking = {}, {}
        for system in ("untouched", *SYSTEMS):
            left, kinds, whole, kept, could = {}, dict.fromkeys(KINDS, 0), 0, 0, 0
            for i in ids:
                text, plain = by[(i, system)]["text"], by[(i, "untouched")]["text"]
                for v in made[i]["values"]:
                    if v["kind"] in KEEP:
                        could += readable(v, plain) == "whole"
                        kept += readable(v, plain) == "whole" and readable(v, text) == "whole"
                        continue
                    got = leaks(v, text, loose=True)
                    if got != "no":
                        left[i], kinds[v["kind"]], whole = left.get(i, 0) + 1, kinds[v["kind"]] + 1, whole + (got == "whole")
            seconds = sum(c["recording"]["seconds"] for c in made.values())
            leaking[system] = [i in left for i in ids]
            entry[system] = {"left": sum(left.values()), "left_whole": whole, "left_share": ratio_ci(np.array([left.get(i, 0) for i in ids]), np.array([len(personal[i]) for i in ids])),
                             "calls_with_something_left": len(left), "left_by_kind": kinds, "business_values_kept": kept, "business_values_heard": could,
                             "silenced_share": round(sum(b - a for i in ids for a, b in by[(i, system)]["silenced"]) / seconds, 4)}
            if system in SYSTEMS:
                free = set(ids) - held[("parakeet-v3", system)]
                entry[system] |= {"released": len(free), "released_with_something_left": len(free & set(left))}
        entry["calls_test"] = mcnemar(leaking["first"], leaking["second"])
        m["audio"][listener] = entry
    # share of the personal seconds of the calls, to read the silenced share against
    said = sum(b - a for c in made.values() for (a, b), t in zip(c["recording"]["turn_times"], c["turns"])
               if any(v["spoken"].lower() in t["spoken"].lower() for v in c["values"] if v["kind"] not in KEEP))
    m["share_of_turns_with_personal_data"] = round(said / sum(c["recording"]["seconds"] for c in made.values()), 4)
    (OUT / "metrics.json").write_text(json.dumps(m, indent=1, ensure_ascii=False) + "\n")
    return m
