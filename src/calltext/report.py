"""Turn the raw results into `results/metrics.json`, the only place the README, the charts and the demo take figures from."""

from __future__ import annotations

import json
import platform
from collections import Counter, defaultdict

import numpy as np
from scipy.stats import binomtest

from .calls import KEEP, KINDS
from .experiments import RECOGNISERS, RESULTS, SEED, read_jsonl
from .exposure import leaks, readable
from .numbers_es import scoring_words
from .redact import LAYERS, Redactor, doubts
from .study import REWRITTEN, call_texts, model_spans, score

REDACTORS = [*LAYERS, REWRITTEN]
FULL = "rules+model+spoken"
B = 5000


def edits(ref: list[str], hyp: list[str]) -> int:
    row = np.arange(len(hyp) + 1)
    for i, r in enumerate(ref, 1):
        prev, row = row, np.empty(len(hyp) + 1, int)
        row[0] = i
        for j, h in enumerate(hyp, 1):
            row[j] = min(prev[j] + 1, row[j - 1] + 1, prev[j - 1] + (r != h))
    return int(row[-1])


def ratio_ci(num: np.ndarray, den: np.ndarray, seed: int = SEED) -> list[float]:
    """Share and 95% interval, resampling whole clips or calls because values from the same call are not independent."""
    i = np.random.default_rng(seed).integers(len(num), size=(B, len(num)))
    s = num[i].sum(1) / np.maximum(den[i].sum(1), 1)
    return [round(float(x), 4) for x in (num.sum() / den.sum(), *np.percentile(s, [2.5, 97.5]))]


def diff_ci(a: np.ndarray, da: np.ndarray, b: np.ndarray, db: np.ndarray) -> list[float]:
    i = np.random.default_rng(SEED).integers(len(a), size=(B, len(a)))
    s = a[i].sum(1) / da[i].sum(1) - b[i].sum(1) / db[i].sum(1)
    return [round(float(x), 4) for x in (a.sum() / da.sum() - b.sum() / db.sum(), *np.percentile(s, [2.5, 97.5]))]


def mcnemar(a: list[bool], b: list[bool]) -> dict:
    only_a, only_b = sum(x and not y for x, y in zip(a, b)), sum(y and not x for x, y in zip(a, b))
    return {"only_first": only_a, "only_second": only_b, "p": float(binomtest(only_a, only_a + only_b).pvalue) if only_a + only_b else 1.0}


def speech() -> dict:
    rows = read_jsonl(RESULTS / "speech_transcripts.jsonl")
    out: dict = {}
    for s in dict.fromkeys(r["set"] for r in rows):
        table, per = {}, {}
        for name in RECOGNISERS:
            rs = sorted((r for r in rows if r["set"] == s and r["recogniser"] == name), key=lambda r: r["id"])
            ref = [scoring_words(r["reference"]) for r in rs]
            hyp = [scoring_words(r["text"]) for r in rs]
            per[name] = (np.array([edits(a, b) for a, b in zip(ref, hyp)]), np.array([len(a) for a in ref]), hyp, ref)
            table[name] = {"wer": ratio_ci(per[name][0], per[name][1]), "median_clip_wer": round(float(np.median(per[name][0] / per[name][1])), 4)}
        best = min(table, key=lambda n: table[n]["wer"][0])
        for name in RECOGNISERS:
            table[name]["minus_best"] = diff_ci(per[name][0], per[name][1], per[best][0], per[best][1])
        refs = per[best][3]
        agree = 0
        for i, ref in enumerate(refs):
            top, n = Counter(" ".join(per[name][2][i]) for name in RECOGNISERS).most_common(1)[0]
            agree += n >= 3 and top != " ".join(ref)
        out[s] = {"clips": len(refs), "words": int(per[best][1].sum()), "best": best, "recognisers": table,
                  "minutes": round(sum(r["audio_seconds"] for r in rows if r["set"] == s and r["recogniser"] == best) / 60, 1),
                  "three_recognisers_agree_against_reference": agree}
    return out


def other_text_masked(calls: list[dict], spans: dict) -> dict:
    """On the perfect transcripts, where every character is known to be personal or not: how much of the rest is masked."""
    out = {}
    for form in ("written", "spoken"):
        for name, layers in LAYERS.items():
            red, extra, rest = Redactor(layers, model=False), 0, 0
            for c in calls:
                text = "\n".join(t[form] for t in c["turns"])
                personal = np.zeros(len(text), bool)
                for v in c["values"]:
                    parts = [] if v["kind"] in KEEP else [v[form]] + (v[form].split() if v["kind"] == "name" else [])
                    for p in parts:
                        i = text.lower().find(p.lower())
                        while i >= 0:
                            personal[i:i + len(p)] = True
                            i = text.lower().find(p.lower(), i + 1)
                hidden = np.zeros(len(text), bool)
                for s in red.spans(text, spans[(c["id"], f"perfect, {form}")]):
                    hidden[s.start:s.end] = True
                letters = np.array([ch.isalnum() for ch in text])
                extra += int((hidden & ~personal & letters).sum())
                rest += int((~personal & letters).sum())
            out.setdefault(f"perfect, {form}", {})[name] = round(extra / rest, 4)
    return out


def calls_part() -> dict:
    calls = [c for c in read_jsonl(RESULTS / "calls.jsonl") if c["split"] == "test"]
    transcripts = [t for t in read_jsonl(RESULTS / "call_transcripts.jsonl") if t["split"] == "test"]
    rows = call_texts(calls, transcripts)
    spans = model_spans(rows)
    values, flags = score(calls, rows, spans)
    ids = [c["id"] for c in calls]
    personal = [v for v in values if not v["keep"]]
    out: dict = {"calls": len(calls), "minutes": round(sum(c["recording"]["seconds"] for c in calls) / 60, 1),
                 "values": sum(v["source"] == "perfect, written" for v in personal),
                 "values_by_kind": dict(Counter(v["kind"] for v in personal if v["source"] == "perfect, written")), "sources": {}}

    def by_call(source: str, test) -> tuple[np.ndarray, np.ndarray]:
        num, den = defaultdict(int), defaultdict(int)
        for v in personal:
            if v["source"] == source:
                den[v["call"]] += 1
                num[v["call"]] += bool(test(v))
        return np.array([num[i] for i in ids]), np.array([den[i] for i in ids])

    ref = {c["id"]: scoring_words("\n".join(t["spoken"] for t in c["turns"])) for c in calls}
    leaking: dict = {}
    for source in dict.fromkeys(r["source"] for r in rows):
        vs = [v for v in personal if v["source"] == source]
        kept = [v for v in values if v["source"] == source and v["keep"]]
        heard = sum(v["before"] != "no" for v in vs)
        entry: dict = {"heard_whole": ratio_ci(*by_call(source, lambda v: v["heard"] == "whole")), "heard_whole_n": sum(v["heard"] == "whole" for v in vs),
                       "readable_before": heard, "heard_whole_by_kind": {k: [sum(v["heard"] == "whole" for v in vs if v["kind"] == k), sum(v["kind"] == k for v in vs)] for k in KINDS},
                       "names_frequent": [sum(v["heard"] == "whole" for v in vs if v["frequent"] is f) for f in (True, False)],
                       "names_n": [sum(v["frequent"] is f for v in vs) for f in (True, False)], "redactors": {}}
        for name in REDACTORS:
            left = {v["call"] for v in vs if v[name] != "no"}
            leaking[(source, name)] = [i in left for i in ids]
            entry["redactors"][name] = {
                "left": sum(v[name] != "no" for v in vs), "left_whole": sum(v[name] == "whole" for v in vs), "left_share": ratio_ci(*by_call(source, lambda v: v[name] != "no")),
                "calls_with_something_left": len(left), "left_by_kind": {k: sum(v[name] != "no" for v in vs if v["kind"] == k) for k in KINDS},
                "business_values_kept": sum(v[name] == v["heard"] for v in kept if v["heard"] == "whole"), "business_values_heard": sum(v["heard"] == "whole" for v in kept)}
        doubt = {f["call"] for f in flags if f["source"] == source and f["doubts"]}
        left = {i for i, x in zip(ids, leaking[(source, FULL)]) if x}
        entry["review"] = {"sent": len(doubt), "sent_with_something_left": len(doubt & left), "released_with_something_left": len(left - doubt),
                           "released": len(calls) - len(doubt), "values_left_in_released_calls": sum(v[FULL] != "no" for v in vs if v["call"] not in doubt)}
        if source in RECOGNISERS:
            hyp = {t["call"]: scoring_words(t["text"]) for t in transcripts if t["recogniser"] == source}
            entry["wer"] = ratio_ci(np.array([edits(ref[i], hyp[i]) for i in ids]), np.array([len(ref[i]) for i in ids]))
        out["sources"][source] = entry
    tests = []
    for source in ["perfect, spoken", *RECOGNISERS]:
        for other in ("rules+model", REWRITTEN):
            tests.append({"source": source, "first": other, "second": FULL} | mcnemar(leaking[(source, other)], leaking[(source, FULL)]))
    order, top = sorted(range(len(tests)), key=lambda i: tests[i]["p"]), 0.0
    for rank, i in enumerate(order):
        top = max(top, min(1.0, tests[i]["p"] * (len(tests) - rank)))
        tests[i]["p_holm"] = top
    out["tests"] = tests
    out["other_text_masked"] = other_text_masked(calls, spans)
    return out


def held_back(split: str) -> dict[str, set[str]]:
    """Calls that a doubt keeps from being released, for each pipeline. With both recognisers, a doubt from either is enough."""
    from .experiments import PIPELINES

    rows = [t for t in read_jsonl(RESULTS / "call_transcripts.jsonl") if t["split"] == split and t["recogniser"] in PIPELINES]
    spans, red, out = model_spans([{"call": t["call"], "source": t["recogniser"], "text": t["text"]} for t in rows]), Redactor(LAYERS[FULL], model=False), {}
    for t in rows:
        if doubts(t["text"], red.spans(t["text"], spans[(t["call"], t["recogniser"])])):
            out.setdefault(t["recogniser"], set()).add(t["call"])
            out.setdefault("both", set()).add(t["call"])
    return out


def written_while_said(call: dict, value: dict, words: list) -> bool:
    """Whether the recogniser wrote any word in the seconds when this value was said."""
    i = next(i for i, t in enumerate(call["turns"]) if value["spoken"].lower() in t["spoken"].lower())
    a, b = call["recording"]["turn_times"][i]
    return any(a + 0.1 <= (w[1] + w[2]) / 2 <= b - 0.1 for w in words)


def silenced() -> dict:
    held = {split: held_back(split) for split in ("dev", "test")}
    calls = {c["id"]: c for c in read_jsonl(RESULTS / "calls.jsonl")}
    original, words = {}, {}
    for t in read_jsonl(RESULTS / "call_transcripts.jsonl"):
        original[(t["call"], t["recogniser"])], words[(t["call"], t["recogniser"])] = t["text"], t["words"]
    out: dict = {}
    groups = defaultdict(list)
    for r in read_jsonl(RESULTS / "silenced_transcripts.jsonl"):
        groups[(r["split"], r["recogniser"], r["pad"], r["listener"])].append(r)
    for (split, recogniser, pad, listener), rs in sorted(groups.items()):
        n = before = left = whole = kept = could = unread = skipped = 0
        with_left, sources = set(), ["whisper-turbo", "parakeet-v3"] if recogniser == "both" else [recogniser]
        for r in rs:
            for v in calls[r["call"]]["values"]:
                check = readable if v["kind"] in KEEP else leaks
                got, had = check(v, r["text"]), check(v, original[(r["call"], listener)])
                if v["kind"] in KEEP:
                    could += had == "whole"
                    kept += had == "whole" and got == "whole"
                    continue
                n, before, left, whole = n + 1, before + (had != "no"), left + (got != "no"), whole + (got == "whole")
                if got != "no":
                    with_left.add(r["call"])
                    if all(leaks(v, original[(r["call"], s)]) == "no" for s in sources):
                        unread += 1
                        skipped += not any(written_while_said(calls[r["call"]], v, words[(r["call"], s)]) for s in sources)
        free = {r["call"] for r in rs} - held[split].get(recogniser, set())
        seconds = sum(calls[r["call"]]["recording"]["seconds"] for r in rs)
        out.setdefault(split, []).append({
            "recogniser": recogniser, "pad": pad, "listener": listener, "calls": len(rs), "values": n, "readable_before": before, "left": left, "left_whole": whole,
            "left_not_in_transcript": unread, "left_skipped": skipped, "left_miswritten": unread - skipped, "released": len(free), "released_with_something_left": len(free & with_left),
            "calls_with_something_left": len(with_left), "business_values_kept": kept, "business_values_heard": could,
            "silenced_share": round(sum(b - a for r in rs for a, b in r["silenced"]) / seconds, 4), "calls_with_unplaced": sum(r["unplaced"] > 0 for r in rs)})
    return out


def speed() -> dict:
    out = {}
    for r in read_jsonl(RESULTS / "bench.jsonl"):
        rtf = min(r["compute_seconds"]) / r["audio_seconds"]
        out[r["recogniser"]] = {"rtf": round(rtf, 4), "rtf_runs": [round(s / r["audio_seconds"], 4) for s in r["compute_seconds"]], "peak_mb": r["peak_mb"],
                                "load_seconds": r["load_seconds"], "audio_seconds": r["audio_seconds"], "audio_hours_in_8h": round(8 / rtf, 1)}
    return out


def build() -> dict:
    m = {"machine": {"cpu": cpu(), "threads": 2, "python": platform.python_version()}, "speech": speech(), "calls": calls_part(), "silenced": silenced(), "speed": speed(),
         "redactor": json.loads((RESULTS / "bench_redactor.json").read_text())}
    (RESULTS / "metrics.json").write_text(json.dumps(m, indent=1, ensure_ascii=False) + "\n")
    return m


def cpu() -> str:
    try:
        return next(line.split(":")[1].strip() for line in open("/proc/cpuinfo") if line.startswith("model name"))
    except (OSError, StopIteration):
        return platform.processor()


def pct(x: float, d: int = 1) -> str:
    return f"{100 * x + 1e-9:.{d}f}%"       # halves go up, as on the page


def tables(m: dict) -> dict[str, str]:
    """The README tables, built from the metrics so that they cannot drift apart. A test compares them with the README."""
    from .recognisers import NAMES

    c, n = m["calls"], m["calls"]["values"]
    out = {"left": ["| Transcript from | Readable before | Rules + model | Digits first, then rules + model | **This project** | Calls with something left | Sent to a person | Left in the calls released |",
                    "|---|---|---|---|---|---|---|---|"]}
    for s in ["perfect, written", "perfect, spoken", *RECOGNISERS]:
        e, r = c["sources"][s], c["sources"][s]["redactors"]
        name = NAMES.get(s, s.capitalize().replace("Perfect, written", "Perfect text, as typed").replace("Perfect, spoken", "Perfect text, as spoken"))
        out["left"].append(f"| {name} | {pct(e['readable_before'] / n)} | {pct(r['rules+model']['left'] / n)} | {pct(r[REWRITTEN]['left'] / n)} | **{pct(r[FULL]['left'] / n)}** ({r[FULL]['left']}) "
                           f"| {r[FULL]['calls_with_something_left']} of {c['calls']} | {e['review']['sent']} | {e['review']['values_left_in_released_calls']} in {e['review']['released']} |")
    sp = m["speech"]
    out["recognisers"] = ["| Recogniser | Read sentences, clean | Same, phone channel | Banking requests* | Invented calls | Personal values written right | Audio in 8 h | Peak memory |",
                          "|---|---|---|---|---|---|---|---|"]
    for r in RECOGNISERS:
        v = m["speed"][r]
        w = [pct(sp[k]["recognisers"][r]["wer"][0]) for k in ("read, clean", "read, phone channel", "banking requests")]
        out["recognisers"].append(f"| {NAMES[r]} | {' | '.join(w)} | {pct(c['sources'][r]['wer'][0])} | {pct(c['sources'][r]['heard_whole'][0], 0)} | {v['audio_hours_in_8h']:.0f} h | {v['peak_mb'] / 1000:.1f} GB |")
    kinds = {"name": "Full name", "dni": "ID number (DNI)", "phone": "Phone", "iban": "Bank account (IBAN)", "address": "Address", "email": "Email", "birth_date": "Date of birth"}
    out["kinds"] = ["| Value | " + " | ".join(NAMES[r] for r in RECOGNISERS) + " |", "|---|" + "---|" * len(RECOGNISERS)]
    for k, label in kinds.items():
        out["kinds"].append(f"| {label} | " + " | ".join("{} of {}".format(*c["sources"][r]["heard_whole_by_kind"][k]) for r in RECOGNISERS) + " |")
    out["silence"] = ["| Words silenced from | Listener | Values left in the audio | Skipped by the first recogniser | Written wrong | Calls released | Of those, with something left | Audio silenced |", "|---|---|---|---|---|---|---|---|"]
    for r in m["silenced"].get("test", []):
        who = "Both" if r["recogniser"] == "both" else NAMES[r["recogniser"]]
        out["silence"].append(f"| {who} | {NAMES[r['listener']]} | {r['left']} of {r['values']} | {r['left_skipped']} | {r['left_miswritten']} | {r['released']} | {r['released_with_something_left']} | {pct(r['silenced_share'], 0)} |")
    return {k: "\n".join(v) for k, v in out.items()}
