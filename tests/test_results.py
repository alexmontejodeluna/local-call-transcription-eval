"""The README and the page may only say what the results say."""

import json
import re
from collections import Counter
from pathlib import Path

from calltext import calls, experiments, report
from calltext.redact import LAYERS, Redactor, mask
from calltext.study import REWRITTEN

ROOT = Path(__file__).resolve().parents[1]
M = json.loads((ROOT / "results" / "metrics.json").read_text())
README = (ROOT / "README.md").read_text()
C, SRC = M["calls"], M["calls"]["sources"]
FULL, PLAIN = "rules+model+spoken", "rules+model"


def left(source, redactor):
    return SRC[source]["redactors"][redactor]["left"]


def silenced(recogniser, listener):
    return next(r for r in M["silenced"]["test"] if r["recogniser"] == recogniser and r["listener"] == listener)


def test_tables_are_the_metrics():
    for name, table in report.tables(M).items():
        assert table in README, name


def test_sentences_are_the_metrics():
    pct = report.pct
    n, p, w, spoken = C["values"], SRC["parakeet-v3"], SRC["whisper-turbo"], SRC["perfect, spoken"]
    numeric = ("dni", "phone", "iban", "email")
    heard = M["speech"]["read, phone channel"]["recognisers"]
    gap = heard["parakeet-v3"]["minus_best"]
    a, b = silenced("parakeet-v3", "whisper-turbo"), silenced("both", "whisper-turbo")
    said = [
        f"{C['calls']} invented calls ({C['minutes']:.0f} minutes) with {n} personal values",
        f"rules plus model left {pct(left('perfect, written', PLAIN) / n)} of the values",
        f"they left {pct(left('perfect, spoken', PLAIN) / n)}, including all {sum(spoken['redactors'][PLAIN]['left_by_kind'][k] for k in numeric)} ID numbers",
        f"left {pct(left('parakeet-v3', PLAIN) / n)} of the values in its transcripts",
        f"the same detectors left {pct(left('whisper-turbo', PLAIN) / n)}",
        f"Whisper turbo recovered {a['left']} of the {a['values']} values, although that transcript had only {left('parakeet-v3', FULL)} left. {a['left_not_in_transcript']} of the {a['left']}",
        f"it had skipped {a['left_skipped']} of them, writing nothing while they were said, and had written {a['left_miswritten']} wrong",
        f"brings the {a['left']} down to {b['left']}",
        f"The best one wrote {pct(w['heard_whole'][0], 0)} of the personal values without a mistake, and {w['heard_whole_by_kind']['iban'][0]} of 20 bank accounts",
        f"Parakeet got {p['names_frequent'][0]} of {p['names_n'][0]} names right",
        f"and {p['names_frequent'][1]} of {p['names_n'][1]} when they were not",
        f"it was {w['names_frequent'][0]} and {w['names_frequent'][1]}",
        f"Whisper turbo wrote {w['redactors'][FULL]['business_values_heard']} of the 80 order numbers and prices correctly and Parakeet {p['redactors'][FULL]['business_values_heard']}",
        f"In {M['speech']['banking requests']['three_recognisers_agree_against_reference']} of the {M['speech']['banking requests']['clips']} MInDS-14 clips",
        f"its error rate is {pct(heard['parakeet-v3']['wer'][0])} against {pct(heard['whisper-turbo']['wer'][0])}",
        f"(difference {100 * gap[0]:.2f} points, 95% interval −{-100 * gap[1]:.2f} to {100 * gap[2]:.2f})",
        f"{M['speed']['parakeet-v3']['audio_hours_in_8h']:.0f} hours of audio in an 8-hour shift against {M['speed']['whisper-turbo']['audio_hours_in_8h']:.0f}",
        f"adds {M['redactor']['seconds_per_call']:.1f} seconds per call",
        f"That sent {p['review']['sent']} of the 60 Parakeet calls to a person, all {p['review']['sent_with_something_left']} with something left",
        f"In {a['released_with_something_left']} of those same {a['released']} calls that were released",
        "All 80 stayed in the perfect transcripts, against {} with rules plus model on typed text".format(SRC["perfect, written"]["redactors"][PLAIN]["business_values_kept"]),
    ]
    for s in said:
        assert s in README, s
    assert p["review"]["values_left_in_released_calls"] == 0 and p["review"]["released"] == 30
    assert all(SRC[s]["redactors"][FULL]["business_values_kept"] == 80 for s in ("perfect, written", "perfect, spoken"))
    assert max(t["p_holm"] for t in C["tests"]) < 0.04 and all(t["only_first"] > t["only_second"] for t in C["tests"])
    assert all(0 <= SRC[s]["redactors"]["model"]["left"] - left(s, PLAIN) <= 1 for s in SRC)
    assert 3 <= left("parakeet-v3", PLAIN) / left("whisper-turbo", PLAIN) < 3.5
    assert w["heard_whole"][0] == max(SRC[r]["heard_whole"][0] for r in experiments.RECOGNISERS)


def test_calls_on_disk_are_the_ones_the_code_invents():
    stored = experiments.read_jsonl(ROOT / "results" / "calls.jsonl")
    invented = experiments.all_calls()
    assert [{k: v for k, v in c.items() if k != "recording"} for c in stored] == json.loads(json.dumps(invented))
    assert Counter(c["split"] for c in stored) == {"dev": 15, "test": 60}


def test_every_run_is_complete():
    heard = experiments.read_jsonl(ROOT / "results" / "call_transcripts.jsonl")
    assert Counter(r["recogniser"] for r in heard) == {r: 75 for r in experiments.RECOGNISERS}
    people = experiments.read_jsonl(ROOT / "results" / "speech_transcripts.jsonl")
    assert Counter((r["set"], r["recogniser"]) for r in people) == {(s, r): n for s, n in (("read, clean", 80), ("read, phone channel", 80), ("banking requests", 160))
                                                                    for r in experiments.RECOGNISERS}
    assert {(r["recogniser"], r["listener"], r["calls"]) for r in M["silenced"]["test"]} == {
        (a, b, 60) for a in ("both", "parakeet-v3", "whisper-turbo") for b in experiments.LISTENERS}


def test_leaks_can_be_recounted_without_any_model():
    """The masked texts are rebuilt from the stored transcripts and the stored answers of the model."""
    from calltext.exposure import leaks
    from calltext.redact import Span

    stored = {(r["call"], r["source"]): [Span(a, b, x, "model") for a, b, x in r["spans"]] for r in experiments.read_jsonl(ROOT / "results" / "model_spans.jsonl")}
    by_id = {c["id"]: c for c in experiments.all_calls()}
    red, n = Redactor(LAYERS[FULL], model=False), Counter()
    for t in experiments.read_jsonl(ROOT / "results" / "call_transcripts.jsonl"):
        if t["split"] == "test":
            text = mask(t["text"], red.spans(t["text"], stored[(t["call"], t["recogniser"])]))
            n[t["recogniser"]] += sum(leaks(v, text) != "no" for v in by_id[t["call"]]["values"] if v["kind"] not in calls.KEEP)
    assert dict(n) == {r: left(r, FULL) for r in experiments.RECOGNISERS}
    assert REWRITTEN in SRC["parakeet-v3"]["redactors"]


def test_page_uses_the_same_metrics():
    data = (ROOT / "docs" / "data.js").read_text()
    assert json.loads(re.fullmatch(r"window\.DATA = (.*);\n", data, re.S)[1])["metrics"] == M
    assert json.loads(re.fullmatch(r"window\.DATA = (.*);\n", data, re.S)[1])["second"] == json.loads((ROOT / "results" / "round2" / "metrics.json").read_text())


def test_second_round_in_the_readme():
    from calltext import second_round

    m = json.loads((ROOT / "results" / "round2" / "metrics.json").read_text())
    for name, table in second_round.tables(m).items():
        assert table in README, name
    p, w, audio, pct = m["text"]["parakeet-v3"], m["text"]["whisper-turbo"], m["audio"]["whisper-turbo"], report.pct
    low, high = p["second"]["left_share"][1:]
    alow, ahigh = audio["second"]["left_share"][1:]
    for s in [
        f"{m['calls']} more calls ({m['minutes']:.0f} minutes, {m['values']} personal values)",
        f"the first layer left {pct(p['first']['left'] / m['values'])} of the values in Parakeet's transcripts, not {pct(left('parakeet-v3', FULL) / C['values'])}",
        f"({pct(p['ordinary']['left'] / m['values'])} and {pct(left('parakeet-v3', PLAIN) / C['values'])})",
        f"it released {p['first']['released']} and {p['first']['released_with_something_left']} had something. With the new rules it releases {p['second']['released']} and {p['second']['released_with_something_left']} do",
        f"from {p['first']['readable_before']} to {p['second']['readable_before']}",
        f"went from {pct(audio['first']['left'] / m['values'])} to {pct(audio['second']['left'] / m['values'])} (calls with something recovered: {audio['first']['calls_with_something_left']} to {audio['second']['calls_with_something_left']}, exact McNemar p < 0.001)",
        f"{pct(audio['second']['silenced_share'], 0)} of the audio against {pct(audio['first']['silenced_share'], 0)}, when {pct(m['share_of_turns_with_personal_data'], 0)} of it is turns with personal data",
        f"{audio['second']['business_values_kept']} of {audio['second']['business_values_heard']} against {audio['first']['business_values_kept']}",
        f"get through {m['speed']['parakeet-v3']['audio_hours_in_8h']:.0f} hours of audio in an 8-hour shift with Parakeet and {m['speed']['whisper-turbo']['audio_hours_in_8h']:.0f} with Whisper turbo",
        f"{p['second']['calls_with_something_left']} and {w['second']['calls_with_something_left']} of the 60 transcripts had something left, a difference that this sample cannot confirm (p = {m['parakeet_against_whisper']['p']:.2f})",
        f"The interval for the 2.9% goes from {100 * low:.1f}% to {100 * high:.1f}%, and for the 4.3% in the audio from {100 * alow:.1f}% to {100 * ahigh:.1f}%",
    ]:
        assert s in README, s
    assert audio["calls_test"]["p"] < 0.001
    assert 3.5 < (p["first"]["left"] / m["values"]) / (left("parakeet-v3", FULL) / C["values"]) < 4


def test_second_round_can_be_recounted():
    from calltext import second_round

    made = experiments.read_jsonl(ROOT / "results" / "round2" / "calls.jsonl")
    assert [{k: v for k, v in c.items() if k != "recording"} for c in made] == json.loads(json.dumps(second_round.fresh_calls()))
    before = (ROOT / "results" / "round2" / "metrics.json").read_text()
    assert json.dumps(second_round.build(), indent=1, ensure_ascii=False) + "\n" == before
