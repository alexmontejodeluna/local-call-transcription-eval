"""The long runs. Every result is written as it is produced, so an interrupted run carries on where it stopped."""

from __future__ import annotations

import csv
import io
import json
import random
from pathlib import Path

import numpy as np

from . import calls, recognisers
from .assets import ROOT, STORE, fetch, fleurs_folder
from .channel import RATE, babble, phone

SEED = 20261224
RESULTS, WORK = ROOT / "results", STORE.parent / "work"
RECOGNISERS = ["parakeet-v3", "whisper-base", "whisper-small", "whisper-turbo", "qwen3-asr"]
DEV_PER_SCENARIO, TEST_PER_SCENARIO = 5, 10
N_FLEURS, N_MINDS = 80, 160


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def append(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_wav(path: Path) -> np.ndarray:
    import soundfile as sf

    return sf.read(path, dtype="float32")[0]


def fleurs_rows() -> list[list[str]]:
    with open(fleurs_folder() / "data/es_419/test.tsv") as f:
        return list(csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE))


def crowd() -> list[np.ndarray]:
    """Six FLEURS speakers that are used for background noise and never transcribed."""
    ids, out = set(), []
    for r in reversed(fleurs_rows()):
        if r[0] not in ids and len(out) < 6:
            ids.add(r[0])
            out.append(load_wav(fleurs_folder() / "test" / r[1]))
    return out


def all_calls() -> list[dict]:
    return calls.build("dev", DEV_PER_SCENARIO, SEED) + calls.build("test", TEST_PER_SCENARIO, SEED)


def make_recordings() -> None:
    """Invent the calls, read them aloud and save both the labels (results/) and the audio (work/)."""
    import soundfile as sf

    from .voices import Speaker, record

    (WORK / "calls").mkdir(parents=True, exist_ok=True)
    path, done = RESULTS / "calls.jsonl", {c["id"] for c in read_jsonl(RESULTS / "calls.jsonl")}
    speaker, people = Speaker(), crowd()
    for call in all_calls():
        wav = WORK / "calls" / f"{call['id']}.wav"
        if call["id"] in done and wav.exists():
            continue
        x, info = record(call, speaker, people, SEED)
        sf.write(wav, x, RATE, subtype="PCM_16")
        if call["id"] not in done:
            append(path, call | {"recording": info})


def listen_to_calls(names: list[str] = RECOGNISERS, split: str | None = None) -> None:
    """Transcribe every call with every recogniser, with word times where the recogniser gives them."""
    path = RESULTS / "call_transcripts.jsonl"
    done = {(r["call"], r["recogniser"]) for r in read_jsonl(path)}
    for name in names:
        rec = None
        for call in read_jsonl(RESULTS / "calls.jsonl"):
            if (call["id"], name) in done or split and call["split"] != split:
                continue
            rec = rec or recognisers.load(name)
            x = load_wav(WORK / "calls" / f"{call['id']}.wav")
            t = recognisers.transcribe(rec, x, times=True)
            append(path, {"call": call["id"], "split": call["split"], "recogniser": name, "text": t.text, "compute_seconds": round(t.seconds, 3),
                          "audio_seconds": round(len(x) / RATE, 3), "words": [[w.text, round(w.start, 2), round(w.end, 2)] for w in t.words]})


def real_speech() -> list[dict]:
    """People, not synthetic voices: FLEURS (read sentences, clean and through the phone channel) and MInDS-14 (real phone calls)."""
    import pyarrow.parquet as pq
    import soundfile as sf
    import soxr

    rng, out = random.Random(SEED), []
    rows = fleurs_rows()
    background = {r[0] for r in rows[-40:]}
    by_sentence: dict[str, list] = {}
    for r in rows:
        if r[0] not in background:
            by_sentence.setdefault(r[0], []).append(r)
    people = crowd()
    for sid in rng.sample(sorted(by_sentence), N_FLEURS):
        r = rng.choice(by_sentence[sid])
        x = load_wav(fleurs_folder() / "test" / r[1])
        noise = babble(people, len(x) / RATE, np.random.default_rng(int(sid)))
        out.append({"id": f"fleurs-{sid}", "set": "read, clean", "reference": r[2], "audio": x})
        out.append({"id": f"fleurs-{sid}", "set": "read, phone channel", "reference": r[2], "audio": phone(x, noise, 15)})
    table = pq.read_table(fetch("minds14-es") / "es-ES/train-00000-of-00001.parquet").to_pylist()
    usable = []
    for i, r in enumerate(table):
        x, sr = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32")
        if 2 <= len(x) / sr <= 30:
            usable.append((i, r["transcription"], x, sr))
    for i, text, x, sr in rng.sample(usable, N_MINDS):
        out.append({"id": f"minds14-{i}", "set": "real phone calls", "reference": text, "audio": soxr.resample(x, sr, RATE).astype(np.float32)})
    return out


def listen_to_people(names: list[str] = RECOGNISERS) -> None:
    path = RESULTS / "speech_transcripts.jsonl"
    done = {(r["id"], r["set"], r["recogniser"]) for r in read_jsonl(path)}
    clips = real_speech()
    for name in names:
        rec = None
        for c in clips:
            if (c["id"], c["set"], name) in done:
                continue
            rec = rec or recognisers.load(name)
            t = recognisers.transcribe(rec, c["audio"])
            append(path, {"id": c["id"], "set": c["set"], "recogniser": name, "reference": c["reference"], "text": t.text,
                          "compute_seconds": round(t.seconds, 3), "audio_seconds": round(len(c["audio"]) / RATE, 3)})
