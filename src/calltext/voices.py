"""Read the invented calls aloud with Piper voices and send them through the phone channel."""

from __future__ import annotations

import random

import numpy as np

from .assets import fetch
from .channel import RATE, babble, phone

# asset, speaker id, where the voice is from
VOICES = {"dave": ("piper-davefx", 0, "Spain"), "sharvard-m": ("piper-sharvard", 0, "Spain"), "sharvard-f": ("piper-sharvard", 1, "Spain"),
          "ald": ("piper-ald", 0, "Mexico"), "mx": ("piper-mx-claude", 0, "Mexico"), "daniela": ("piper-daniela", 0, "Argentina")}
AGENTS = ["sharvard-f", "dave"]


class Speaker:
    def __init__(self, threads: int = 2):
        self.threads, self.loaded = threads, {}

    def say(self, voice: str, text: str, speed: float) -> np.ndarray:
        import sherpa_onnx
        import soxr

        asset, sid, _ = VOICES[voice]
        if asset not in self.loaded:
            d = fetch(asset)
            model = next(p for p in d.iterdir() if p.suffix == ".onnx")
            cfg = sherpa_onnx.OfflineTtsConfig(model=sherpa_onnx.OfflineTtsModelConfig(
                vits=sherpa_onnx.OfflineTtsVitsModelConfig(model=str(model), tokens=str(d / "tokens.txt"), data_dir=str(d / "espeak-ng-data"),
                                                           noise_scale=0.0, noise_scale_w=0.0), num_threads=self.threads))
            self.loaded[asset] = sherpa_onnx.OfflineTts(cfg)
        a = self.loaded[asset].generate(text, sid=sid, speed=speed)
        x = np.asarray(a.samples, dtype=np.float32)
        return soxr.resample(x, a.sample_rate, RATE).astype(np.float32)


def record(call: dict, speaker: Speaker, crowd: list[np.ndarray], seed: int) -> tuple[np.ndarray, dict]:
    """The recording of one call and how it was made. The same seed gives the same recording."""
    rng = random.Random(f"{seed}-{call['id']}")
    agent = rng.choice(AGENTS)
    customer = rng.choice([v for v in VOICES if v != agent and VOICES[v][0] != VOICES[agent][0] or v not in AGENTS and v != agent])
    speeds = {"A": rng.uniform(0.95, 1.15), "C": rng.uniform(0.9, 1.2)}
    snr = rng.choice([10, 15, 20])
    parts, marks, t = [np.zeros(int(0.4 * RATE), np.float32)], [], 0.4
    for turn in call["turns"]:
        x = speaker.say(agent if turn["who"] == "A" else customer, turn["spoken"], speeds[turn["who"]])
        x = x / (np.abs(x).max() + 1e-9) * (0.8 if turn["who"] == "A" else 0.6)
        marks.append([round(t, 3), round(t + len(x) / RATE, 3)])
        gap = np.zeros(int(rng.uniform(0.25, 0.7) * RATE), np.float32)
        parts += [x, gap]
        t += (len(x) + len(gap)) / RATE
    clean = np.concatenate(parts)
    noise = babble(crowd, len(clean) / RATE, np.random.default_rng(abs(hash_int(f"{seed}{call['id']}"))))
    info = {"agent": agent, "customer": customer, "origin": VOICES[customer][2], "snr_db": snr, "seconds": round(len(clean) / RATE, 2), "turn_times": marks}
    return phone(clean, noise, snr), info


def hash_int(s: str) -> int:
    import hashlib

    return int(hashlib.sha256(s.encode()).hexdigest()[:12], 16)
