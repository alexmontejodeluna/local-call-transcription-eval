"""Silence the audio where the masked words were said, and keep the rest of the call."""

from __future__ import annotations

import numpy as np

from .channel import RATE
from .recognisers import Transcript, holes
from .redact import Span


def word_offsets(t: Transcript) -> list[tuple[int, int, float, float]]:
    """Where each timed word sits in the text: (start char, end char, start second, end second)."""
    out, at = [], 0
    for w in t.words:
        if not w.text:
            continue
        i = t.text.find(w.text, at)
        if i < 0 or i - at > 40:                  # the word list and the text can differ in punctuation
            bare = w.text.strip(".,;:?!¿¡\"'")
            i = t.text.find(bare, at) if bare else -1
            if i < 0 or i - at > 40:
                continue
            out.append((i, i + len(bare), w.start, w.end))
            at = i + len(bare)
            continue
        out.append((i, i + len(w.text), w.start, w.end))
        at = i + len(w.text)
    return out


def windows(t: Transcript, spans: list[Span], pad: float = 0.3, join: float = 0.6) -> list[tuple[float, float]]:
    """Seconds to silence. `pad` widens each stretch, because word times are only approximate; stretches closer than `join` become one."""
    offs, out = word_offsets(t), []
    for s in spans:
        hit = [(a, b) for i, j, a, b in offs if i < s.end and j > s.start]
        if hit:
            out.append((max(0.0, min(a for a, _ in hit) - pad), max(b for _, b in hit) + pad))
    return union(out, join)


def union(stretches: list, join: float = 0.6) -> list[tuple[float, float]]:
    merged: list[tuple[float, float]] = []
    for a, b in sorted(stretches):
        if merged and a - merged[-1][1] <= join:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    return merged


def unheard(x: np.ndarray, t: Transcript, pad: float = 0.1) -> list[tuple[float, float]]:
    """Speech that nobody wrote down, so nobody checked it. It is silenced too."""
    return [(max(0.0, a - pad), b + pad) for a, b in holes(x, t.words, reach=0.3, shortest=0.25, join=0.3)]


def unplaced(t: Transcript, spans: list[Span]) -> int:
    """Masked stretches of text with no time in the audio. Anything above zero means the audio cannot be released."""
    offs = word_offsets(t)
    return sum(not any(i < s.end and j > s.start for i, j, _, _ in offs) for s in spans)


def silence(x: np.ndarray, where: list[tuple[float, float]], tone: bool = False) -> np.ndarray:
    """A copy of the audio with those seconds replaced by silence, or by a quiet tone so that a listener knows."""
    out, fade = x.copy(), int(0.01 * RATE)
    for a, b in where:
        i, j = max(0, int(a * RATE)), min(len(x), int(b * RATE))
        if j <= i:
            continue
        out[i:j] = 0.02 * np.sin(2 * np.pi * 440 * np.arange(j - i) / RATE) if tone else 0.0
        out[max(0, i - fade):i] *= np.linspace(1, 0, i - max(0, i - fade), dtype=np.float32)
        out[j:j + fade] *= np.linspace(0, 1, len(out[j:j + fade]), dtype=np.float32)
    return out
