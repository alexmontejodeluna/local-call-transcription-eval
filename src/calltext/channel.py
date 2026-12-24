"""Turn clean speech into what a contact centre records: 8 kHz, 300-3400 Hz, G.711 A-law, with background noise."""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt

RATE = 16000
A = 87.6


def alaw(x: np.ndarray) -> np.ndarray:
    """Encode to 8-bit A-law and decode again (the loss a landline codec adds)."""
    x = np.clip(x, -1, 1)
    k = 1 + np.log(A)
    y = np.where(np.abs(x) < 1 / A, A * np.abs(x) / k, (1 + np.log(np.maximum(A * np.abs(x), 1e-12))) / k)
    y = np.round(y * 127) / 127
    z = np.where(y < 1 / k, y * k / A, np.exp(y * k - 1) / A)
    return np.sign(x) * z


def level(x: np.ndarray, rate: int) -> float:
    """Speech level: RMS of the frames that are not silence."""
    n = rate // 50
    if len(x) < n:
        return float(np.sqrt(np.mean(x**2)) + 1e-9)
    e = np.sqrt(np.mean(x[: len(x) // n * n].reshape(-1, n) ** 2, axis=1))
    return float(np.sqrt(np.mean(e[e > 0.1 * e.max()] ** 2)) + 1e-9)


def phone(x: np.ndarray, noise: np.ndarray | None = None, snr_db: float = 15.0, rate: int = RATE) -> np.ndarray:
    """Speech plus noise at `snr_db`, through the phone channel, back at `rate` because the recognisers expect 16 kHz."""
    x = x.astype(np.float64)
    if noise is not None:
        n = np.resize(noise.astype(np.float64), len(x))
        x = x + n * (level(x, rate) / level(n, rate)) * 10 ** (-snr_db / 20)
    y = resample_poly(x, 8000, rate)
    y = sosfiltfilt(butter(4, [300, 3400], "bandpass", fs=8000, output="sos"), y)
    y = alaw(y / (np.abs(y).max() + 1e-9) * 0.7)
    return resample_poly(y, rate, 8000).astype(np.float32)


def babble(voices: list[np.ndarray], seconds: float, rng: np.random.Generator, rate: int = RATE) -> np.ndarray:
    """People talking in the background: several recordings added up from random starting points."""
    n = int(seconds * rate)
    out = np.zeros(n)
    for v in voices:
        out += np.resize(np.roll(v / level(v, rate), int(rng.integers(len(v)))), n)
    return (out / max(len(voices), 1)).astype(np.float32)
