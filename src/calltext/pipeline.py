"""One call from audio to a transcript and a recording without personal data. If any step cannot do its job, nothing is released."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import mute, recognisers
from .channel import RATE
from .redact import CAUTIOUS, Redactor, doubts, mask

DEFAULT = "parakeet-v3"        # why: README, "What I would deploy"
AUDIO_NOTE = "Silencing misses what the recogniser skipped or wrote wrong. Have a person listen before this recording is shared."


@dataclass
class Result:
    status: str                     # "released", "review" or "failed"
    text: str = ""
    reasons: list[str] = field(default_factory=list)
    masked: dict[str, int] = field(default_factory=dict)
    silenced_seconds: float = 0.0
    audio_seconds: float = 0.0
    compute_seconds: float = 0.0
    audio: np.ndarray | None = None

    def public(self) -> dict:
        return {k: v for k, v in self.__dict__.items() if k != "audio"}


class Pipeline:
    """The recogniser and the redactor are passed in, so tests can use small stand-ins."""

    def __init__(self, recogniser=None, redactor: Redactor | None = None, pad: float = 0.3):
        self.recogniser = recogniser or recognisers.load(DEFAULT)
        self.redactor, self.pad = redactor or Redactor(CAUTIOUS), pad

    def __call__(self, x: np.ndarray) -> Result:
        seconds = round(len(x) / RATE, 2)
        try:
            t = recognisers.second_pass(self.recogniser, x, recognisers.transcribe(self.recogniser, x, times=True))
            if not t.text.strip():
                return Result("review", reasons=["no speech was recognised"], audio_seconds=seconds, compute_seconds=round(t.seconds, 2))
            spans = self.redactor.spans(t.text)
            reasons = doubts(t.text, spans)
            if lost := mute.unplaced(t, spans):
                reasons.append(f"{lost} masked stretch(es) could not be found in the audio")
            where = mute.union(mute.windows(t, spans, self.pad) + mute.unheard(x, t))
            counts: dict[str, int] = {}
            for s in spans:
                counts[s.label] = counts.get(s.label, 0) + 1
            return Result("review" if reasons else "released", mask(t.text, spans), reasons, counts, round(sum(b - a for a, b in where), 2),
                          seconds, round(t.seconds, 2), mute.silence(x, where, tone=True))
        except Exception as e:      # the message could quote the call, so only its type leaves this function
            return Result("failed", reasons=[type(e).__name__], audio_seconds=seconds)
