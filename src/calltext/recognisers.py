"""Five speech recognisers behind one call: audio in, text and (where the model gives them) word times out."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from .assets import fetch
from .channel import RATE

NAMES = {
    "whisper-base": "Whisper base", "whisper-small": "Whisper small", "whisper-turbo": "Whisper large-v3-turbo",
    "parakeet-v3": "Parakeet TDT 0.6B v3", "qwen3-asr": "Qwen3-ASR 0.6B",
}


@dataclass
class Word:
    text: str
    start: float
    end: float


@dataclass
class Transcript:
    text: str
    words: list[Word] = field(default_factory=list)
    seconds: float = 0.0


def chunks(x: np.ndarray, longest: float = 25.0) -> list[tuple[int, int]]:
    """Cut at silences (Silero VAD) so that every recogniser gets exactly the same pieces."""
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    parts = get_speech_timestamps(x, VadOptions(max_speech_duration_s=longest, min_silence_duration_ms=500, speech_pad_ms=200))
    out: list[list[int]] = []
    for p in parts:
        if out and p["end"] - out[-1][0] <= longest * RATE:
            out[-1][1] = p["end"]
        else:
            out.append([p["start"], p["end"]])
    return [(a, b) for a, b in out] or [(0, len(x))]


class Whisper:
    def __init__(self, asset: str, threads: int = 2):
        from faster_whisper import WhisperModel

        self.model = WhisperModel(str(fetch(asset)), device="cpu", compute_type="int8", cpu_threads=threads)

    def piece(self, x: np.ndarray, times: bool) -> tuple[str, list[Word]]:
        segs, _ = self.model.transcribe(x, language="es", beam_size=1, temperature=0.0, condition_on_previous_text=False,
                                        word_timestamps=times)
        segs = list(segs)
        words = [Word(w.word.strip(), float(w.start), float(w.end)) for s in segs for w in (s.words or [])]
        return " ".join(s.text.strip() for s in segs), words


class Sherpa:
    """Parakeet and Qwen3-ASR through sherpa-onnx."""

    def __init__(self, name: str, threads: int = 2):
        import sherpa_onnx

        d = fetch(name)
        if name == "parakeet-v3":
            self.rec = sherpa_onnx.OfflineRecognizer.from_transducer(
                encoder=str(d / "encoder.int8.onnx"), decoder=str(d / "decoder.int8.onnx"), joiner=str(d / "joiner.int8.onnx"),
                tokens=str(d / "tokens.txt"), num_threads=threads, model_type="nemo_transducer")
        else:
            self.rec = sherpa_onnx.OfflineRecognizer.from_qwen3_asr(
                conv_frontend=str(d / "conv_frontend.onnx"), encoder=str(d / "encoder.int8.onnx"), decoder=str(d / "decoder.int8.onnx"),
                tokenizer=str(d / "tokenizer"), num_threads=threads, max_total_len=1024, max_new_tokens=400)

    def piece(self, x: np.ndarray, times: bool) -> tuple[str, list[Word]]:
        s = self.rec.create_stream()
        s.accept_waveform(RATE, x)
        self.rec.decode_stream(s)
        r, words = s.result, []
        if times and r.timestamps:
            ends = list(r.timestamps[1:]) + [len(x) / RATE]
            for tok, a, b in zip(r.tokens, r.timestamps, ends):
                if tok.startswith((" ", "▁")) or not words:
                    words.append(Word(tok.strip(" ▁"), a, min(b, a + 0.4)))
                else:
                    words[-1] = Word(words[-1].text + tok, words[-1].start, min(b, a + 0.4))
        return r.text.strip(), words


def load(name: str, threads: int = 2):
    return Whisper(name, threads) if name.startswith("whisper") else Sherpa(name, threads)


def transcribe(rec, x: np.ndarray, times: bool = False, cuts: list[tuple[int, int]] | None = None) -> Transcript:
    """The whole recording, piece by piece. Pieces are joined with a line break."""
    cuts = cuts if cuts is not None else chunks(x)
    t0, texts, words = time.perf_counter(), [], []
    for a, b in cuts:
        text, ws = rec.piece(x[a:b], times)
        texts.append(text)
        words += [Word(w.text, w.start + a / RATE, w.end + a / RATE) for w in ws]
    return Transcript("\n".join(t for t in texts if t), words, time.perf_counter() - t0)
