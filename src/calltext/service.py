"""HTTP service: send a recording, get back a transcript without personal data and, if asked, the recording with those words silenced."""

from __future__ import annotations

import base64
import io

import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile

from .channel import RATE
from .pipeline import AUDIO_NOTE, Pipeline

LIMIT_BYTES, LIMIT_SECONDS = 50_000_000, 3600


def decode(data: bytes) -> np.ndarray:
    import soundfile as sf

    x, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    if len(x) / sr > LIMIT_SECONDS:
        raise ValueError("too long")
    x = x.mean(axis=1)
    if sr != RATE:
        from scipy.signal import resample_poly

        g = np.gcd(sr, RATE)
        x = resample_poly(x, RATE // g, sr // g).astype(np.float32)
    return x


def create_app(pipeline: Pipeline | None = None) -> FastAPI:
    app = FastAPI(title="calltext", version="0.1.0")
    state = {"pipeline": pipeline}

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "loaded": state["pipeline"] is not None}

    @app.post("/v1/calls")
    def calls(file: UploadFile = File(...), audio: bool = Query(False, description="return the silenced recording as base64 WAV")) -> dict:
        data = file.file.read(LIMIT_BYTES + 1)
        if len(data) > LIMIT_BYTES:
            raise HTTPException(413, "recording too large")
        try:
            x = decode(data)
        except Exception:
            raise HTTPException(415, "could not read the recording; send WAV, FLAC or OGG up to one hour") from None
        state["pipeline"] = state["pipeline"] or Pipeline()
        r = state["pipeline"](x)
        out = r.public()
        if r.status == "failed":
            raise HTTPException(500, out)
        if r.status == "review":        # a person has to look first, so the text stays here
            out["text"] = ""
        elif audio and r.audio is not None:
            import soundfile as sf

            buf = io.BytesIO()
            sf.write(buf, r.audio, RATE, format="WAV", subtype="PCM_16")
            out["audio_note"] = AUDIO_NOTE
            out["audio_wav_base64"] = base64.b64encode(buf.getvalue()).decode()
        return out

    return app
