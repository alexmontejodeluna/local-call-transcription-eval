import base64
import io

import numpy as np
import pytest
from fastapi.testclient import TestClient

from calltext import mute
from calltext.channel import RATE, alaw, phone
from calltext.pipeline import Pipeline
from calltext.recognisers import Transcript, Word
from calltext.redact import Redactor
from calltext.service import create_app


class Scripted:
    """Stands in for a recogniser: says the same words for any audio."""

    def __init__(self, text, step=0.5, drop=()):
        self.text, self.step, self.drop = text, step, drop

    def piece(self, x, times):
        ws = [Word(w, i * self.step, (i + 1) * self.step) for i, w in enumerate(self.text.split()) if w not in self.drop]
        return self.text, ws


def pipeline(text, **kw):
    return Pipeline(Scripted(text, **kw), Redactor(("rules", "spoken")), pad=0.1)


@pytest.fixture(autouse=True)
def one_piece(monkeypatch):
    monkeypatch.setattr("calltext.recognisers.chunks", lambda x: [(0, len(x))])
    monkeypatch.setattr("calltext.recognisers.holes", lambda *a, **k: [])
    monkeypatch.setattr("calltext.mute.holes", lambda *a, **k: [])


NOISE = np.random.default_rng(0).normal(0, 0.1, 8 * RATE).astype(np.float32)


def test_masked_words_are_silent_and_the_rest_is_untouched():
    r = pipeline("El móvil es 761234567 gracias por todo")(NOISE)
    assert r.status == "released" and r.text == "El móvil es [PHONE] gracias por todo"
    a, b = int(1.5 * RATE), int(2.0 * RATE)
    assert np.abs(r.audio[a:b]).max() < 0.03
    assert np.array_equal(r.audio[: RATE], NOISE[: RATE]) and np.array_equal(r.audio[3 * RATE:], NOISE[3 * RATE:])


def test_a_masked_word_without_a_time_stops_the_release():
    r = pipeline("El móvil es 761234567 gracias", drop={"761234567"})(NOISE)
    assert r.status == "review" and "audio" in r.reasons[0]


def test_silence_goes_to_review_and_errors_do_not_quote_the_call():
    assert pipeline("")(NOISE).status == "review"

    class Broken:
        def piece(self, x, times):
            raise RuntimeError("DNI 91230405Z")

    r = Pipeline(Broken(), Redactor(("rules",)))(NOISE)
    assert r.status == "failed" and "91230405" not in str(r.public())


def test_windows_join_and_find_words_with_punctuation():
    t = Transcript("Es, 76 12 34. Vale", [Word("Es", 0, 1), Word("76", 1, 2), Word("12", 2, 3), Word("34.", 3, 4), Word("Vale", 6, 7)])
    spans = Redactor(("spoken",)).spans("x")
    assert spans == [] and mute.windows(t, spans) == []
    from calltext.redact import Span

    assert mute.windows(t, [Span(4, 9, "PHONE", ""), Span(10, 12, "PHONE", "")], pad=0.1) == [(0.9, 4.1)]


def wav(x):
    import soundfile as sf

    b = io.BytesIO()
    sf.write(b, x, RATE, format="WAV")
    return b.getvalue()


def test_service_returns_text_and_audio_only_when_released():
    c = TestClient(create_app(pipeline("El móvil es 761234567 gracias por todo")))
    r = c.post("/v1/calls?audio=true", files={"file": ("a.wav", wav(NOISE))}).json()
    assert r["status"] == "released" and "[PHONE]" in r["text"] and base64.b64decode(r["audio_wav_base64"])[:4] == b"RIFF"
    assert "listen before" in r["audio_note"]
    c = TestClient(create_app(pipeline("¿Me dice su DNI? Sí es el nov tres Pérez")))
    r = c.post("/v1/calls?audio=true", files={"file": ("a.wav", wav(NOISE))}).json()
    assert r["status"] == "review" and r["text"] == "" and "audio_wav_base64" not in r


def test_service_refuses_what_it_cannot_read():
    c = TestClient(create_app(pipeline("hola")))
    assert c.post("/v1/calls", files={"file": ("a.wav", b"nothing")}).status_code == 415


def test_phone_channel_removes_what_a_phone_removes():
    t = np.arange(2 * RATE) / RATE
    low, mid = np.sin(2 * np.pi * 80 * t), np.sin(2 * np.pi * 1000 * t)
    y = phone((low + mid).astype(np.float32) * 0.4)
    s = np.abs(np.fft.rfft(y))
    assert s[80 * 2] < 0.05 * s[1000 * 2]
    assert np.abs(alaw(mid) - mid).max() < 0.05


def test_second_pass_puts_the_skipped_answer_where_it_was_said(monkeypatch):
    from calltext import recognisers

    class Skips:
        def piece(self, x, times):
            return "al 761234567", [Word("al", 0.4, 0.6), Word("761234567", 0.7, 1.5)]

    monkeypatch.setattr("calltext.recognisers.holes", lambda *a, **k: [(2.0, 4.0)])
    t = Transcript("¿A qué móvil? Enviado", [Word("¿A", 0, 0.3), Word("qué", 0.4, 0.8), Word("móvil?", 0.9, 1.5), Word("Enviado", 5, 5.5)])
    out = recognisers.second_pass(Skips(), NOISE, t)
    assert out.text.split() == ["¿A", "qué", "móvil?", "al", "761234567", "Enviado"]
    assert [w.text for w in out.words] == out.text.split() and 2.0 <= out.words[3].start < out.words[4].end <= 4.2


def test_speech_that_nobody_wrote_is_silenced(monkeypatch):
    monkeypatch.setattr("calltext.mute.holes", lambda *a, **k: [(5.0, 6.0)])
    r = pipeline("hola gracias")(NOISE)
    assert np.abs(r.audio[5 * RATE:6 * RATE]).max() < 0.03 and np.array_equal(r.audio[: 4 * RATE], NOISE[: 4 * RATE])
