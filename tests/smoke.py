"""End to end with real models: a synthetic voice reads a sentence with personal data, and nothing of it may come out. Not collected by pytest."""

import soundfile as sf

from calltext import recognisers
from calltext.channel import phone
from calltext.exposure import readable
from calltext.pipeline import Pipeline
from calltext.voices import Speaker

say = "Buenos días. Me llamo Laura García Romero. Mi teléfono es el siete seis uno, veintitrés, cuarenta y cinco, sesenta y siete. Gracias."
audio = phone(Speaker().say("dave", say, 0.95))
sf.write("/tmp/call.wav", audio, 16000)
r = Pipeline(recognisers.load("whisper-base"))(audio)
print(r.public())
assert r.status in ("released", "review") and r.masked and r.silenced_seconds > 1
assert readable({"kind": "phone", "key": {"digits": "761234567"}}, r.text) == "no"
again = recognisers.transcribe(recognisers.load("whisper-base"), r.audio).text
print("after silencing:", again)
assert readable({"kind": "phone", "key": {"digits": "761234567"}}, again) == "no"
