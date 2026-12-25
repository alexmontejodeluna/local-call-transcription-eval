"""Command line: `calltext run call.wav` for one recording, `calltext serve` for the HTTP service, `calltext study` for the measurements."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="calltext", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch", help="download the pinned models and check their SHA-256")
    f.add_argument("names", nargs="*", help="asset names; without names, what `run` needs")
    f.add_argument("--all", action="store_true", help="everything the study uses (about 6 GB)")
    r = sub.add_parser("run", help="transcribe one recording, take the personal data out and silence it in the audio")
    r.add_argument("audio", type=Path)
    r.add_argument("--recogniser", default="parakeet-v3")
    r.add_argument("--out", type=Path, help="write the silenced recording here")
    t = sub.add_parser("redact", help="take the personal data out of a transcript read from standard input")
    t.add_argument("--no-model", action="store_true", help="only the rules, nothing to download")
    s = sub.add_parser("serve", help="HTTP service")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    st = sub.add_parser("study", help="repeat the measurements")
    st.add_argument("step", choices=["record", "calls", "people", "silence", "bench", "report", "plot", "second-round", "demo"])
    a = p.parse_args(argv)

    if a.cmd == "fetch":
        from .assets import fetch, spec, verify

        for name in a.names or (list(spec()) if a.all else ["parakeet-v3", "privacy-filter"]):
            fetch(name)
            verify(name)
            print(f"{name}: ok")
    elif a.cmd == "run":
        from . import recognisers
        from .pipeline import AUDIO_NOTE, Pipeline
        from .service import decode

        result = Pipeline(recognisers.load(a.recogniser))(decode(a.audio.read_bytes()))
        if a.out and result.audio is not None and result.status == "released":
            import soundfile as sf

            sf.write(a.out, result.audio, 16000, subtype="PCM_16")
            print(AUDIO_NOTE, file=sys.stderr)
        print(json.dumps(result.public(), ensure_ascii=False, indent=1))
        return 0 if result.status == "released" else 2
    elif a.cmd == "redact":
        from .redact import CAUTIOUS, Redactor, doubts, mask

        text = sys.stdin.read()
        spans = Redactor(tuple(x for x in CAUTIOUS if x != "model") if a.no_model else CAUTIOUS).spans(text)
        print(mask(text, spans), end="")
        for d in doubts(text, spans):
            print("review:", d, file=sys.stderr)
    elif a.cmd == "serve":
        import uvicorn

        from .service import create_app

        uvicorn.run(create_app(), host=a.host, port=a.port, access_log=False)
    else:
        from . import experiments as e

        if a.step == "record":
            e.make_recordings()
        elif a.step == "calls":
            e.listen_to_calls()
        elif a.step == "people":
            e.listen_to_people()
        elif a.step == "silence":
            e.silence_study()
        elif a.step == "bench":
            e.bench()
            e.bench_redactor()
        elif a.step == "report":
            from .report import build

            build()
        elif a.step == "second-round":
            from . import second_round

            second_round.run()
            second_round.build()
        elif a.step == "plot":
            from .plotting import draw

            draw()
        else:
            from .demo import build

            build()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
