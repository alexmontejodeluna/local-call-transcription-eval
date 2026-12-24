"""Every download this project uses, pinned to a commit and checked against a SHA-256 before anything reads it."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tarfile
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(os.environ.get("CALLTEXT_HOME", Path(__file__).resolve().parents[2]))
SPEC = ROOT / "data_spec" / "assets.json"
STORE = Path(os.environ.get("CALLTEXT_STORE", ROOT / "models"))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def spec() -> dict:
    return json.loads(SPEC.read_text())


def fetch(name: str) -> Path:
    """Folder with the files of one asset. Files already there are checked again only if their size differs from the pin."""
    a = spec()[name]
    folder = STORE / name
    for rel, pin in a["files"].items():
        dest = folder / rel
        if dest.exists() and dest.stat().st_size == pin["bytes"]:
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        kind = "datasets/" if a.get("dataset") else ""
        url = f"https://huggingface.co/{kind}{a['repo']}/resolve/{a['revision']}/{urllib.parse.quote(rel)}"
        tmp = dest.with_suffix(dest.suffix + ".part")
        with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
            shutil.copyfileobj(r, f, 1 << 20)
        if (got := sha256(tmp)) != pin["sha256"]:
            raise RuntimeError(f"{name}/{rel}: SHA-256 {got} is not the pinned {pin['sha256']}")
        tmp.rename(dest)
    return folder


def verify(name: str) -> None:
    for rel, pin in spec()[name]["files"].items():
        if sha256(STORE / name / rel) != pin["sha256"]:
            raise RuntimeError(f"{name}/{rel} does not match its pinned SHA-256")


def fleurs_folder() -> Path:
    folder = fetch("fleurs-es")
    if not (folder / "test").exists():
        with tarfile.open(folder / "data/es_419/audio/test.tar.gz") as t:
            t.extractall(folder, filter="data")
    return folder
