"""
razlicica.py — the app's version, as fingerprints of what it runs and serves.

The locked test set is labelled over several days and measured once, so it
must be measured on exactly the app it was prepared with. Two fingerprints are
computed once at startup:

  aplikacija  the code that serves and scores: the app's own modules, static/,
              and the ABML model folder (both model JSONs and the mentor's .py)
  indeks      the data it serves: the Lucene index directory and the id-keyed
              document cache the app scores from

`razlicica` joins their prefixes. Every locked-set label and export row carries
it, and the export refuses a label made under another one.
"""
from __future__ import annotations

import hashlib
import time
from pathlib import Path

# The app's own code. A module added here is part of what is measured.
APP_MODULES = ("app.py", "pylucene_main.py", "abml_rerank.py",
               "zaklenjena.py", "razlicica.py")


def _files(folder: Path, pattern: str = "*") -> list[Path]:
    return [p for p in folder.rglob(pattern)
            if p.is_file() and "__pycache__" not in p.parts]


def _digest(root: Path, files: list[Path]) -> str:
    """SHA-256 over each file's path relative to `root` and its bytes."""
    h = hashlib.sha256()
    for f in sorted(files):
        h.update(f.relative_to(root).as_posix().encode() + b"\0")
        with open(f, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        h.update(b"\0")
    return h.hexdigest()


def odtis(app_dir: Path, model_dir: Path, index_dir: Path, docs_pkl: Path) -> dict:
    """The two fingerprints and the version string built from them."""
    t0 = time.perf_counter()
    missing = [m for m in APP_MODULES if not (app_dir / m).is_file()]
    if missing:
        raise FileNotFoundError(f"app modules missing from '{app_dir}': {missing}")
    if not docs_pkl.is_file():
        raise FileNotFoundError(f"document cache '{docs_pkl}' not found")
    index_files = _files(index_dir)
    if not index_files:
        raise FileNotFoundError(f"Lucene index '{index_dir}' is empty")

    code = _digest(app_dir, [app_dir / m for m in APP_MODULES] + _files(app_dir / "static"))
    model = _digest(model_dir, _files(model_dir, "*.py") + _files(model_dir, "*.json"))
    aplikacija = hashlib.sha256(f"{code}:{model}".encode()).hexdigest()
    indeks = hashlib.sha256(
        f"{_digest(index_dir, index_files)}:{_digest(docs_pkl.parent, [docs_pkl])}".encode()
    ).hexdigest()
    return {"aplikacija": aplikacija,
            "indeks": indeks,
            "razlicica": f"{aplikacija[:12]}-{indeks[:12]}",
            "sekund": round(time.perf_counter() - t0, 1)}
