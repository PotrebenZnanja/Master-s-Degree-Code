"""
zaklenjena.py — the locked test set: block 1 of the reserve, labelled blind.

What the thesis (section 2.3) and the mentor's instructions fix:

  * Block 1 is the first 30 queries of the 60-query reserve, in the reserve's
    order (stratified sample of the whole collection, seed 20260811). Block 2
    stays for a later evaluation and is not known to this module.
  * Per query, the 12 candidates a development session would have shown: the
    query's main line, the pool ranked by the combined score with ABML off,
    one line per study, the outcome filter on. The list is frozen once and is
    never recomputed or rewritten.
  * Labelling is blind: random order, no scores, measures or ranks, only
    `podobno` / `različno`, no justification. Every label is stored with its
    time; the first label of a pair is never overwritten. Queries are labelled
    in the reserve's order, as the stopping rule requires.
  * The export has one row per candidate of every labelled query: the first
    label and its time, BM25, the combined score, ABML state 10, ABML state 0
    and the app version.

Files in ZAKLENJENA_DIR:
  seznam.csv    vrstni_red, poizvedba, kandidat, linija   (what the mentor gets)
  ocene.csv     the same pairs with bm25_pct, combined_pct, razlicica
                (scores at the time the list was frozen; never shown while labelling)
  oznake.jsonl  one line per click, append-only
"""
from __future__ import annotations

import csv
import io
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

# The reserve's first 30 queries, in the reserve's order (HHdb numbers, as
# typed into the app). Source: znacilke_specifikacija.md, "Predlagan zaklenjen
# nabor", seed 20260811.
BLOK_1 = (1905, 8977, 10169, 10621, 11791, 16404, 24603, 27656, 27931, 28030,
          31950, 32166, 36233, 37411, 37844, 46854, 53126, 54562, 54879, 57835,
          58211, 60575, 64275, 69133, 71699, 74047, 80830, 85143, 86845, 90238)
N_KANDIDATOV = 12
OZNAKE = ("podobno", "različno")

DIR = Path(os.environ.get("CHESS_ZAKLENJENA_DIR", "zaklenjena"))
SEZNAM = DIR / "seznam.csv"
OCENE = DIR / "ocene.csv"
DNEVNIK = DIR / "oznake.jsonl"

SEZNAM_POLJA = ("vrstni_red", "poizvedba", "kandidat", "linija")
OCENE_POLJA = ("poizvedba", "kandidat", "linija", "bm25_pct", "combined_pct", "razlicica")
IZVOZ_POLJA = ("poizvedba", "kandidat", "linija", "oznaka", "cas_oznake",
               "bm25_pct", "combined_pct", "abml_10", "abml_0", "razlicica")


class NapakaZaklenjene(ValueError):
    """A precondition of the locked set does not hold."""


def study_id(n: int) -> str:
    return f"study_{n}"


def hhdb(sid: str) -> int:
    prefix, _, num = sid.partition("_")
    if prefix != "study" or not num.isdigit():
        raise NapakaZaklenjene(f"'{sid}' is not an HHdb study id")
    return int(num)


# ── Freezing the list ─────────────────────────────────────────────────────────
def zamrzni(prikazani: dict[int, list[dict]], razlicica: str) -> list[dict]:
    """
    Write seznam.csv and ocene.csv from the rows a development session would
    have shown for each block-1 query. `prikazani[q]` is the `results` list of
    /api/similar, in its order. Refuses to run twice.
    """
    if SEZNAM.exists() or OCENE.exists():
        raise NapakaZaklenjene(f"the list is already frozen in '{DIR}'; it is never rewritten")
    if list(prikazani) != list(BLOK_1):
        raise NapakaZaklenjene("rows must be given for the block-1 queries, in order")
    seznam, ocene = [], []
    for i, q in enumerate(BLOK_1, 1):
        rows = prikazani[q]
        cands = [hhdb(r["study_id"]) for r in rows]
        if len(rows) != N_KANDIDATOV or len(set(cands)) != N_KANDIDATOV:
            raise NapakaZaklenjene(f"query {q}: {len(set(cands))} distinct candidates "
                                   f"shown, not {N_KANDIDATOV}")
        if q in cands:
            raise NapakaZaklenjene(f"query {q} is among its own candidates")
        for r, c in zip(rows, cands):
            seznam.append({"vrstni_red": i, "poizvedba": q, "kandidat": c,
                           "linija": r["candidate_line"]})
            ocene.append({"poizvedba": q, "kandidat": c, "linija": r["candidate_line"],
                          "bm25_pct": r["bm25_pct"], "combined_pct": r["combined_pct"],
                          "razlicica": razlicica})
    DIR.mkdir(parents=True, exist_ok=True)
    _write_csv(OCENE, OCENE_POLJA, ocene)
    _write_csv(SEZNAM, SEZNAM_POLJA, seznam)
    return seznam


def _write_csv(path: Path, fields, rows) -> None:
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


# ── Reading ───────────────────────────────────────────────────────────────────
def seznam() -> list[dict]:
    """The frozen list, checked against block 1."""
    if not SEZNAM.exists():
        raise NapakaZaklenjene(f"no frozen list in '{DIR}' — freeze it first")
    rows = list(csv.DictReader(open(SEZNAM, encoding="utf-8")))
    for r in rows:
        r["vrstni_red"], r["poizvedba"], r["kandidat"] = (
            int(r["vrstni_red"]), int(r["poizvedba"]), int(r["kandidat"]))
    order = []
    for r in rows:
        if not order or order[-1] != r["poizvedba"]:
            order.append(r["poizvedba"])
    if tuple(order) != BLOK_1:
        raise NapakaZaklenjene(f"'{SEZNAM}' does not list block 1 in its order")
    for q in BLOK_1:
        n = len({r["kandidat"] for r in rows if r["poizvedba"] == q})
        if n != N_KANDIDATOV:
            raise NapakaZaklenjene(f"'{SEZNAM}': query {q} has {n} candidates")
    return rows


def ocene() -> dict[tuple, dict]:
    rows = list(csv.DictReader(open(OCENE, encoding="utf-8")))
    return {(int(r["poizvedba"]), int(r["kandidat"]), r["linija"]): r for r in rows}


def dnevnik() -> list[dict]:
    if not DNEVNIK.exists():
        return []
    with open(DNEVNIK, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def prve_oznake(events: list[dict]) -> dict[tuple, dict]:
    """The first label of every labelled pair — the one that counts."""
    first: dict[tuple, dict] = {}
    for e in events:
        first.setdefault((e["poizvedba"], e["kandidat"], e["linija"]), e)
    return first


def stanje() -> list[dict]:
    """Per block-1 query, in order: how many of its candidates carry a label, how many `podobno`."""
    first = prve_oznake(dnevnik())
    out = []
    for i, q in enumerate(BLOK_1, 1):
        labels = [e["oznaka"] for k, e in first.items() if k[0] == q]
        out.append({"vrstni_red": i, "poizvedba": q, "oznacenih": len(labels),
                    "podobnih": labels.count("podobno"), "kandidatov": N_KANDIDATOV})
    return out


def z_obema_razredoma(st: list[dict]) -> int:
    """Complete queries with both labels — what the stopping rule counts."""
    return sum(1 for s in st if s["oznacenih"] == N_KANDIDATOV
               and 0 < s["podobnih"] < N_KANDIDATOV)


# ── Labelling ─────────────────────────────────────────────────────────────────
def zapisi_oznako(poizvedba: int, kandidat: int, linija: str, oznaka: str,
                  razlicica: str) -> dict:
    """
    Append one label. A pair already labelled keeps its first label; the new
    click is recorded after it. A query can be labelled only once every
    earlier block-1 query is complete, so the labelled queries are always the
    reserve's first ones.
    """
    if oznaka not in OZNAKE:
        raise NapakaZaklenjene(f"label must be one of {OZNAKE}, not {oznaka!r}")
    rows = seznam()
    if not any(r["poizvedba"] == poizvedba and r["kandidat"] == kandidat
               and r["linija"] == linija for r in rows):
        raise NapakaZaklenjene(f"({poizvedba}, {kandidat}, {linija}) is not in the frozen list")
    for s in stanje():
        if s["poizvedba"] == poizvedba:
            break
        if s["oznacenih"] < N_KANDIDATOV:
            raise NapakaZaklenjene(f"query {s['poizvedba']} (#{s['vrstni_red']}) is not "
                                   f"complete; queries are labelled in the reserve's order")
    event = {"poizvedba": poizvedba, "kandidat": kandidat, "linija": linija,
             "oznaka": oznaka,
             "cas": datetime.now(timezone.utc).isoformat(timespec="seconds"),
             "razlicica": razlicica}
    DIR.mkdir(parents=True, exist_ok=True)
    with open(DNEVNIK, "a", encoding="utf-8") as f:
        f.write(json.dumps(event, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
    return prve_oznake(dnevnik())[(poizvedba, kandidat, linija)]


# ── Export ────────────────────────────────────────────────────────────────────
def izvoz(abml_10: Callable[[str, str], float], abml_0: Callable[[str, str], float],
          razlicica: str) -> str:
    """
    The export CSV: one row per candidate of every labelled query, in the
    frozen order. Refuses a partly labelled query, a label or a frozen score
    made under another app version, and an export with nothing labelled.
    """
    rows, scores, events = seznam(), ocene(), dnevnik()
    other = {e["razlicica"] for e in events} | {s["razlicica"] for s in scores.values()}
    if other - {razlicica}:
        raise NapakaZaklenjene(f"labels or frozen scores were made under version(s) "
                               f"{sorted(other - {razlicica})}, the app is {razlicica}; "
                               f"the app changed during the measurement")
    done = [s["poizvedba"] for s in stanje() if s["oznacenih"] == N_KANDIDATOV]
    partial = [s for s in stanje() if 0 < s["oznacenih"] < N_KANDIDATOV]
    if partial:
        raise NapakaZaklenjene(
            "partly labelled: " + ", ".join(f"{s['poizvedba']} ({s['oznacenih']}/12)"
                                            for s in partial))
    if not done:
        raise NapakaZaklenjene("no query is labelled yet")
    first = prve_oznake(events)
    out = io.StringIO()
    w = csv.DictWriter(out, fieldnames=IZVOZ_POLJA, lineterminator="\n")
    w.writeheader()
    for r in rows:
        if r["poizvedba"] not in done:
            continue
        key = (r["poizvedba"], r["kandidat"], r["linija"])
        q, c = study_id(r["poizvedba"]), study_id(r["kandidat"])
        w.writerow({"poizvedba": r["poizvedba"], "kandidat": r["kandidat"],
                    "linija": r["linija"], "oznaka": first[key]["oznaka"],
                    "cas_oznake": first[key]["cas"],
                    "bm25_pct": scores[key]["bm25_pct"],
                    "combined_pct": scores[key]["combined_pct"],
                    "abml_10": round(abml_10(q, c), 6), "abml_0": round(abml_0(q, c), 6),
                    "razlicica": razlicica})
    return out.getvalue()
