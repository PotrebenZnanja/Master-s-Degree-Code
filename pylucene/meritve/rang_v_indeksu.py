"""
rang_v_indeksu.py
=================
Mesto ciljev v celotnem indeksu (RV4, točka 4 mentorjevega predloga).

Za vsako poizvedbo iz out/bazen_pari.csv in vsako njeno orientacijo preišče
CELOTEN indeks z isto poizvedbo BM25, kot jo sestavi aplikacija
(app.query_variants, pylucene_main.build_boosted_query, privzete uteži polj).
Mesto para je najboljše mesto katere koli linije katere koli ciljne študije med
surovimi zadetki katere koli orientacije. To je ista enota kot candidate_pool:
cilj pride v bazen velikosti N natanko tedaj, ko je mesto ≤ N.

To skripta preveri na vseh parih in vseh velikostih iz meritev_bazen.py; ob
neujemanju se ustavi. Preveri tudi, da sta koda in indeks ista kot pri meritvi.

POGANJANJE: aplikacija NE teče (skripta naloži iste zapise in odpre isti indeks);
iz mape, v kateri je app.py:
    python rang_v_indeksu.py pot/do/out/bazen_pari.csv

Izhod poleg vhoda: bazen_indeks.csv (en par na vrstico) in bazen_indeks.json.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np


def target_doc_ids(searcher, Term, TermQuery, study: int) -> list[int]:
    ids = [sd.doc for sd in searcher.search(TermQuery(Term("study_id", f"study_{study}")),
                                            10_000).scoreDocs]
    if not ids:
        raise KeyError(f"study_{study} ni v indeksu")
    return ids


def best_positions(searcher, query, n_docs: int, wanted: dict[int, int]) -> dict[int, int]:
    """Za vsako ciljno študijo prvo mesto njene linije med zadetki (1 = prvi)."""
    found: dict[int, int] = {}
    studies = set(wanted.values())
    for pos, sd in enumerate(searcher.search(query, n_docs).scoreDocs, 1):
        s = wanted.get(sd.doc)
        if s is not None and s not in found:
            found[s] = pos
            if len(found) == len(studies):
                break
    return found


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("pari", type=Path, help="out/bazen_pari.csv iz meritev_bazen.py")
    a = ap.parse_args()
    if not Path("app.py").exists():
        raise FileNotFoundError("zaženi iz mape, v kateri je app.py")
    summary_in = json.loads((a.pari.parent / "bazen_povzetek.json").read_text(encoding="utf-8"))

    sys.path.insert(0, str(Path.cwd()))
    import app                       # zažene JVM, kot aplikacija
    import pylucene_main as plm
    import razlicica
    from org.apache.lucene.index import Term
    from org.apache.lucene.search import TermQuery

    version = razlicica.odtis(Path(app.__file__).parent, app.MODEL_PATH.parent,
                              Path(app.INDEX_DIR), app.DOCS_PKL)["razlicica"]
    if version != summary_in["razlicica"]:
        raise ValueError(f"meritev bazena je imela različico {summary_in['razlicica']}, "
                         f"koda in indeks sta zdaj {version}")
    if dict(plm.FIELD_BOOSTS) != app.FieldBoosts().model_dump():
        raise ValueError(f"uteži polj {dict(plm.FIELD_BOOSTS)} niso privzete uteži aplikacije")

    docs = app._ensure_docs_by_id()
    searcher = plm.open_searcher(app.INDEX_DIR)
    n_docs = searcher.getIndexReader().numDocs()
    rows = list(csv.DictReader(open(a.pari, encoding="utf-8")))
    sizes = sorted(int(k.split("_")[1]) for k in rows[0] if k.startswith("rang_"))
    queries = sorted({int(r["poizvedba"]) for r in rows})
    print(f"{len(rows)} parov, {len(queries)} poizvedb, {n_docs} linij v indeksu, velikosti {sizes}")

    t0 = time.perf_counter()
    position: dict[tuple[int, int], tuple[int, str]] = {}   # (poizvedba, študija) -> (mesto, orientacija)
    for i, q in enumerate(queries, 1):
        studies = {int(t) for r in rows if int(r["poizvedba"]) == q for t in r["cilji"].split()}
        wanted = {d: s for s in studies for d in target_doc_ids(searcher, Term, TermQuery, s)}
        qdoc = docs[f"study_{q}"]
        for transform, v_doc, v_line in app.query_variants(qdoc, plm.get_line(qdoc, "main")):
            for s, pos in best_positions(searcher, plm.build_boosted_query(v_doc, v_line),
                                         n_docs, wanted).items():
                if (q, s) not in position or pos < position[(q, s)][0]:
                    position[(q, s)] = (pos, transform)
        el = time.perf_counter() - t0
        print(f"  {i}/{len(queries)} study_{q}, še ~{el / i * (len(queries) - i) / 60:.0f} min",
              flush=True)

    out_rows = []
    for r in rows:
        q = int(r["poizvedba"])
        hits = [position[(q, int(t))] for t in r["cilji"].split() if (q, int(t)) in position]
        pos, transform = min(hits) if hits else (None, None)
        for n in sizes:
            in_pool = r[f"rang_{n}"] != ""
            if in_pool != (pos is not None and pos <= n):
                raise AssertionError(f"par {q}->{r['cilji']}: meritev bazena {n} pravi "
                                     f"{'v' if in_pool else 'zunaj'}, mesto v indeksu je {pos}")
        out_rows.append({**r, "mesto_v_indeksu": pos, "orientacija": transform})

    with open(a.pari.parent / "bazen_indeks.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0]))
        w.writeheader()
        w.writerows(out_rows)

    largest = sizes[-1]
    outside = [r for r in out_rows if r[f"rang_{largest}"] == ""]
    ranks = np.array([r["mesto_v_indeksu"] for r in outside if r["mesto_v_indeksu"] is not None])
    summary = {
        "razlicica": version,
        "linij_v_indeksu": n_docs,
        "skladno_z_meritvijo_bazena": sizes,
        f"parov_zunaj_bazena_{largest}": len(outside),
        "brez_zadetka": len(outside) - len(ranks),
        "mesto_v_indeksu": None if not len(ranks) else {
            "najmanj": int(ranks.min()),
            "p25": float(np.percentile(ranks, 25)),
            "mediana": float(np.median(ranks)),
            "p75": float(np.percentile(ranks, 75)),
            "p90": float(np.percentile(ranks, 90)),
            "najvec": int(ranks.max())},
    }
    json.dump(summary, open(a.pari.parent / "bazen_indeks.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
