"""
test_abml_rerank.py — checks abml_rerank.py against the cache the app loads.

    python test_abml_rerank.py [path/to/chess_docs_cache_<db>.pkl]

Without an argument it reads CHESS_CACHE_PATH. Four checks, each prints OK or
stops with an error:

  1. the mentor's self-test of both exported models, the loop after iteration
     10 and state 0 (450 external pairs each, Orange);
  2. every cached study carries what the model reads (as at app startup);
  3. the 29 concept columns computed with the per-study helper cache equal the
     columns of an untouched copy of koncepti_sah.py, on pairs in which every
     study recurs as query and as candidate (a concept that mutated a cached
     helper result would show up here);
  4. the time of one pool: a new query against 200 studies, then the same
     request again.
"""
from __future__ import annotations

import importlib.util
import json
import os
import pickle
import random
import sys
import time

import abml_rerank as ar


def load_docs(path: str) -> dict:
    with open(path, "rb") as f:
        docs = pickle.load(f)
    return {d["metadata"]["study_id"]: d for d in docs
            if not str(d["metadata"]["study_id"]).startswith("nunn_")}


def untouched_concepts():
    """A second, unpatched import of koncepti_sah.py."""
    spec = importlib.util.spec_from_file_location(
        "koncepti_sah_untouched", ar.MODEL_PATH.parent / "koncepti_sah.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main(cache_path: str) -> int:
    for path in (ar.MODEL_PATH, ar.MODEL_PATH_0):
        model = ar.ABCN2Napovednik(path)
        test = json.load(open(path.with_name(f"{path.stem}_test_zunanji.json"),
                              encoding="utf-8"))
        d = max(abs(model.p_podobno(r["atributi"]) - r["p_podobno_orange"]) for r in test)
        if d >= 1e-12:
            raise SystemExit(f"1. MISMATCH {path.name}: rules differ from Orange by {d:.2e}")
        print(f"1. OK  {path.name}: rules = Orange on {len(test)} external pairs "
              f"(max difference {d:.1e})")
    nap = ar.ABCN2Napovednik(ar.MODEL_PATH)

    docs = load_docs(cache_path)
    ranker = ar.AbmlRanker(docs, ar.MODEL_PATH)        # runs check_documents
    print(f"2. OK  {len(docs)} studies carry what the model reads; {ranker.describe()}")

    rng = random.Random(0)
    ids = sorted(docs)
    queries, cands = rng.sample(ids, 5), rng.sample(ids, 40)
    pairs = [(q, c) for q in queries for c in cands] + [(c, q) for q in queries for c in cands[:10]]
    rng.shuffle(pairs)
    ref = untouched_concepts()
    columns = nap.stolpci_konceptov
    n_cells = 0
    for q, c in pairs:
        rq, rc = ranker.record(q), ranker.record(c)
        for col, kon in columns.items():
            cached = ar.koncepti_sah.KONCEPTI[kon]["fn"](rq, rc)
            plain = ref.KONCEPTI[kon]["fn"](rq, rc)
            if cached != plain:
                raise SystemExit(f"3. MISMATCH {q} / {c} {col}: cached {cached!r}, untouched {plain!r}")
            n_cells += 1
    print(f"3. OK  {n_cells} concept cells over {len(pairs)} pairs equal the untouched concepts")

    t0 = time.perf_counter()
    for q, c in pairs[:40]:
        for kon in columns.values():
            ref.KONCEPTI[kon]["fn"](ranker.record(q), ranker.record(c))
    plain_ms = 1000 * (time.perf_counter() - t0) / 40
    fresh = [s for s in ids if s not in set(queries) | set(cands)]
    query, pool = fresh[0], rng.sample(fresh[1:], 200)
    t0 = time.perf_counter()
    first = [ranker.score(query, c) for c in pool]
    cold = time.perf_counter() - t0
    t0 = time.perf_counter()
    again = [ranker.score(query, c) for c in pool]
    warm = time.perf_counter() - t0
    if first != again:
        raise SystemExit("4. MISMATCH: the same request scored differently the second time")
    print(f"4. OK  concepts without the cache {plain_ms:.0f} ms per pair; "
          f"a new query against 200 studies {cold:.2f} s, the same request again {warm:.2f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else os.environ["CHESS_CACHE_PATH"]))
