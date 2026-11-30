"""
abml_rerank.py — the ABML model as a ranking score for the app.

The model is the mentor's export of the ABML loop (thesis, chapter 7): ABCN2
rules over 104 attributes of a PAIR OF STUDIES. 75 base attributes come from
the app's own study documents (`abml_pari.pair_features`, the same cache the
app loads), 29 expert concepts from the two main lines (`koncepti_sah.py`).
The exported files are used verbatim from the folder that holds the model
JSON (CHESS_ABML_MODEL), so the export of the next closed iteration replaces
that folder and nothing in the app.

Two models are loaded from that folder: the loop after iteration 10, which can
order the pool, and the loop's state 0 (before ABML, no concepts, no
arguments, CHESS_ABML_MODEL_0), which only scores the locked test set's export
so that the concepts' contribution can be measured there. Both run on the same
predictor and the same koncepti_sah.py.

What the score is:
  * a score of two STUDIES, read from their main lines. Every line of a
    candidate study carries its study's score, and the query is searched with
    its main line;
  * query first, candidate second, as in the learning table;
  * a score to rank by, never to threshold: the learning pairs are balanced
    (243 : 237), a retrieval pool is not;
  * computed exactly as in the loop. That includes the loop's solver
    convention for the concepts (White unless the result is 0-1), which is
    not the app's (the side to move) on the 3,603 HHdbVI studies with Black to
    move. The convention belongs to the trained model, so changing it belongs
    in koncepti_sah.py and a new export, not here;
  * in each study's own orientation, as every learning pair was: a candidate
    the mirrored query retrieved is scored as it stands.
"""
from __future__ import annotations

import functools
import inspect
import os
import sys
from pathlib import Path

MODEL_PATH = Path(os.environ.get("CHESS_ABML_MODEL",
                                 "abml_model/abcn2_model_iter10.json")).resolve()
if not MODEL_PATH.is_file():
    raise FileNotFoundError(
        f"ABML model '{MODEL_PATH}' not found. Put the mentor's export there — the "
        f"model JSON with abml_pari.py, kuznetsov_lab.py, koncepti_sah.py and "
        f"napovednik_abcn2.py beside it — or point CHESS_ABML_MODEL at its JSON.")
MODEL_PATH_0 = Path(os.environ.get(
    "CHESS_ABML_MODEL_0", MODEL_PATH.parent / "abcn2_model_iter00.json")).resolve()
if not MODEL_PATH_0.is_file():
    raise FileNotFoundError(
        f"ABML state-0 model '{MODEL_PATH_0}' not found. Put abcn2_model_iter00.json "
        f"beside '{MODEL_PATH.name}' or point CHESS_ABML_MODEL_0 at it.")
if MODEL_PATH_0.parent != MODEL_PATH.parent:
    raise ValueError(
        f"Both ABML models must sit in one folder, because they share its "
        f"koncepti_sah.py and predictor: '{MODEL_PATH.parent}' and '{MODEL_PATH_0.parent}'.")
sys.path.insert(0, str(MODEL_PATH.parent))

import abml_pari                                  # noqa: E402  the mentor's files, verbatim
import koncepti_sah                               # noqa: E402
import kuznetsov_lab as kl                        # noqa: E402
from napovednik_abcn2 import ABCN2Napovednik      # noqa: E402

# Studies whose model record and main-line helpers stay in memory. One pool
# touches a few hundred studies, so this holds the last dozen or so queries.
STUDY_CACHE = 4096

# What the model reads from a study document. `kuznetsov_lab.compact_doc`
# reads with .get(), so a missing key would silently become 0, '-' or an empty
# token list (and two empty lists have Jaccard 1); `check_documents` turns
# that into an error at startup instead.
SPEC_KEYS = kl.SPEC_KEEP + ("positions",)
START_KEYS = abml_pari.CAT_START_EQ
RESULTS = ("1-0", "0-1", "1/2-1/2")


# ── The concepts' per-study helpers, computed once per study ──────────────────
def _per_study(fn):
    """One koncepti_sah helper, memoised on the main line it reads."""
    @functools.lru_cache(maxsize=STUDY_CACHE)
    def cached(fen: str, uci: tuple, result: str):
        return fn({"fen": fen, "uci": list(uci), "result": result})

    @functools.wraps(fn)
    def helper(p: dict):
        return cached(p["fen"], tuple(p["uci"]), p["result"])
    return helper


def _cache_study_helpers() -> int:
    """
    The concepts replay both main lines many times — about 40 ms per pair, most
    of a request. Every helper of koncepti_sah that takes one study record `p`
    reads only its fen, uci and result, so it is computed once per study: the
    query's once per query, a candidate's for as long as it stays cached. The
    concept functions look their helpers up as module globals when called, so
    replacing those globals is enough and koncepti_sah.py stays as exported.
    That the cached and the uncached concepts agree is checked by
    test_abml_rerank.py, which also shows that no concept mutates a helper's
    result.
    """
    names = [n for n, fn in vars(koncepti_sah).items()
             if inspect.isfunction(fn) and fn.__module__ == koncepti_sah.__name__
             and not hasattr(fn, "__wrapped__")
             and list(inspect.signature(fn).parameters) == ["p"]]
    for n in names:
        setattr(koncepti_sah, n, _per_study(getattr(koncepti_sah, n)))
    return len(names)


N_CACHED_HELPERS = _cache_study_helpers()


# ── Study records ─────────────────────────────────────────────────────────────
def _missing(doc: dict) -> list[str]:
    """What the model reads and this study document lacks."""
    main = doc["lines"][0]
    out = [] if main["line_id"] == "main" else ["lines[0] is not the main line"]
    out += [f"spec.{k}" for k in SPEC_KEYS if k not in main["spec"]]
    out += [f"lines[0].{k}" for k in kl.FAMILIES_LINE if k not in main]
    out += [f"static.{k}" for k in kl.FAMILIES_STATIC if k not in doc["static"]]
    out += [f"spec_start.{k}" for k in START_KEYS if k not in doc["spec_start"]]
    if doc["metadata"]["result"] not in RESULTS:
        out.append(f"metadata.result={doc['metadata']['result']!r}")
    return out


def check_documents(docs_by_id: dict) -> None:
    """Every study must carry what the model reads; raises naming the first few."""
    bad = {sid: m for sid, d in docs_by_id.items() if (m := _missing(d))}
    if bad:
        first = "; ".join(f"{sid}: {', '.join(m)}" for sid, m in list(bad.items())[:3])
        raise RuntimeError(
            f"{len(bad)} cached studies lack what the ABML model reads ({first}). "
            f"The model was trained on the documents main.ipynb writes; this cache "
            f"is not that version.")


def study_record(doc: dict) -> dict:
    """The model's view of one study: the compact document and its main line."""
    meta, main = doc["metadata"], doc["lines"][0]
    return {"doc": kl.compact_doc(doc),
            "pgn": {"fen": meta["fen_start"], "uci": list(main["uci_moves"]),
                    "result": meta["result"]}}


# ── The ranker ────────────────────────────────────────────────────────────────
class AbmlRanker:
    """The model's score of (query study, candidate study), and its rules."""

    def __init__(self, docs_by_id: dict, model_path: Path):
        check_documents(docs_by_id)
        self.docs = docs_by_id
        self.model_path = model_path
        self.model = ABCN2Napovednik(model_path)
        self.record = functools.lru_cache(maxsize=STUDY_CACHE)(
            lambda sid: study_record(self.docs[sid]))

    def describe(self) -> str:
        return (f"{self.model_path.name}, {len(self.model.pravila)} rules over "
                f"{len(self.model.atributi)} attributes, {N_CACHED_HELPERS} concept "
                f"helpers computed once per study")

    def attributes(self, query_id: str, cand_id: str) -> dict:
        return self.model.atributi_para(self.record(query_id), self.record(cand_id))

    def score(self, query_id: str, cand_id: str) -> float:
        """P(similar) as the rules estimate it — for ranking, not for a cut-off."""
        return self.model.p_podobno(self.attributes(query_id, cand_id))

    def fired_rules(self, query_id: str, cand_id: str) -> list[dict]:
        return self.model.sprozena_pravila(self.attributes(query_id, cand_id))
