#!/usr/bin/env python
# coding: utf-8
"""
PyLucene 10.0.0 indexing & retrieval for chess study documents.

The unified study documents (built by main.ipynb's
ChessStudyAnalyzer.get_unified_document) are loaded from
``chess_docs_cache_HHdbVI.pkl`` and pushed into a BM25-scored Lucene index.
Each document's ``text`` field has the form::

    STATIC: <static tokens...>
    MAIN:   <main-line tokens...>
    VAR1:   <variation 1 tokens...>
    VAR2:   <variation 2 tokens...>
    ...

**The unit of retrieval is a LINE, not a study** (spec "Obseg", rule 1). Each
study contributes one Lucene document per line — its main line plus every
variation — keyed ``<study_id>#<line_id>`` (``study_1234#main``,
``study_1234#var3``). Each line document carries two searchable fields:

    static   the study's root-position tokens (identical for every line: static
             features describe the position before the first move)
    line     that one line's own dynamic tokens

There is deliberately no separate ``variations`` field. A variation of one
study must be able to match another study's main line, so their tokens have to
share a field; splitting them would make cross-kind matches unreachable.

This is spec item **G8**: one notion of scope governing retrieval *and* all
four measures. It also delivers **G2** by construction — the ``?…`` flags are
per line, so a study can no longer carry ``?#`` and ``?1/2`` at once. Every
measure is computed between the query line and the candidate line, including
``tactic_jaccard``/``general_jaccard`` (previously whole-tree) and
``move_edit_sim`` (previously always the main line). A study's score is the
maximum over its lines, and the line that achieved it is reported.

Notes on Lucene 10.0.0 (see https://lucene.apache.org/core/10_0_0/MIGRATE.html)
* Requires Java 21 or newer.
* ``IndexSearcher.doc(int)`` is gone — use
  ``searcher.storedFields().document(docID)`` instead.
* ``BM25Similarity(k1, b)`` is still available; ``discountOverlaps`` is now
  passed to the constructor (we keep the default ``true``).
* ``FSDirectory.open`` still takes a ``java.nio.file.Path``.
"""

from __future__ import annotations

import os
import pickle
import re
import sys
from typing import Any, Iterable

# ── PyLucene 10.0.0 imports ──────────────────────────────────────────────────
import lucene
from java.nio.file import Paths as JPaths

from org.apache.lucene.analysis.core import WhitespaceAnalyzer
from org.apache.lucene.analysis.miscellaneous import PerFieldAnalyzerWrapper
from org.apache.lucene.document import (
    Document,
    Field,
    StoredField,
    StringField,
    TextField,
)
from org.apache.lucene.index import (
    DirectoryReader,
    IndexWriter,
    IndexWriterConfig,
    Term,
)
from org.apache.lucene.queryparser.classic import QueryParser
from org.apache.lucene.search import (
    BooleanClause,
    BooleanQuery,
    BoostQuery,
    IndexSearcher,
    TermQuery,
)
from org.apache.lucene.search.similarities import BM25Similarity
from org.apache.lucene.store import FSDirectory

from java.util import HashMap


# ════════════════════════════════════════════════════════════════════════════
# Configuration
# ════════════════════════════════════════════════════════════════════════════

#DATABASE_NAME = "HHdbVI_lines_solver_turn_aesth2"
DATABASE_NAME = "combined_lines_kuznetsov"
#DATABASE_NAME = "Nunn_100"
CACHE_PATH    = f"chess_docs_cache_{DATABASE_NAME}.pkl"
INDEX_DIR     = f"chess_index/{DATABASE_NAME}"

# BM25 parameters (Bizjak's thesis used the defaults)
BM25_K1 = 1.2
BM25_B  = 0.75

# Field-level boosts at query time. Two fields only — see the module docstring
# for why main-line and variation tokens share one ``line`` field. Relative
# trust in main lines vs variations is no longer a retrieval boost; it is
# reported per result as ``candidate_line_role`` (G9).
FIELD_BOOSTS = {
    "static": 1.0,
    "line":   2.0,
}

# Weights for the combined similarity score (must sum to 1.0).
# bm25_pct comes from BM25 normalized to [0,1]; the others are bounded
# pair-features computed directly from the unified documents.
#
# 🔴 THE KEY IS THE SWITCH. `aesthetic_sim` is absent here, and a measure whose
# key is absent from the weights dict is not computed, not scored and not
# reported — not scored at zero, absent. It is the only measure that has not
# been through a labelling session (studies_aesthetics_chesthetica_EN.md: an
# aesthetic feature enters the specification only after a mixed handover built
# the way L3 prescribes, and none has), so the default run is exactly the run
# that existed before it was written. Add the key — `--w-aesthetic` on the CLI,
# the toggle in the web UI — to switch it on.
#
# There is deliberately no second flag beside the weight. A boolean that had to
# agree with a zero weight would be two controls for one decision, and the two
# would eventually disagree.
COMBINED_WEIGHTS = {
    "bm25_pct":         0.50,
    "tactic_jaccard":   0.25,
    "move_edit_sim":    0.15,
    "general_jaccard":  0.10,
}

# Field markers used by main.ipynb when concatenating tokens.
_FIELD_MARKER_RE = re.compile(r"^(STATIC|MAIN|VAR\d+):\s*", re.MULTILINE)


# ════════════════════════════════════════════════════════════════════════════
# JVM bootstrap
# ════════════════════════════════════════════════════════════════════════════

def init_vm() -> None:
    """Start the embedded JVM exactly once. Safe to call repeatedly."""
    if not lucene.getVMEnv():
        lucene.initVM(vmargs=["-Djava.awt.headless=true"])
    else:
        lucene.getVMEnv().attachCurrentThread()


# ════════════════════════════════════════════════════════════════════════════
# Tokenization helpers
# ════════════════════════════════════════════════════════════════════════════

# Lucene's classic QueryParser treats these as syntax. Our chess tokens are
# packed with them (e.g. "B>kf5", "PIN:r>Pf5->Bd7", "FORK:r@d5{Nd4,Bd7}").
# We escape them when building a parsed query and rely on a WhitespaceAnalyzer
# at index time so the tokens stay intact.
_LUCENE_SPECIALS = r'+-&|!(){}[]^"~*?:\/'


def _escape_query(text: str) -> str:
    out = []
    for ch in text:
        if ch in _LUCENE_SPECIALS:
            out.append("\\")
        out.append(ch)
    return "".join(out)


def line_key(study_id: str, line_id: str) -> str:
    """Unique key of one line: ``study_1234#main``, ``study_1234#var3``."""
    return f"{study_id}#{line_id}"


def iter_lines(doc: dict) -> list[dict]:
    """
    Every line of a unified study document, main line first.

    ``doc['lines']`` is the study's only line container, built by main1.ipynb,
    with the main line at index 0. Raise rather than reassemble it here: a
    cache without ``lines`` predates line-level retrieval and must be rebuilt,
    and silently reconstructing it would hide that.
    """
    lines = doc.get("lines")
    if lines is None:
        sid = (doc.get("metadata") or {}).get("study_id", "<unknown>")
        raise KeyError(
            f"Study '{sid}' has no 'lines' — this cache predates line-level "
            f"retrieval. Re-run main1.ipynb's cache cell to rebuild it."
        )
    return lines


def get_line(doc: dict, line_id: str) -> dict:
    """One line by id. Raises KeyError if the study has no such line."""
    for line in iter_lines(doc):
        if line["line_id"] == line_id or line["line_id"]==line_id.upper() or line["line_id"]==line_id.lower():
            return line
    sid = (doc.get("metadata") or {}).get("study_id", "<unknown>")
    have = ", ".join(l["line_id"] for l in iter_lines(doc))
    raise KeyError(f"Study '{sid}' has no line '{line_id}'. Available: {have}")


def static_text(doc: dict) -> str:
    """
    Root-position tokens of a study, shared by all its lines. Static features
    describe the position before the first move, so they genuinely cannot vary
    by line — this is the one part of a line document that is not line-specific.
    """
    static = doc.get("static") or {}
    return " ".join(
        (static.get("static_positions") or []) + (static.get("static_pawns") or [])
    )


def line_text(line: dict) -> str:
    """That line's own dynamic tokens (flags + solution terms + motifs)."""
    return " ".join(
        tok
        for field in ("dynamic_general", "dynamic_solution", "dynamic_tactics")
        for tok in (line.get(field) or [])
    )


def _build_analyzer() -> PerFieldAnalyzerWrapper:
    """
    WhitespaceAnalyzer for every searchable field — chess tokens contain
    punctuation that StandardAnalyzer would shred. Per-field wrapper lets
    us swap in a different analyzer later (e.g. for free-text headers).
    """
    default_analyzer = WhitespaceAnalyzer()
    field_analyzers = HashMap()
    for field in ("static", "line"):
        field_analyzers.put(field, WhitespaceAnalyzer())
    return PerFieldAnalyzerWrapper(default_analyzer, field_analyzers)


def create_index(index_path: str) -> IndexWriter:
    """
    Open a fresh Lucene index at ``index_path`` (overwriting any existing
    index in that directory) and return its IndexWriter.
    """
    if not os.path.exists(index_path):
        os.makedirs(index_path)

    directory = FSDirectory.open(JPaths.get(index_path))
    config = IndexWriterConfig(_build_analyzer())
    config.setSimilarity(BM25Similarity(BM25_K1, BM25_B))
    config.setOpenMode(IndexWriterConfig.OpenMode.CREATE)
    return IndexWriter(directory, config)


def _stored_str(value: Any) -> str:
    """Force any cached value to a Java-friendly string."""
    if value is None:
        return ""
    return str(value)


def add_line_to_index(writer: IndexWriter, unified_doc: dict, line: dict,
                      static_tokens: str) -> None:
    """
    Index ONE line of a study as its own Lucene document.

    ``static_tokens`` is passed in rather than recomputed because every line of
    a study shares it — building it once per study rather than once per line
    matters on a corpus averaging ~10 lines per study.
    """
    meta = unified_doc.get("metadata", {}) or {}
    study_id = _stored_str(meta.get("study_id"))
    line_id  = _stored_str(line.get("line_id"))

    doc = Document()

    # ── stored identity ──────────────────────────────────────────────────
    doc.add(StringField("doc_key",  line_key(study_id, line_id), Field.Store.YES))
    doc.add(StringField("study_id", study_id, Field.Store.YES))
    doc.add(StringField("line_id",  line_id,  Field.Store.YES))
    # G9 -- main / alternative / dual / try_refuted
    doc.add(StoredField("line_role", _stored_str(line.get("role"))))

    # ── stored metadata ──────────────────────────────────────────────────
    # fen_start is the LINE's own starting position: a variation begins from a
    # mid-game position and the study's root FEN would not replay it.
    doc.add(StoredField("fen_start",       _stored_str(line.get("fen_start"))))
    doc.add(StoredField("study_fen_start", _stored_str(meta.get("fen_start"))))
    doc.add(StoredField("result",          _stored_str(meta.get("result"))))
    doc.add(StoredField("event",           _stored_str(meta.get("event"))))
    doc.add(StoredField("white",           _stored_str(meta.get("white"))))
    doc.add(StoredField("black",           _stored_str(meta.get("black"))))

    # ── searchable text (not stored — we don't need it back) ─────────────
    doc.add(TextField("static", static_tokens,   Field.Store.NO))
    doc.add(TextField("line",   line_text(line), Field.Store.NO))

    writer.addDocument(doc)


def close_index(writer: IndexWriter) -> None:
    """Commit and close the writer."""
    writer.commit()
    writer.close()


def build_index(docs: Iterable[dict], index_path: str = INDEX_DIR) -> int:
    """
    Build a fresh index. Returns the number of LINE documents written, which is
    larger than the number of studies.
    """
    writer = create_index(index_path)
    n = 0
    try:
        for d in docs:
            static_tokens = static_text(d)
            for line in iter_lines(d):
                add_line_to_index(writer, d, line, static_tokens)
                n += 1
    finally:
        close_index(writer)
    return n


def open_searcher(index_path: str = INDEX_DIR) -> IndexSearcher:
    """Open a read-only IndexSearcher with BM25 similarity configured."""
    directory = FSDirectory.open(JPaths.get(index_path))
    reader = DirectoryReader.open(directory)
    searcher = IndexSearcher(reader)
    searcher.setSimilarity(BM25Similarity(BM25_K1, BM25_B))
    return searcher


def _build_field_query(field: str, query_text: str, analyzer) -> Any:
    """Parse ``query_text`` against a single field, OR-combining the terms."""
    parser = QueryParser(field, analyzer)
    parser.setDefaultOperator(QueryParser.Operator.OR)
    safe = _escape_query(query_text)[:32_000]
    return parser.parse(safe) if safe else None


def build_boosted_query(query_doc: dict, query_line: dict, analyzer=None,
                        main_only: bool = False) -> Any:
    """
    BM25 query for one (study, line) pair: the study's static tokens plus that
    line's own dynamic tokens, each boosted per FIELD_BOOSTS.

    ``main_only`` restricts the candidates to main-line documents (profile V0
    of plan 1: variations of the candidate cannot contribute). It is a FILTER,
    so a main line scores exactly as it would without it.
    """
    analyzer = analyzer or WhitespaceAnalyzer()
    texts = {"static": static_text(query_doc), "line": line_text(query_line)}

    builder = BooleanQuery.Builder()
    for field, boost in FIELD_BOOSTS.items():
        text = texts[field].strip()
        if not text:
            continue
        sub = _build_field_query(field, text, analyzer)
        if sub is None:
            continue
        builder.add(BoostQuery(sub, float(boost)), BooleanClause.Occur.SHOULD)
    query = builder.build()
    if not main_only:
        return query
    return (BooleanQuery.Builder()
            .add(query, BooleanClause.Occur.MUST)
            .add(TermQuery(Term("line_id", "main")), BooleanClause.Occur.FILTER)
            .build())


def query_index_raw(
    searcher: IndexSearcher,
    query_doc: dict,
    query_line: dict,
    top_k: int = 10,
    main_only: bool = False,
) -> list[dict]:
    """
    Raw BM25 search over LINE documents. Each hit is one line of one study, so
    a single study can appear several times — once per matching line.
    """
    query = build_boosted_query(query_doc, query_line, main_only=main_only)
    top_docs = searcher.search(query, top_k)
    stored = searcher.storedFields()

    results = []
    for hit in top_docs.scoreDocs:
        doc = stored.document(hit.doc)
        results.append({
            "doc_key":         doc.get("doc_key"),
            "study_id":        doc.get("study_id"),
            "line_id":         doc.get("line_id"),
            "line_role":       doc.get("line_role"),
            "score":           float(hit.score),
            "fen_start":       doc.get("fen_start"),
            "study_fen_start": doc.get("study_fen_start"),
            "result":          doc.get("result"),
            "event":           doc.get("event"),
            "white":           doc.get("white"),
            "black":           doc.get("black"),
        })
    return results


def _tokens(text: str) -> set[str]:
    """Whitespace tokens of a text field, as a set."""
    if not text:
        return set()
    return {t for t in text.split() if t}


def _jaccard(a: set, b: set) -> float:
    if not a and not b:
        return None#1.0
    union = a | b
    return len(a & b) / len(union) if union else 0.0


def _levenshtein(s1: list, s2: list) -> int:
    """Levenshtein distance over arbitrary sequences."""
    n, m = len(s1), len(s2)
    if n == 0:
        return m
    if m == 0:
        return n
    dp = list(range(m + 1))
    for i in range(1, n + 1):
        prev, dp[0] = dp[0], i
        for j in range(1, m + 1):
            cost = 0 if s1[i - 1] == s2[j - 1] else 1
            prev, dp[j] = dp[j], min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
    return dp[m]


def move_edit_sim(uci_a: list[str], uci_b: list[str]) -> float:
    """1 − normalized Levenshtein distance over UCI move sequences."""
    if not uci_a and not uci_b:
        return 1.0
    max_len = max(len(uci_a), len(uci_b), 1)
    return 1.0 - (_levenshtein(uci_a, uci_b) / max_len)


# ── Set measures with G1 handling ──────────────────────────────────────────
# G1: the Jaccard of two EMPTY sets must not be 1. Query `32059` has no
# detected motifs, so the old convention scored 100% against every candidate
# that also had none and 0% against all others — a measure with weight 0.25
# that was measuring absence. It lifted a rejected study to rank 3 and pushed
# a relevant one from 2 to 8. These functions therefore return None ("this
# measure cannot speak here") rather than 1.0, and the caller drops it from
# the blend and renormalizes the rest.

def set_measure(a: set, b: set) -> tuple[float | None, bool]:
    """
    Returns (jaccard or None, both_empty). None means the measure is
    inapplicable to this pair and must be excluded from the blend, not
    silently counted as a perfect match.
    """
    if not a and not b:
        return None, True
    union = a | b
    return (len(a & b) / len(union) if union else None), False


def tactic_jaccard(line_a: dict, line_b: dict) -> tuple[float | None, bool]:
    """
    Tactical motifs (PIN/FORK/SKW/DIS) of the TWO LINES.

    Previously read ``aggregated.all_themes_detected`` — the union over the
    whole study tree — so two studies could score highly on motifs present in
    neither line being compared (G8). Now scoped to the line, like every other
    measure.
    """
    return set_measure(set(line_a.get("dynamic_tactics") or []),
                       set(line_b.get("dynamic_tactics") or []))


def general_jaccard(line_a: dict, line_b: dict) -> tuple[float | None, bool]:
    """
    Dynamic ``?…`` flags of the TWO LINES.

    This is G2: flags per line rather than per tree. `42819` shares the query's
    FEN and main line but scored 83% because the query's *variation* tree
    carried ``?1/2``, while two unrelated studies scored 100%.
    """
    return set_measure(set(line_a.get("dynamic_general") or []),
                       set(line_b.get("dynamic_general") or []))


# ── Aesthetic measure (studies_aesthetics_chesthetica_EN.md) ───────────────
# Chesthetica's principles as a similarity measure, not as a beauty score. Two
# studies can both be beautiful and be unrelated, so the aggregate is not used;
# what is compared is the principle vector, and only the three values §6 puts
# forward: P7 sparsity, P3 move geometry per solver move, T9 underpromotion,
# and T8 cross-check, added after the corpus pass.
# Computed by main.ipynb and read from `line['aesth']` — nothing is recomputed
# here, the same rule as the spec features below.
#
# The two continuous terms are AGREEMENTS, not similarities of magnitude: a
# difference is divided by the corpus 10th-to-90th decile span of that feature,
# so two lines a full inter-decile range apart score 0 and identical ones score
# 1. The spans are measured over all 93 839 main lines and are the numbers in
# §3 of the document; they are the scale of the feature, so they belong here
# rather than in a config.
P3_SPAN = 0.123     # 0.247 - 0.124, deciles 90/10 of P3 per solver move
P7_SPAN = 0.417     # 0.750 - 0.333, deciles 90/10 of sparsity


def _agreement(a: float, b: float, span: float) -> float:
    """1 at equality, 0 once the two are a whole inter-decile span apart."""
    return max(0.0, 1.0 - abs(a - b) / span)


def aesthetic_sim(line_a: dict, line_b: dict) -> tuple[float, dict]:
    """
    Agreement of the two LINES on the aesthetic principles, and the terms it
    was made of.

    Sparsity always speaks — every line has a starting position — so this
    measure is never inactive as a whole. The other two terms drop out on their
    own conditions and the mean is taken over those that remain:

      geometry        only when BOTH lines move a rook, bishop or queen. With
                      nothing but knights, kings and pawns moving, Chesthetica's
                      d/r takes a handful of values and the per-move mean is a
                      counter of move types rather than geometry (§6.1: it
                      explains 0.91 of the within-signature variance in `NP:PP`
                      against 0.19 in `RP:RPP`).
      underpromotion  G1, as for the other set measures: two lines that both
                      lack it are not thereby alike. Jaccard over the promotion
                      PIECE types, so a rook and a knight underpromotion agree
                      on the theme's presence and disagree on its content.
      crosscheck      G1 again, on presence. 4.9 % of studies, so it is silent
                      on most pairs and decisive on few — the same shape as
                      underpromotion, which is the point of including it.
    """
    a, b = line_a.get("aesth"), line_b.get("aesth")
    if a is None or b is None:
        raise KeyError(
            "Missing aesthetic data — this cache predates the aesthetic "
            "features. Re-run main.ipynb's cache cell to rebuild it."
        )

    parts = {"sparsity": _agreement(a["p7_sparsity_start"],
                                    b["p7_sparsity_start"], P7_SPAN)}
    if a["p3_long_range_solver_moves"] and b["p3_long_range_solver_moves"]:
        parts["geometry"] = _agreement(a["p3_per_solver_move"],
                                       b["p3_per_solver_move"], P3_SPAN)
    under, _ = set_measure(set(a["t9_underpromotions"]), set(b["t9_underpromotions"]))
    if under is not None:
        parts["underpromotion"] = under
    # T8, the same G1 shape: two lines that both lack a cross-check are not
    # thereby alike, so the term is absent rather than 1.0. Presence only — the
    # count is kept in the line record but a study with three cross-checks is
    # not "more alike" to one with three than to one with one.
    cross, _ = set_measure({"crosscheck"} if a["t8_crosschecks"] else set(),
                           {"crosscheck"} if b["t8_crosschecks"] else set())
    if cross is not None:
        parts["crosscheck"] = cross

    return sum(parts.values()) / len(parts), parts


# ── Spec features (znacilke_specifikacija.md) ──────────────────────────────
# Precomputed by main1.ipynb and cached, split by scope:
#   doc['spec_start']  section C  -- the STUDY's starting position
#   line['spec']       A/B/D/E    -- one LINE's own play
# Nothing is recomputed here; this module only compares them.

def _local_alignment(a: list, b: list, match=2, mismatch=-1, gap=-2) -> tuple[int, int]:
    """
    E2: Smith-Waterman local alignment. Returns (score, length of the best
    matching contiguous run).

    Replaces the global Levenshtein distance the spec rewrote: the shared core
    of related studies sits in the TAIL of the solution, so lines that diverge
    early but finish alike score near zero globally and high locally.
    """
    if not a or not b:
        return 0, 0
    prev = [0] * (len(b) + 1)
    lens_prev = [0] * (len(b) + 1)
    best = best_len = 0
    for i in range(1, len(a) + 1):
        cur = [0] * (len(b) + 1)
        lens_cur = [0] * (len(b) + 1)
        for j in range(1, len(b) + 1):
            diag = prev[j - 1] + (match if a[i - 1] == b[j - 1] else mismatch)
            cur[j] = max(diag, prev[j] + gap, cur[j - 1] + gap, 0)
            if cur[j] == 0:
                lens_cur[j] = 0
            elif cur[j] == diag:
                lens_cur[j] = lens_prev[j - 1] + 1
            elif cur[j] == prev[j] + gap:
                lens_cur[j] = lens_prev[j] + 1
            else:
                lens_cur[j] = lens_cur[j - 1] + 1
            if cur[j] > best:
                best, best_len = cur[j], lens_cur[j]
        prev, lens_prev = cur, lens_cur
    return best, best_len


def _set_triple(a: set, b: set, name: str) -> dict:
    """
    E4: a set comparison reported as three counts instead of one Jaccard.
    Jaccard collapses "both have it", "only the query has it" and "only the
    candidate has it" into one number; the expert's rule needs them apart.
    """
    return {f"{name}_and": len(a & b),
            f"{name}_not_c": len(a - b),
            f"{name}_not_q": len(b - a)}


def spec_pair_features(q_line: dict, c_line: dict,
                       q_start: dict, c_start: dict) -> dict:
    """
    Spec pair features for one (query line, candidate line) pair.

    Sections A/B/D/E compare the two LINES; section C compares the two STUDIES'
    starting positions and is therefore identical across all lines of a given
    candidate.
    """
    ql, cl = q_line.get("spec") or {}, c_line.get("spec") or {}
    if not ql or not cl or not q_start or not c_start:
        raise KeyError(
            "Missing spec data — cache predates the spec features. "
            "Re-run main1.ipynb's cache cell to rebuild it."
        )

    out: dict = {}

    # A -- final position OF THIS LINE
    out["end_material_match"] = ql["end_material"] == cl["end_material"]
    out["end_outcome_match"]  = ql["final_outcome_type"] == cl["final_outcome_type"]
    out["end_both_only_queens_pawns"] = bool(ql["end_only_queens_pawns"] and cl["end_only_queens_pawns"])
    out["end_king_rank_diff"] = (
        None if ql["end_king_rank_own"] is None or cl["end_king_rank_own"] is None
        else abs(ql["end_king_rank_own"] - cl["end_king_rank_own"]))
    out["both_end_in_mate"]       = bool(ql["ends_in_mate"] and cl["ends_in_mate"])
    out["mating_piece_match"]     = ql["mating_piece_type"] == cl["mating_piece_type"]
    out["both_queen_ending"]      = bool(ql["ends_in_queen_ending"] and cl["ends_in_queen_ending"])

    # B -- battery and quiet play, within this line
    out["battery_both"]        = bool(ql["battery"] and cl["battery"])
    out["battery_side_match"]  = ql["battery_side"] == cl["battery_side"]
    out["quiet_battery_both"]  = bool(ql["quiet_battery"] and cl["quiet_battery"])
    out["both_all_forcing"]    = bool(ql["all_forcing"] and cl["all_forcing"])
    out["quiet_sacrifice_both"] = bool(ql["quiet_sacrifices"] and cl["quiet_sacrifices"])

    # D -- stalemate motif and defensive queen
    out["stalemate_both"]       = bool(ql["stalemate_offer_count"] > 0 and cl["stalemate_offer_count"] > 0)
    out["stalemate_side_match"] = ql["stalemate_offer_side"] == cl["stalemate_offer_side"]
    out["stalemate_typed_both"] = bool(
        (ql["stalemate_if_last_moved_captured"] or ql["stalemate_if_checker_captured"]) and
        (cl["stalemate_if_last_moved_captured"] or cl["stalemate_if_checker_captured"]))
    out["desperado_both"]       = bool(ql["desperado_offers"] and cl["desperado_offers"])
    out["lone_queen_both"]      = bool(ql["lone_queen_phase_plies"] and cl["lone_queen_phase_plies"])

    # C -- STUDY-level starting position
    out["material_match"]           = q_start["material_signature"] == c_start["material_signature"]
    out["attacker_material_match"]  = q_start["attacker_material"] == c_start["attacker_material"]
    out["piece_set_match"]          = q_start["attacker_piece_set"] == c_start["attacker_piece_set"]
    out["material_deficit_diff"]    = abs(q_start["material_deficit_solver"] - c_start["material_deficit_solver"])
    out["both_def_king_far"] = bool(
        q_start["def_king_dist_to_pawn"] is not None and c_start["def_king_dist_to_pawn"] is not None
        and q_start["def_king_dist_to_pawn"] >= 4 and c_start["def_king_dist_to_pawn"] >= 4)

    # E1 -- transposition. The single most selective feature measured so far:
    # zero false positives across all 54 labelled pairs.
    shared = set(ql["positions"]) & set(cl["positions"])
    out["shared_positions"] = len(shared)
    out["transposes"] = len(shared) > 0

    # E2 -- local alignment at three granularity levels. Fully specified move
    # tokens almost never match between two studies, so coarser levels carry
    # the signal that the finest one loses.
    for level in (0, 1, 2):
        score, length = _local_alignment(ql[f"move_tokens_L{level}"],
                                         cl[f"move_tokens_L{level}"])
        denom = min(len(ql[f"move_tokens_L{level}"]),
                    len(cl[f"move_tokens_L{level}"])) or 1
        out[f"align_L{level}"]       = score
        out[f"align_L{level}_len"]   = length
        out[f"align_L{level}_frac"]  = round(length / denom, 3)

    # E4 -- set measures decomposed into three counts
    out.update(_set_triple(set(q_line.get("dynamic_tactics") or []),
                           set(c_line.get("dynamic_tactics") or []), "tactics"))
    out.update(_set_triple(set(q_line.get("dynamic_general") or []),
                           set(c_line.get("dynamic_general") or []), "general"))

    # E5 -- exclusion features: reasons the expert ruled a candidate OUT
    q_win = ql["final_outcome_type"] in ("mat", "promocija")
    c_win = cl["final_outcome_type"] in ("mat", "promocija")
    out["outcome_mismatch"] = q_win != c_win
    out["q_has_adv_pawn_cand_has_none"] = bool(
        q_start["adv_passed_pawn_rank_start"] > 0 and "P" not in c_start["attacker_material"])

    # E5c -- is the candidate's line a fragment from mid-solution rather than a
    # solution in its own right? A fragment starting on the defender's move is
    # not comparable to a query that starts on the solver's.
    out["line_is_fragment"] = c_line["line_id"] != "main"
    out["line_starts_defender_to_move"] = (
        c_line["fen_start"].split()[1] == ("b" if c_start["solver"] == "beli" else "w"))

    return out


def self_bm25_score(searcher: IndexSearcher, query_doc: dict, query_line: dict) -> float:
    """
    Score the query LINE against itself — the natural 100% reference, being the
    highest BM25 score this query can reach given corpus statistics.
    """
    qid = (query_doc.get("metadata") or {}).get("study_id", "")
    want = line_key(str(qid), query_line["line_id"])
    top_docs = searcher.search(build_boosted_query(query_doc, query_line), 25)
    stored = searcher.storedFields()
    for hit in top_docs.scoreDocs:
        if stored.document(hit.doc).get("doc_key") == want:
            return float(hit.score)
    if top_docs.scoreDocs:
        return float(top_docs.scoreDocs[0].score)
    return 1.0


# ── One (query line, candidate line) comparison ────────────────────────────

def active_weights(weights: dict[str, float], q_line: dict, c_line: dict) -> tuple[dict, dict]:
    """
    G1: decide which measures can speak for this pair, then renormalize the
    weights over those only. A measure whose two sets are both empty is
    excluded rather than counted as a perfect match.

    Returns (renormalized weights, {measure: bool active}).
    """
    tac, tac_empty = tactic_jaccard(q_line, c_line)
    gen, gen_empty = general_jaccard(q_line, c_line)
    has_moves = bool(q_line.get("uci_moves")) and bool(c_line.get("uci_moves"))
    active = {
        "bm25_pct":        True,
        "tactic_jaccard":  tac is not None,
        "move_edit_sim":   has_moves,
        "general_jaccard": gen is not None,
    }
    # Switched off = the key is not in `weights` and the measure is not in
    # `active` either, so it never reaches the blend or the renormalization.
    # Switched on it is always True: its sparsity term reads the two starting
    # positions, which every line has. Its other two terms drop out per pair
    # inside `aesthetic_sim` and are reported in `aesthetic_parts`.
    if "aesthetic_sim" in weights:
        active["aesthetic_sim"] = True
    total = sum(weights[k] for k, on in active.items() if on)
    if total <= 0:
        raise ValueError("Every measure that could rank this pool is switched off.")
    eff = {k: (weights[k] / total if active[k] else 0.0) for k in weights}
    return eff, active


def score_line_pair(
    q_line: dict,
    c_line: dict,
    bm25_score: float,
    self_max: float,
    weights: dict[str, float],
) -> dict:
    """
    The blend of every measure the caller asked for, for one line pair.

    Every measure reads ONLY the two line records — that is the guarantee that
    the reported candidate_line is the line actually scored. Kept in one
    function so the CLI and the web app cannot drift apart on the blend.
    An inactive measure keeps the value None all the way into the output, so
    the export never shows a number that did not enter the ranking.

    `aesthetic_sim` is switched off by leaving its key out of `weights`, in
    which case it is not computed at all and reports None — the same shape as
    an inactive measure, and for the same reason: no number that did not enter
    the ranking.
    """
    tac, tac_empty = tactic_jaccard(q_line, c_line)
    gen, gen_empty = general_jaccard(q_line, c_line)
    eff, active = active_weights(weights, q_line, c_line)

    bm25_pct = max(0.0, min(1.0, bm25_score / self_max))
    move_sim = (move_edit_sim(q_line.get("uci_moves") or [],
                              c_line.get("uci_moves") or [])
                if active["move_edit_sim"] else None)
    values = {"bm25_pct": bm25_pct, "tactic_jaccard": tac,
              "move_edit_sim": move_sim, "general_jaccard": gen}

    if "aesthetic_sim" in active:
        aes, aes_parts = aesthetic_sim(q_line, c_line)
        values["aesthetic_sim"] = aes
    else:
        aes, aes_parts = None, None

    combined = sum(eff[k] * v for k, v in values.items() if v is not None)
    return {
        "bm25_score":        bm25_score,
        "bm25_pct":          100.0 * bm25_pct,
        "tactic_jaccard":    None if tac is None else 100.0 * tac,
        "move_edit_sim":     None if move_sim is None else 100.0 * move_sim,
        "general_jaccard":   None if gen is None else 100.0 * gen,
        "aesthetic_sim":     None if aes is None else 100.0 * aes,
        # Which of the three terms spoke for this pair and what each said. The
        # blend gets one number; the expert needs to see that a 70 % was
        # sparsity alone rather than three terms agreeing.
        "aesthetic_parts":   (None if aes_parts is None else
                              {k: round(100.0 * v, 1) for k, v in aes_parts.items()}),
        "combined_pct":      100.0 * combined,
        "weights_effective": eff,
        "active_measures":   active,
        # G1 diagnostic: recorded rather than folded into the score.
        "tactics_both_empty": tac_empty,
        "general_both_empty": gen_empty,
    }


# ════════════════════════════════════════════════════════════════════════════
# Top-level search: line retrieval, study-level maximum
# ════════════════════════════════════════════════════════════════════════════

def query_index(
    searcher: IndexSearcher,
    query_doc: dict,
    query_line_id: str,
    docs_by_id: dict[str, dict],
    top_k: int = 5,
    candidate_pool: int = 200,
    exclude_self: bool = True,
) -> list[dict]:
    """
    Two-stage retrieval over LINES:

      1. Pull ``candidate_pool`` candidate LINES with BM25.
      2. Score each against the query line, then collapse to one row per
         candidate study by taking the MAXIMUM over that study's lines.

    Every returned row names the line that achieved the maximum
    (``candidate_line`` / ``candidate_line_role``) and every metric on the row
    was computed on exactly that line.

    ``candidate_pool`` counts LINES, so it must be several times larger than
    the old per-study pool to surface as many distinct studies.
    """
    qid = str((query_doc.get("metadata") or {}).get("study_id", ""))
    q_line = get_line(query_doc, query_line_id)
    q_start = query_doc.get("spec_start")

    self_max = self_bm25_score(searcher, query_doc, q_line) or 1.0
    raw_hits = query_index_raw(searcher, query_doc, q_line, top_k=candidate_pool)

    best_by_study: dict[str, dict] = {}
    lines_seen: dict[str, int] = {}
    for hit in raw_hits:
        cid = hit["study_id"]
        if exclude_self and cid == qid:
            continue
        cand_doc = docs_by_id.get(cid)
        if cand_doc is None:
            continue
        c_line = get_line(cand_doc, hit["line_id"])

        scored = score_line_pair(q_line, c_line, hit["score"], self_max, COMBINED_WEIGHTS)
        lines_seen[cid] = lines_seen.get(cid, 0) + 1

        row = {
            "study_id":            cid,
            "candidate_line":      hit["line_id"],
            "candidate_line_role": hit["line_role"],
            **scored,
            "spec": spec_pair_features(q_line, c_line, q_start, cand_doc.get("spec_start")),
            "line_uci":        list(c_line.get("uci_moves") or []),
            "fen_start":       hit["fen_start"],
            "study_fen_start": hit["study_fen_start"],
            "result": hit["result"], "event": hit["event"],
            "white":  hit["white"],  "black": hit["black"],
        }
        prev = best_by_study.get(cid)
        if prev is None or row["combined_pct"] > prev["combined_pct"]:
            best_by_study[cid] = row

    enriched = list(best_by_study.values())
    for row in enriched:
        row["lines_considered"] = lines_seen[row["study_id"]]
    enriched.sort(key=lambda r: r["combined_pct"], reverse=True)
    return enriched[:top_k]

_NUNN_RE = re.compile(r"^nunn_\d+$")
def load_cached_docs(cache_path: str = CACHE_PATH) -> list[dict]:
    """Load the unified study documents previously cached by main.ipynb."""
    if not os.path.exists(cache_path):
        raise FileNotFoundError(
            f"Cache file '{cache_path}' not found. "
            f"Run main.ipynb to build the document cache first."
        )
    with open(cache_path, "rb") as f:
        docs = pickle.load(f)
    if not isinstance(docs, list):
        raise TypeError(
            f"Expected a list of unified documents in '{cache_path}', "
            f"got {type(docs).__name__}."
        )

    kept = [d for d in docs
            if not _NUNN_RE.match(d.get("metadata", {}).get("study_id", ""))]
    print(f"Loaded {len(docs)} cached studies, {len(kept)} after dropping Nunn.")
    return kept


# ════════════════════════════════════════════════════════════════════════════
# Pretty printing
# ════════════════════════════════════════════════════════════════════════════

def _format_uci_line(uci: list[str], max_moves: int = 12) -> str:
    """Pretty-print a UCI move list with a length cap."""
    if not uci:
        return "(empty line)"
    shown = uci[:max_moves]
    suffix = " …" if len(uci) > max_moves else ""
    return " ".join(shown) + suffix


def _fmt_pct(v) -> str:
    """G1: an inactive measure prints as '  n/a', never as a number."""
    return "  n/a" if v is None else f"{v:5.1f}%"


def print_results(query_doc: dict, query_line_id: str, results: list[dict]) -> None:
    qid = (query_doc.get("metadata") or {}).get("study_id", "<unknown>")
    q_line = get_line(query_doc, query_line_id)
    print(f"\nQuery: {qid} / {query_line_id}")
    print(f"  line: {_format_uci_line(q_line.get('uci_moves') or [])}")
    print(f"\nTop {len(results)} similar studies "
          f"(score = best line of each study; same study excluded):\n")

    for rank, r in enumerate(results, 1):
        print(f"  #{rank}  {r['study_id']:<24} "
              f"combined={r['combined_pct']:5.1f}%  "
              f"bm25={_fmt_pct(r['bm25_pct'])}  "
              f"tactic_J={_fmt_pct(r['tactic_jaccard'])}  "
              f"move_sim={_fmt_pct(r['move_edit_sim'])}  "
              f"gen_J={_fmt_pct(r['general_jaccard'])}"
              + (f"  aesth={_fmt_pct(r['aesthetic_sim'])}"
                 if r["aesthetic_parts"] is not None else ""))
        # Which terms the aesthetic number was made of: a high value from
        # sparsity alone means something different from three terms agreeing.
        if r["aesthetic_parts"] is not None:
            print("        aesthetic terms: "
                  + ", ".join(f"{k} {v:.1f}%" for k, v in r["aesthetic_parts"].items()))
        print(f"        best line: {r['candidate_line']} ({r['candidate_line_role']})"
              f" - {r['lines_considered']} of its line(s) reached the pool")
        print(f"        line: {_format_uci_line(r['line_uci'])}")
        off = [k for k, on in r["active_measures"].items() if not on]
        if off:
            print(f"        G1: inactive for this pair -> {', '.join(off)}")
        spec = r["spec"]
        if spec["transposes"]:
            print(f"        transposes: shares {spec['shared_positions']} position(s)")
        if spec["align_L0_frac"] >= 0.5:
            print(f"        local alignment L0: {100*spec['align_L0_frac']:.0f}% of the shorter line")
        if r["event"]:
            print(f"        event: {r['event']}    {r['white']} - {r['black']}    {r['result']}")
        print()


# ════════════════════════════════════════════════════════════════════════════
# Profiles & CLI
# ════════════════════════════════════════════════════════════════════════════
#
# A "profile" is a complete preset of the two control surfaces:
#
#   FIELD_BOOSTS      — how much each Lucene field counts at retrieval time
#                       (static / line). There is no longer a `variations`
#                       boost: lines are the retrieval unit, so main-line and
#                       variation tokens share one field (G8). The old
#                       `main_line` value carries over to `line`.
#   COMBINED_WEIGHTS  — how much each metric contributes to the final
#                       combined_pct used for re-ranking
#                       (bm25_pct / tactic_jaccard / move_edit_sim /
#                        general_jaccard)
#
# See SIMILARITY_PROFILES.md for the full explanation of when to pick which.

PROFILES: dict[str, dict] = {
    # General-purpose default. Same as the in-code constants.
    "balanced": {
        "field_boosts": {"static": 1.0, "line": 2.0},
        "weights": {
            "bm25_pct":        0.50,
            "tactic_jaccard":  0.25,
            "move_edit_sim":   0.15,
            "general_jaccard": 0.10,
        },
    },

    # "Same tactical idea, possibly different position." Heavily weights
    # tactic Jaccard (PIN/FORK/SKW/DIS) and dynamic-flag overlap; downweights
    # static piece positions.
    "motifs": {
        "field_boosts": {"static": 0.3, "line": 2.0},
        "weights": {
            "bm25_pct":        0.30,
            "tactic_jaccard":  0.50,
            "move_edit_sim":   0.05,
            "general_jaccard": 0.15,
        },
    },

    # "Similar starting position." Trusts piece positions, pawn structure,
    # attack/defense relations. Useful for finding studies from the same
    # opening / endgame family.
    "static": {
        "field_boosts": {"static": 3.0, "line": 0.7},
        "weights": {
            "bm25_pct":        0.85,
            "tactic_jaccard":  0.05,
            "move_edit_sim":   0.05,
            "general_jaccard": 0.05,
        },
    },

    # "Similar dynamics across the whole game tree." Treats main line and
    # variations as equally important, ignores static layout.
    "dynamic": {
        "field_boosts": {"static": 0.2, "line": 1.5},
        "weights": {
            "bm25_pct":        0.45,
            "tactic_jaccard":  0.30,
            "move_edit_sim":   0.10,
            "general_jaccard": 0.15,
        },
    },

    # "Same / very similar move sequence." Useful when you want studies that
    # share concrete moves rather than abstract motifs.
    "moves": {
        "field_boosts": {"static": 0.5, "line": 2.5},
        "weights": {
            "bm25_pct":        0.30,
            "tactic_jaccard":  0.10,
            "move_edit_sim":   0.55,
            "general_jaccard": 0.05,
        },
    },

    # No re-ranking — show what raw boosted BM25 alone produces.
    "bm25-only": {
        "field_boosts": {"static": 1.0, "line": 2.0},
        "weights": {
            "bm25_pct":        1.0,
            "tactic_jaccard":  0.0,
            "move_edit_sim":   0.0,
            "general_jaccard": 0.0,
        },
    },
}

DEFAULT_PROFILE = "balanced"


def _normalize_weights(w: dict[str, float]) -> dict[str, float]:
    """Renormalize weights so they sum to 1.0. Falls back to uniform."""
    total = sum(max(0.0, float(v)) for v in w.values())
    if total <= 0:
        n = max(1, len(w))
        return {k: 1.0 / n for k in w}
    return {k: max(0.0, float(v)) / total for k, v in w.items()}


def apply_profile(name: str) -> None:
    """Mutate the module-level FIELD_BOOSTS and COMBINED_WEIGHTS in place."""
    if name not in PROFILES:
        raise ValueError(
            f"Unknown profile '{name}'. "
            f"Available: {', '.join(sorted(PROFILES))}"
        )
    preset = PROFILES[name]
    FIELD_BOOSTS.clear()
    FIELD_BOOSTS.update(preset["field_boosts"])
    COMBINED_WEIGHTS.clear()
    COMBINED_WEIGHTS.update(_normalize_weights(preset["weights"]))


def _resolve_query_doc(docs: list[dict], spec: str | None) -> dict:
    """
    Resolve a `--query` CLI value to a unified document.

      - None or "" → docs[0]
      - all-digits → docs[int(spec)]
      - anything else → first doc whose metadata.study_id == spec
    """
    if not spec:
        return docs[0]
    if spec.isdigit():
        idx = int(spec)
        if 0 <= idx < len(docs):
            return docs[idx]
        raise IndexError(f"Query index {idx} out of range (have {len(docs)} docs).")
    for d in docs:
        sid = str((d.get("metadata") or {}).get("study_id", ""))
        if sid == spec:
            return d
    raise KeyError(f"No study with study_id '{spec}' in cache.")


def _build_argparser():
    import argparse

    p = argparse.ArgumentParser(
        description=(
            "Index chess studies with PyLucene 10 and retrieve the top-K "
            "most similar studies for a query. Similarity weighting is "
            "controlled with --profile or per-knob overrides; see "
            "SIMILARITY_PROFILES.md for details."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Profile selection
    p.add_argument(
        "--profile",
        choices=sorted(PROFILES),
        default=DEFAULT_PROFILE,
        help="Preset weighting scheme. Use --list-profiles to inspect each.",
    )
    p.add_argument(
        "--list-profiles",
        action="store_true",
        help="Print all available profiles with their weights and exit.",
    )

    # Per-metric weight overrides (applied on top of the chosen profile)
    p.add_argument("--w-bm25",    type=float, default=None,
                   metavar="W", help="Override the bm25_pct weight.")
    p.add_argument("--w-tactic",  type=float, default=None,
                   metavar="W", help="Override the tactic_jaccard weight.")
    p.add_argument("--w-moves",   type=float, default=None,
                   metavar="W", help="Override the move_edit_sim weight.")
    p.add_argument("--w-general", type=float, default=None,
                   metavar="W", help="Override the general_jaccard weight.")
    p.add_argument("--w-aesthetic", type=float, default=None,
                   metavar="W", help="Switch the aesthetic measure ON at this "
                                     "weight (Chesthetica sparsity, move "
                                     "geometry, underpromotion). Omitted, the "
                                     "measure is not computed at all. No "
                                     "profile includes it.")

    # Per-field boost overrides
    p.add_argument("--boost-static", type=float, default=None,
                   metavar="B", help="BoostQuery weight for the static field.")
    p.add_argument("--boost-line",   type=float, default=None,
                   metavar="B", help="BoostQuery weight for the line field.")

    # Retrieval parameters
    p.add_argument("--query", default=None,
                   help="Study to query: integer index into cache, or study_id. "
                        "Default: first study in cache.")
    p.add_argument("--top-k", type=int, default=5,
                   help="Number of results to display.")
    p.add_argument("--query-line", default="main",
                   help="Which line of the query study to search with: "
                        "'main', or 'var<n>' for a variation.")
    p.add_argument("--candidate-pool", type=int, default=200,
                   help="How many candidate LINES to fetch before re-ranking. "
                        "Counts lines, not studies.")
    p.add_argument("--include-self", action="store_true",
                   help="Don't exclude the query study from the results.")

    # I/O
    p.add_argument("--cache", default=CACHE_PATH,
                   help="Path to the unified-docs pickle cache.")
    p.add_argument("--index-dir", default=INDEX_DIR,
                   help="Directory for the Lucene index.")
    p.add_argument("--rebuild", dest="rebuild", action="store_true", default=True,
                   help="Rebuild the Lucene index from the cache (default).")
    p.add_argument("--no-rebuild", dest="rebuild", action="store_false",
                   help="Skip indexing; reuse an existing index in --index-dir.")
    return p


def _print_profile_listing() -> None:
    print("Available profiles\n" + "─" * 60)
    for name in sorted(PROFILES):
        preset = PROFILES[name]
        fb = preset["field_boosts"]
        w = _normalize_weights(preset["weights"])
        print(f"\n  {name}")
        print(f"    field boosts:  static={fb['static']:.2f}  "
              f"line={fb['line']:.2f}")
        print(f"    weights:       bm25={w['bm25_pct']:.2f}  "
              f"tactic_J={w['tactic_jaccard']:.2f}  "
              f"move_sim={w['move_edit_sim']:.2f}  "
              f"general_J={w['general_jaccard']:.2f}")
    print("\nSee SIMILARITY_PROFILES.md for guidance on when to pick which.")


# ════════════════════════════════════════════════════════════════════════════
# Main: load cache → index → query
# ════════════════════════════════════════════════════════════════════════════

def main(argv: list[str] | None = None) -> int:
    args = _build_argparser().parse_args(argv)

    if args.list_profiles:
        _print_profile_listing()
        return 0

    # 1. Apply profile, then layer per-knob overrides on top.
    apply_profile(args.profile)

    if args.boost_static is not None: FIELD_BOOSTS["static"] = args.boost_static
    if args.boost_line   is not None: FIELD_BOOSTS["line"]   = args.boost_line

    overrides = {
        "bm25_pct":        args.w_bm25,
        "tactic_jaccard":  args.w_tactic,
        "move_edit_sim":   args.w_moves,
        "general_jaccard": args.w_general,
        "aesthetic_sim":   args.w_aesthetic,
    }
    if any(v is not None for v in overrides.values()):
        merged = dict(COMBINED_WEIGHTS)
        for k, v in overrides.items():
            if v is not None:
                merged[k] = v
        normalized = _normalize_weights(merged)
        COMBINED_WEIGHTS.clear()
        COMBINED_WEIGHTS.update(normalized)

    # 2. Bring up Lucene.
    init_vm()
    print("PyLucene initialized.")
    print(f"Profile: {args.profile}")
    print(f"  field boosts:  {dict(FIELD_BOOSTS)}")
    print(f"  weights:       "
          f"{ {k: round(v, 3) for k, v in COMBINED_WEIGHTS.items()} }")

    # 3. Load cached unified documents.
    print(f"Loading documents from '{args.cache}'...")
    docs = load_cached_docs(args.cache)
    print(f"Loaded {len(docs)} unified study documents.")


    if not docs:
        print("Nothing to index — exiting.")
        return 1

    docs_by_id = {
        str((d.get("metadata") or {}).get("study_id", "")): d
        for d in docs
    }

    # 4. Build (or reuse) the index.
    if args.rebuild:
        print(f"Building index at '{args.index_dir}'...")
        n_indexed = build_index(docs, args.index_dir)
        print(f"Indexed {n_indexed} line documents from {len(docs)} studies.")
    else:
        print(f"Reusing existing index at '{args.index_dir}'.")

    # 5. Resolve query and search.
    query_doc = _resolve_query_doc(docs, args.query)
    searcher = open_searcher(args.index_dir)
    results = query_index(
        searcher,
        query_doc,
        query_line_id=args.query_line,
        docs_by_id=docs_by_id,
        top_k=args.top_k,
        candidate_pool=args.candidate_pool,
        exclude_self=not args.include_self,
    )
    print_results(query_doc, args.query_line, results)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (FileNotFoundError, KeyError, IndexError, ValueError) as exc:
        print(f"[error] {exc}")
        sys.exit(2)
    except Exception:  # noqa: BLE001 — top-level diagnostic
        import traceback
        traceback.print_exc()
        sys.exit(3)