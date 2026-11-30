"""
Chess Studies Similarity Visualizer — FastAPI backend.

Wraps pylucene_main so the user can:
  * pick a query study AND one of its lines (main line or a variation),
  * see the most similar studies,
  * interactively reweight the five similarity measures
    (bm25 / tactic_jaccard / move_edit_sim / general_jaccard / aesthetic_sim)
    and the two Lucene field boosts (static / line).

**The unit of retrieval is a LINE.** Each study contributes one indexed
document per line, so a variation of one study can match another study's main
line. Every measure is computed between the query line and the candidate line
(spec G8/G2); a study's score is the maximum over its lines, and the line that
achieved it is what the result names (spec G7).

The re-ranking math lives in ``pylucene_main.score_line_pair`` and is called
from here rather than reimplemented, so the CLI and the web app cannot drift
apart on the blend.

The pool can instead be ordered by the ABML model (``rank_by="abml"``): the
rules learned with the expert's arguments score each candidate STUDY against
the query study (``abml_rerank.py``).

The locked test set (thesis 2.3) is frozen, labelled blind and exported through
``/api/zaklenjena/*`` and the page ``/zaklenjena`` (``zaklenjena.py``). Every
label and export row carries the app's version (``razlicica.py``).
"""
from __future__ import annotations

import os
import pickle
import random
import re
import time
from pathlib import Path
from typing import Any, Literal, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.gzip import GZipMiddleware
from pydantic import BaseModel

# --- Bring up Lucene before importing anything that touches PyLucene proxies. ---
import pylucene_main as plm
plm.init_vm()

from pylucene_main import (  # noqa: E402  (import after init_vm)
    build_index,
    get_line,
    iter_lines,
    load_cached_docs,
    open_searcher,
    query_index_raw,
    score_line_pair,
    self_bm25_score,
    spec_pair_features,
    FIELD_BOOSTS,
    PROFILES,
)
from abml_rerank import AbmlRanker, MODEL_PATH, MODEL_PATH_0  # noqa: E402
import razlicica  # noqa: E402
import zaklenjena as zak  # noqa: E402


# ── Configuration ─────────────────────────────────────────────────────────────
INDEX_DIR = os.environ.get("CHESS_INDEX_DIR", plm.INDEX_DIR)
CACHE_PATH = os.environ.get("CHESS_CACHE_PATH", plm.CACHE_PATH)
DOCS_PKL = Path(os.environ.get("CHESS_DOCS_PKL", "cache/docs_by_id.pkl"))
REBUILD_INDEX = os.environ.get("CHESS_REBUILD_INDEX", "0") == "1"


# ── Globals (loaded once at startup) ──────────────────────────────────────────
DOCS_BY_ID: dict[str, dict] = {}
SEARCHER = None  # set in startup
ABML: Optional[AbmlRanker] = None  # set in startup: the loop after iteration 10
ABML0: Optional[AbmlRanker] = None  # set in startup: the loop's state 0, export only
RAZLICICA: dict = {}  # set in startup, once the index exists


app = FastAPI(title="Chess Similarity Explorer")
app.add_middleware(GZipMiddleware, minimum_size=65536)


# ── Schemas ───────────────────────────────────────────────────────────────────
class Weights(BaseModel):
    """
    Weights for the re-ranking blend. Don't need to sum to 1 — we normalize.

    ``aesthetic_sim`` is None unless the UI toggle is on, and None means the
    measure does not run: not computed, not blended, not reported. It is the
    one measure that has not been through a labelling session, so the default
    request is exactly the request that existed before it was written. A weight
    of 0.0 is NOT the same thing — that runs the measure and shows it while
    contributing nothing.
    """
    bm25_pct:        float = 0.50
    tactic_jaccard:  float = 0.25
    move_edit_sim:   float = 0.15
    general_jaccard: float = 0.10
    aesthetic_sim:   Optional[float] = None


class FieldBoosts(BaseModel):
    """
    Per-field BM25 boosts at retrieval time.

    Two fields, not three. Main-line and variation tokens share one ``line``
    field because a variation of one study has to be able to match another
    study's main line; a separate ``variations`` field would make those matches
    unreachable. Relative trust in main lines vs variations is reported per
    result as ``candidate_line_role`` instead of being a retrieval boost.
    """
    static: float = 1.0
    line:   float = 2.0


class SimilarRequest(BaseModel):
    query_id: str
    # Which line of the query study to search with: "main", or "var<n>".
    query_line: str = "main"
    weights: Weights = Weights()
    field_boosts: FieldBoosts = FieldBoosts()
    top_k: int = 25
    # Counts candidate LINES, not studies, so it needs to be several times
    # larger than a per-study pool to surface as many distinct studies.
    candidate_pool: int = 200
    profile: Optional[str] = None  # if set, ignores `weights` and `field_boosts`
    # Profile V0 of plan 1: only the candidates' MAIN lines are retrievable,
    # their variations cannot contribute. Off by default.
    main_lines_only: bool = False
    # What orders the pool. "combined": the weighted blend above. "abml": the
    # ABML model's score of the two STUDIES (their main lines), the blend
    # breaking ties; the query must be searched with its main line.
    rank_by: Literal["combined", "abml"] = "combined"


# ── Startup: load the cache, build/reuse the index ────────────────────────────
def _is_line_shaped(doc: dict) -> bool:
    """
    A document from the line-level pipeline carries both of these.

    ``aesth`` is deliberately NOT checked here. Only the aesthetic measure
    reads it, that measure is off unless switched on, and the four measures
    that are always on work on a cache that predates it. Demanding it at
    startup would refuse a usable cache over a feature the run may never touch;
    `pylucene_main.aesthetic_sim` raises instead, at the point of use.
    """
    return "lines" in doc and "spec_start" in doc


def _ensure_docs_by_id() -> dict[str, dict]:
    """
    Load the unified docs cache and key it by study_id.

    Two caches are in play and it matters which is stale:

      CACHE_PATH   the notebook's output (chess_docs_cache_<db>.pkl)
      DOCS_PKL     a derived id-keyed copy of it, written here

    DOCS_PKL is checked for shape before being trusted. Without that, a
    derived file built from a pre-line-level cache would keep being reused
    even after CACHE_PATH was repointed at a fresh one — the failure would
    survive deleting the *source* cache, which is exactly the wrong place to
    look for it.
    """
    if DOCS_PKL.exists():
        with open(DOCS_PKL, "rb") as f:
            cached = pickle.load(f)
        if cached and _is_line_shaped(next(iter(cached.values()))):
            return cached
        print(f"[startup] '{DOCS_PKL}' predates line-level retrieval — "
              f"discarding it and rebuilding from '{CACHE_PATH}'.")
        DOCS_PKL.unlink()

    docs_list = load_cached_docs(CACHE_PATH)
    by_id = {
        str((d.get("metadata") or {}).get("study_id", "")): d
        for d in docs_list
        if (d.get("metadata") or {}).get("study_id") is not None
    }
    DOCS_PKL.parent.mkdir(parents=True, exist_ok=True)
    with open(DOCS_PKL, "wb") as f:
        pickle.dump(by_id, f)
    return by_id


@app.on_event("startup")
def _startup() -> None:
    global DOCS_BY_ID, SEARCHER, ABML, ABML0, RAZLICICA
    plm.init_vm()  # idempotent — re-attaches the JVM thread

    DOCS_BY_ID = _ensure_docs_by_id()
    print(f"[startup] Loaded {len(DOCS_BY_ID)} unified study documents.")

    # Fail loudly on a cache built by the old pipeline rather than serving
    # wrong results: without 'lines' there is nothing to retrieve over, and
    # without 'spec_start' the spec pair features cannot be computed.
    if DOCS_BY_ID:
        probe = next(iter(DOCS_BY_ID.values()))
        missing = [k for k in ("lines", "spec_start") if k not in probe]
        if missing:
            # Name the SOURCE cache, not just the derived one. Deleting
            # DOCS_PKL alone just rebuilds it from the same stale source and
            # fails identically.
            raise RuntimeError(
                f"Cached documents are missing {missing} — this cache predates "
                f"line-level retrieval.\n"
                f"  source cache : {CACHE_PATH}  (pylucene_main.DATABASE_NAME "
                f"= '{plm.DATABASE_NAME}')\n"
                f"  derived cache: {DOCS_PKL}\n"
                f"Point DATABASE_NAME at the pickle main1.ipynb wrote "
                f"(chess_docs_cache_<db>_lines.pkl), then delete the derived "
                f"cache and the index at '{INDEX_DIR}'."
            )
        n_lines = sum(len(d["lines"]) for d in DOCS_BY_ID.values())
        print(f"[startup] {n_lines} lines across {len(DOCS_BY_ID)} studies "
              f"({n_lines / max(1, len(DOCS_BY_ID)):.1f} per study).")

    # Checks that every study carries what the model reads, so a cache the
    # model was not trained on fails here rather than in the first request.
    ABML = AbmlRanker(DOCS_BY_ID, MODEL_PATH)
    print(f"[startup] ABML model ready: {ABML.describe()}.")
    ABML0 = AbmlRanker(DOCS_BY_ID, MODEL_PATH_0)
    print(f"[startup] ABML state-0 model ready: {ABML0.describe()}.")

    if REBUILD_INDEX or not _index_exists(INDEX_DIR):
        print(f"[startup] Building Lucene index at '{INDEX_DIR}' ...")
        n = build_index(list(DOCS_BY_ID.values()), INDEX_DIR)
        print(f"[startup] Indexed {n} line documents.")
    else:
        print(f"[startup] Reusing existing index at '{INDEX_DIR}'.")

    SEARCHER = open_searcher(INDEX_DIR)
    print("[startup] Searcher ready.")

    RAZLICICA = razlicica.odtis(Path(__file__).parent, MODEL_PATH.parent,
                                Path(INDEX_DIR), DOCS_PKL)
    print(f"[startup] Version {RAZLICICA['razlicica']} "
          f"(fingerprinted in {RAZLICICA['sekund']} s).")


def _index_exists(path: str) -> bool:
    p = Path(path)
    return p.is_dir() and any(p.iterdir())


# ── Helpers for the live re-ranking ───────────────────────────────────────────
def _normalize(weights: dict[str, float]) -> dict[str, float]:
    total = sum(max(0.0, float(v)) for v in weights.values())
    if total <= 0:
        n = max(1, len(weights))
        return {k: 1.0 / n for k in weights}
    return {k: max(0.0, float(v)) / total for k, v in weights.items()}


def _attach_thread() -> None:
    """Each FastAPI worker thread has to attach to the JVM before touching it."""
    plm.init_vm()


ROLE_LABEL = {
    "main":        "main line",
    "alternative": "alternative defence",
    "dual":        "dual (second solving move)",
    "try_refuted": "refuted try",
}

TRANSFORM_LABEL = {
    "id":   "same orientation",
    "lr":   "mirrored left-right",
    "bw":   "colours swapped",
    "lrbw": "mirrored left-right, colours swapped",
}


# ════════════════════════════════════════════════════════════════════════════
# The query in other orientations — zrcaljenje_poizvedbe.md
# ════════════════════════════════════════════════════════════════════════════
# A position and its left-right mirror are the same chess idea: the pieces do
# the same work, the pawns move the same way, the evaluation is identical. The
# same holds for a position with the colours swapped. The static tokens carry
# absolute squares and the colour of each piece, so retrieval connects neither.
# In HHdb there are 237 left-right pairs and 58 colour-swapped ones, against
# 279 outright duplicates — for a tool that checks originality they matter as
# much as the duplicates do.
#
# Mirroring is therefore not a feature but a change in how the score is
# computed: the QUERY is scored in every orientation and the best one wins.
# The index is untouched — no study is given invented squares.
#
# The orientations are applied to the CACHED TOKENS rather than re-derived from
# a mirrored board, so nothing outside this file changes: no notebook run, no
# rebuilt cache, no second copy of the extractor to drift out of step. That is
# only defensible because it is exact, which is measurable: against tokens
# derived by the extractor from the mirrored study, over 150 random studies,
# the rewrite matched on every one of 21 627 tokens, moves, positions and move
# offsets, for `lr` and for `bw` alike.
#
# ⚠️ What the rewrite CANNOT carry across a colour swap is the ``?`` flags,
# and the reason is worth stating because it is not a limitation of the
# rewrite. They are scoped to the solver: ``?px`` is "the solver captures",
# ``?ox`` "the opponent captures", and only the solver's checks, promotions
# and sacrifices are recorded at all. Under a colour swap the tokens keep
# describing the same PHYSICAL side, which is the reading the spec's
# ``1-0 → 0-1`` gives, and here it is the only reading a rewrite can express.
# Every candidate in HHdb, however, is tokenized with White as the solver —
# there is no `0-1` in the collection — so for a genuine colour-swapped twin
# the two sets of flags describe opposite roles and do not meet. That costs
# `general_jaccard` (weight 0,10) and the handful of ``!S`` tokens inside the
# BM25 line field. Everything else — piece positions, pawn structure, motifs,
# moves, positions — is colour-relabelled exactly and matches.

TRANSFORMS = ("id", "lr", "bw", "lrbw")

_SQUARE_RE = re.compile(r"[a-h][1-8]")
# Grouped squares are written in a fixed order — the motif's targets in `{}`,
# the doubled pawns in `S{a2-a3}` — so after the squares move the group has to
# be put back in the extractor's order, which is by square.
_GROUP_RE = re.compile(r"\{([^}]*)\}")
_FILES = "abcdefgh"

# The colour of a piece is its letter case, and so is the colour of a pawn
# structure token (`Fh5` white, `fh5` black). `x` and `-` are markers, not
# pieces, and are deliberately absent.
_COLOUR_SWAP = str.maketrans("KQRBNPIFLSW" + "kqrbnpiflsw",
                             "kqrbnpiflsw" + "KQRBNPIFLSW")
# `!-` moved, `!x` captured, `!S` sacrificed, `!#` mating piece. A new-attack
# token is `!<attacker>><target>` and has no marker — the `>` tells them apart.
_MARKERS = "-xS#"


def _square_index(name: str) -> int:
    """Square order used by python-chess, and therefore by the extractor."""
    return (int(name[-1]) - 1) * 8 + _FILES.index(name[-2])


def _map_square(name: str, transform: str) -> str:
    """One square under a transform. `lr` remaps the file, `bw` the rank."""
    file_, rank = name
    if "lr" in transform:
        file_ = _FILES[7 - _FILES.index(file_)]
    if "bw" in transform:
        rank = str(9 - int(rank))
    return file_ + rank


def _regroup(token: str, transform: str) -> str:
    """Order the squares inside `{...}` again, keeping whatever separator."""
    def fix(match: re.Match) -> str:
        body = match.group(1)
        sep = "," if "," in body else "-"
        return "{" + sep.join(sorted(body.split(sep), key=_square_index)) + "}"
    return _GROUP_RE.sub(fix, token)


def mirror_token(token: str, transform: str) -> str:
    """
    One token in another orientation: squares remapped, and under a colour
    swap the case of every piece letter flipped.

    The walk is structure-aware rather than a blunt substitution, because the
    vocabulary reuses letters as markers: the `S` of `!SQ` is "sacrificed" and
    the `x` of `!xN` is "captured", neither is a piece, while the `S` of
    `S{a2-a3}` IS a colour. Motif names (`PIN:`, `FORK:`) are left alone for
    the same reason, and a `?` flag carries neither square nor colour and is
    returned untouched.
    """
    if token.startswith("?"):
        return token

    head, sep, body = token.partition(":")
    head = head + sep if sep else ""
    if not sep:
        body = token

    keep = 0
    if body.startswith("!"):
        keep = 2 if (len(body) > 1 and body[1] in _MARKERS and ">" not in body) else 1
    prefix, body = body[:keep], body[keep:]

    # `!S` is the one marker whose payload is NOT a colour: the extractor
    # upper-cases the sacrificed piece (`!SP` for either side), so swapping its
    # case would invent a token no study has.
    swap = "bw" in transform and prefix != "!S"
    out, i = [], 0
    while i < len(body):
        square = _SQUARE_RE.match(body, i)
        if square:
            out.append(_map_square(square.group(0), transform))
            i += 2
        else:
            out.append(body[i].translate(_COLOUR_SWAP) if swap else body[i])
            i += 1
    return _regroup(head + prefix + "".join(out), transform)


def mirror_uci(move: str, transform: str) -> str:
    """`b2b4` → `g2g4`. The promoted piece type does not change with a mirror."""
    return _SQUARE_RE.sub(lambda m: _map_square(m.group(0), transform),
                          move[:4]) + move[4:]


def mirror_position_key(key: str, transform: str) -> str:
    """
    One entry of ``spec['positions']`` — a board FEN plus the side to move,
    e.g. ``r7/2PB4/… w``. Mirroring these is what makes a MIRRORED
    transposition (spec E1) detectable, and E1 is the most selective pair
    feature measured so far: no false positives across the 54 labelled pairs.
    """
    board, _, turn = key.partition(" ")
    ranks = [
        "".join("." * int(c) if c.isdigit() else c for c in rank)
        for rank in board.split("/")
    ]
    if "lr" in transform:
        ranks = [rank[::-1] for rank in ranks]
    if "bw" in transform:
        # A colour swap is a vertical flip AND a change of colour, and the side
        # to move changes with it.
        ranks = [rank.translate(_COLOUR_SWAP) for rank in reversed(ranks)]
        turn = "b" if turn == "w" else "w"

    out = []
    for rank in ranks:
        packed, empty = [], 0
        for square in rank:
            if square == ".":
                empty += 1
                continue
            if empty:
                packed.append(str(empty))
                empty = 0
            packed.append(square)
        if empty:
            packed.append(str(empty))
        out.append("".join(packed))
    return "/".join(out) + " " + turn


def mirror_move_token_l2(token: str, transform: str) -> str:
    """
    One ``move_tokens_L2`` entry (spec E2): the destination written as a file
    and rank offset from the enemy king, e.g. ``Tx+|-3,2``. A left-right mirror
    changes the sign of the file offset, a colour swap that of the rank offset.

    L0 and L1 name only the piece TYPE, which no orientation changes.
    """
    head, sep, offsets = token.partition("|")
    if not sep:
        raise ValueError(f"move_tokens_L2 entry without an offset: {token!r}")
    file_off, _, rank_off = offsets.partition(",")
    if "lr" in transform:
        file_off = str(-int(file_off))
    if "bw" in transform:
        rank_off = str(-int(rank_off))
    return f"{head}|{file_off},{rank_off}"


_SIDE_SWAP = {"beli": "črni", "črni": "beli"}


def _mirror_line(line: dict, transform: str) -> dict:
    """
    The query line with every square-bearing or colour-bearing value moved.

    ``aesth`` is carried through untouched and that is not an omission: sparsity
    counts neighbours, P3 sums Chebyshev distances and T9 names a promotion
    piece type. Relabelling files, ranks or colours moves none of them.
    """
    spec = line["spec"]
    return {
        **line,
        "uci_moves":        [mirror_uci(u, transform) for u in line["uci_moves"]],
        "dynamic_general":  [mirror_token(t, transform) for t in line["dynamic_general"]],
        "dynamic_solution": [mirror_token(t, transform) for t in line["dynamic_solution"]],
        "dynamic_tactics":  [mirror_token(t, transform) for t in line["dynamic_tactics"]],
        "spec": {
            **spec,
            "positions":      [mirror_position_key(p, transform) for p in spec["positions"]],
            "move_tokens_L2": [mirror_move_token_l2(t, transform) for t in spec["move_tokens_L2"]],
            # The only value in `spec` that names a colour rather than a role;
            # `battery_side` is "napadalec"/"branilec" and survives untouched.
            "stalemate_offer_side": (_SIDE_SWAP.get(spec["stalemate_offer_side"],
                                                    spec["stalemate_offer_side"])
                                     if "bw" in transform else spec["stalemate_offer_side"]),
        },
    }


def query_variants(doc: dict, line: dict) -> list[tuple[str, dict, dict]]:
    """
    The query as (transform, doc, line) in every orientation worth scoring,
    `id` first so it wins a tie.

    ``spec_start`` is shared by every orientation, being invariant under both
    mirrors: material, piece sets, the king's distance to the pawn and its rank
    from its own side all survive a relabelling of files, of ranks and of
    colours. Measured over 60 studies, no value of `spec_start` moved.

    🔴 A study that still has castling rights is not mirrored left-right.
    Castling is not left-right symmetric — the king stands on `e1`, which
    mirrors to `d1`, where castling is impossible — so the mirrored position
    would claim moves it does not have. 740 of 93 839 studies (0,8 %). A colour
    swap needs no such exception: `e1` maps to `e8` and the structure holds.
    """
    castles = doc["metadata"]["fen_start"].split()[2] != "-"
    variants = [("id", doc, line)]
    for transform in TRANSFORMS[1:]:
        if castles and "lr" in transform:
            continue
        variants.append((
            transform,
            {**doc, "static": {
                "static_positions": [mirror_token(t, transform)
                                     for t in doc["static"]["static_positions"]],
                "static_pawns":     [mirror_token(t, transform)
                                     for t in doc["static"]["static_pawns"]],
            }},
            _mirror_line(line, transform),
        ))
    return variants


# ════════════════════════════════════════════════════════════════════════════
# How a line ends — filter_izid_linije.md
# ════════════════════════════════════════════════════════════════════════════
# A candidate whose line ends badly for its OWN solver shows a failure; a query
# study shows a success. Query 61950 (Result "1-0") displayed twelve lines, of
# which five were refuted tries where Black escapes — the expert rejected all
# five. Structurally they cannot be similar, however alike the positions are.
#
# No engine, no tree, no look-ahead beyond the half-move that was actually
# played. Deliberate: the tool checks originality, so what the collection
# *records* about a study is authoritative, not what an engine would compute —
# some published solutions are wrong and say so.

# A line's role and its last-move parity are two views of the same thing; they
# agree on 95–96 % of lines. `dual` has no role expectation and is judged by
# parity alone. A role outside this table is a pipeline error, not a case to
# guess at, so the KeyError is the intended behaviour.
_ROLE_OUTCOME = {
    "main":        "solver_favourable",
    "alternative": "solver_favourable",
    "try_refuted": "defender_favourable",
}

# A line ending in one of these is a line whose own solver does not succeed.
# `draw` is NOT here: at a drawing query it is the target outcome, and at a
# winning query it still is not a sign that the candidate's idea failed.
FILTERED_OUTCOMES = ("defender_favourable", "solver_loses")


def line_last_mover(line: dict, solver_is_white: bool) -> Optional[str]:
    """
    Which side played the LAST move of this line: "solver" or "defender".

    Read from the parity of the move count against the line's own starting
    position, not by replaying the moves: a variation begins mid-game, so the
    side to move at its start is whatever ``fen_start`` says. Returns None for
    an empty line, which has no last mover.
    """
    n = len(line.get("uci_moves") or [])
    if n == 0:
        return None
    white_to_move_at_start = line["fen_start"].split()[1] == "w"
    white_to_move_now = white_to_move_at_start == (n % 2 == 0)
    last_mover_is_white = not white_to_move_now
    return "solver" if last_mover_is_white == solver_is_white else "defender"


def line_outcome(line: dict, solver_is_white: bool) -> tuple[str, Optional[str]]:
    """
    How this line ends for its own solver, as (outcome, last_mover).

    Two independent signs, in order of authority:

      1. The final position, where it decides on its own. Mate is decided by
         who delivered it — the mated side is the one to move, i.e. not the
         last mover — and stalemate is a draw whoever moved last.
      2. Otherwise the parity of the last move, confirmed by the line's role.
         On 8000 HHdb main lines with an undecided end, the solver plays last
         in 99.1 % of "1-0" studies and 97.8 % of "1/2-1/2" ones, so the study
         result does not enter the rule. (Measuring parity WITHOUT splitting by
         kind of ending gives a useless 60:40 at draws — that is stalemates,
         where the ratio is inverted, mixed in with undecided endings.)

    Parity and role disagree on a few percent of lines. Those return "unknown"
    and are never filtered: better unknown than guessed.
    """
    last_mover = line_last_mover(line, solver_is_white)
    if last_mover is None:
        return "unknown", None

    end = line["spec"]["final_outcome_type"]
    if end == "mat":
        return ("solver_wins" if last_mover == "solver" else "solver_loses"), last_mover
    if end == "pat":
        return "draw", last_mover

    by_parity = "solver_favourable" if last_mover == "solver" else "defender_favourable"
    if line["role"] == "dual":
        return by_parity, last_mover
    by_role = _ROLE_OUTCOME[line["role"]]
    return (by_parity if by_parity == by_role else "unknown"), last_mover


def _select_displayed(rows: list[dict], top_k: int) -> list[dict]:
    """
    The rows the grid shows: one line per study, in score order, minus the
    lines whose own solver fails.

    The ORDER of the two steps is the point. Filtering runs before the
    per-study de-duplication, so a study whose best-scoring line is a refuted
    try is still represented by its next line instead of disappearing from the
    display along with that line.
    """
    chosen: list[dict] = []
    seen: set[str] = set()
    for row in rows:                       # already in ranking order (blend or ABML)
        if row["filtered"] or row["study_id"] in seen:
            continue
        seen.add(row["study_id"])
        chosen.append(row)
        if len(chosen) == top_k:
            return chosen

    # Guard: the display is never shorter than requested, even when the filter
    # removes too much. These rows keep filtered=True, so the export still
    # records that the filter had rejected them.
    for row in rows:
        if not row["filtered"] or row["study_id"] in seen:
            continue
        seen.add(row["study_id"])
        chosen.append(row)
        if len(chosen) == top_k:
            break
    return chosen


def _build_reasons(
    *,
    scored: dict,
    q_line: dict,
    c_line: dict,
    spec: dict,
    outcome: str,
    filtered: bool,
    transform: str,
) -> list[dict]:
    """
    Turn the measures + spec features into human-readable "reasons" chips,
    sorted by weighted contribution to the final score.

    A measure that G1 switched off for this pair gets a chip saying so rather
    than a number: showing "0%" would imply it was measured and disagreed,
    when in fact it had nothing to compare.
    """
    metric_labels = {
        "bm25_pct":        "BM25 token overlap",
        "tactic_jaccard":  "shared tactical motifs",
        "move_edit_sim":   "move sequence similarity",
        "general_jaccard": "shared dynamic flags",
    }
    # Off leaves no trace: no bar, no chip, nothing in the export. A measure
    # that did not run must not look like one that ran and scored badly.
    if scored["aesthetic_parts"] is not None:
        metric_labels["aesthetic_sim"] = "aesthetic principles agree"

    chips: list[dict] = []
    for key, label in metric_labels.items():
        val = scored[key]                       # already 0..100, or None
        if val is None:
            chips.append({
                "label":        f"{label} — not applicable to this pair",
                "feature":      key,
                "value_pct":    None,
                "contribution": 0.0,
                "kind":         "inactive",
            })
            continue
        contribution = scored["weights_effective"].get(key, 0.0) * (val / 100.0)
        chips.append({
            "label":        label,
            "feature":      key,
            "value_pct":    round(val, 1),
            "contribution": round(contribution, 4),
            "kind":         "metric",
        })

    # Which line of the candidate this row is about, and whether it happens.
    role = c_line.get("role")
    chips.append({
        "label":        f"best match is its {ROLE_LABEL.get(role, role)}",
        "feature":      "candidate_line_role",
        "value_pct":    None,
        "contribution": 0.0,
        # A refuted try is a legitimate line to compare against, but the expert
        # has to know it is a line that does not actually happen (spec G9).
        "kind":         "warn" if role == "try_refuted" else "line",
    })

    # How the line ends for its own solver. Only a row the filter rejected and
    # the top-up guard put back on screen can carry a filtered outcome, so the
    # chip is what tells the expert that is what happened.
    chips.append({
        "label":        f"line outcome: {outcome}",
        "feature":      "line_outcome",
        "value_pct":    None,
        "contribution": 0.0,
        "kind":         "warn" if filtered else "line",
    })

    # Which orientation of the query this row was scored in. Without it the
    # expert sees a position that does not look alike at first glance and
    # reads it as a failure of the system (zrcaljenje_poizvedbe.md §5).
    if transform != "id":
        chips.append({
            "label":        TRANSFORM_LABEL[transform],
            "feature":      "match_transform",
            "value_pct":    None,
            "contribution": 0.0,
            "kind":         "warn",
        })

    # Concrete shared tactical motifs OF THESE TWO LINES → one chip per kind.
    shared = set(q_line.get("dynamic_tactics") or []) & set(c_line.get("dynamic_tactics") or [])
    if shared:
        kinds: dict[str, int] = {}
        for tok in shared:
            kind = tok.split(":", 1)[0] if ":" in tok else tok
            kinds[kind] = kinds.get(kind, 0) + 1
        kind_label = {
            "PIN":  "shared pin",
            "FORK": "shared fork",
            "SKW":  "shared skewer",
            "DIS":  "shared discovered attack",
        }
        for kind, n in sorted(kinds.items(), key=lambda kv: -kv[1]):
            chips.append({
                "label":        f"{kind_label.get(kind, kind)}{'' if n == 1 else f' ×{n}'}",
                "feature":      f"shared_theme_{kind}",
                "value_pct":    None,
                "contribution": 0.0,  # already counted inside tactic_jaccard
                "kind":         "shared_theme",
            })

    # Which terms the aesthetic number is a mean of. Without this the expert
    # cannot tell three agreeing principles from sparsity speaking alone — the
    # geometry term drops out wherever no long-range piece moves, and the
    # underpromotion term wherever neither line underpromotes.
    if scored["aesthetic_parts"] is not None:
        chips.append({
            "label":        "aesthetic terms: " + ", ".join(
                f"{name} {pct:.0f}%" for name, pct in scored["aesthetic_parts"].items()),
            "feature":      "aesthetic_parts",
            "value_pct":    None,
            "contribution": 0.0,
            "kind":         "spec",
        })

    # Spec chips: informational, not part of the blend, so contribution is 0.
    if spec["transposes"]:
        # E1 — the most selective pair feature measured so far: zero false
        # positives across all 54 labelled pairs.
        chips.append({
            "label":        f"transposition — shares {spec['shared_positions']} position(s)",
            "feature":      "transposes",
            "value_pct":    None,
            "contribution": 0.0,
            "kind":         "spec",
        })
    if spec["align_L0_frac"] >= 0.5:
        chips.append({
            "label":        f"same move pattern over {100 * spec['align_L0_frac']:.0f}% of the shorter line",
            "feature":      "align_L0_frac",
            "value_pct":    round(100 * spec["align_L0_frac"], 1),
            "contribution": 0.0,
            "kind":         "spec",
        })
    for key, text in (
        ("material_match",     "same starting material"),
        ("end_material_match", "same final material"),
        ("both_end_in_mate",   "both end in mate"),
        ("quiet_battery_both", "quiet move sets up a battery in both"),
        ("desperado_both",     "desperado in both"),
        ("stalemate_both",     "stalemate offer in both"),
    ):
        if spec.get(key):
            chips.append({
                "label": text, "feature": key, "value_pct": None,
                "contribution": 0.0, "kind": "spec",
            })

    metric_chips = sorted(
        [c for c in chips if c["kind"] == "metric"], key=lambda c: -c["contribution"]
    )
    other_chips = [c for c in chips if c["kind"] != "metric"]
    return metric_chips + other_chips


# ════════════════════════════════════════════════════════════════════════════
# Ranking by the ABML model — abml_rerank.py, thesis chapter 7
# ════════════════════════════════════════════════════════════════════════════
def _rank_by_abml(query_id: str, rows: list[dict]) -> None:
    """
    Order the pool by the model's score of (query study, candidate study),
    best first, the blend breaking ties — so the line a study is displayed with
    is still its best line by the blend. The score belongs to the study, so it
    is computed once per study and every line of the study carries it. No
    threshold anywhere: the model learned on balanced pairs, a pool is not.
    """
    t0 = time.perf_counter()
    score = {sid: ABML.score(query_id, sid) for sid in {r["study_id"] for r in rows}}
    for row in rows:
        row["abml_score"] = round(score[row["study_id"]], 4)
    rows.sort(key=lambda r: (r["abml_score"], r["combined_pct"]), reverse=True)
    print(f"[abml] {query_id}: {len(score)} studies scored in "
          f"{1000 * (time.perf_counter() - t0):.0f} ms")


def _abml_reasons(query_id: str, cand_id: str, score: float) -> list[dict]:
    """
    The model's score, then the three fired rules that pull hardest — training
    coverage times the distance of the rule's estimate from 0.5 — with the full
    rule as the chip's detail. A pair fires about 18 rules, too many to list.
    """
    fired = ABML.fired_rules(query_id, cand_id)
    pos = ABML.model.pos
    n_similar = sum(r["verjetnosti"][pos] > 0.5 for r in fired)
    chips = [{
        "label":        f"ABML score {score:.2f} — {len(fired)} rules fired, "
                        f"{n_similar} for similar, {len(fired) - n_similar} for different",
        "feature":      "abml_score",
        "value_pct":    None,
        "contribution": 0.0,
        "kind":         "abml",
    }]
    pull = lambda r: r["utez"] * abs(r["verjetnosti"][pos] - 0.5)
    for r in sorted(fired, key=pull, reverse=True)[:3]:
        n_sim, n_diff = r["pokritje"]
        chips.append({
            "label":        f"rule R{r['R']} → {'similar' if r['verjetnosti'][pos] > 0.5 else 'different'}"
                            f" ({n_sim} similar : {n_diff} different learning pairs)",
            "feature":      f"abml_rule_R{r['R']}",
            "detail":       r["besedilo"],
            "value_pct":    None,
            "contribution": 0.0,
            "kind":         "abml",
        })
    return chips


# ── Endpoints ─────────────────────────────────────────────────────────────────
@app.get("/api/health")
def health():
    return {"status": "ok", "n_studies": len(DOCS_BY_ID), "index_dir": INDEX_DIR,
            "razlicica": RAZLICICA}


@app.get("/api/profiles")
def get_profiles():
    """Expose the preset profiles so the UI can offer them as quick presets."""
    return {
        name: {
            "field_boosts": dict(preset["field_boosts"]),
            "weights":      _normalize(preset["weights"]),
        }
        for name, preset in PROFILES.items()
    }


@app.get("/api/studies")
def list_studies(limit: int = 500, offset: int = 0):
    """Paginated list of indexed studies for the picker."""
    items = []
    keys = list(DOCS_BY_ID.keys())[offset: offset + limit]
    for sid in keys:
        d = DOCS_BY_ID[sid]
        meta = d.get("metadata") or {}
        themes = sorted((d.get("aggregated") or {}).get("all_themes_detected", set()) or [])
        items.append({
            "study_id":  sid,
            "event":     meta.get("event"),
            "white":     meta.get("white"),
            "black":     meta.get("black"),
            "result":    meta.get("result"),
            "fen_start": meta.get("fen_start"),
            "n_themes":  len(themes),
            "n_lines":   len(d.get("lines") or []),
        })
    return {"total": len(DOCS_BY_ID), "offset": offset, "limit": limit, "items": items}


def _line_summary(line: dict) -> dict:
    """
    One line as the frontend needs it: enough to label it, play it back, and
    know whether it actually happens.
    """
    return {
        "line_id":         line["line_id"],
        "label":           "MAIN" if line["line_id"] == "main" else line["line_id"].upper(),
        "role":            line["role"],
        "role_label":      ROLE_LABEL.get(line["role"], line["role"]),
        # A variation starts from its own mid-game position, not the study root.
        "fen_start":       line["fen_start"],
        "uci_moves":       list(line.get("uci_moves") or []),
        "solution_length": line.get("solution_length"),
        "variant_depth":   line.get("variant_depth"),
        "branch_ply":      line.get("branch_ply"),
        "parent_id":       line.get("parent_id"),
        "dynamic_tactics": list(line.get("dynamic_tactics") or []),
        "dynamic_general": list(line.get("dynamic_general") or []),
    }


@app.get("/api/study/{study_id}")
def get_study(study_id: str):
    if study_id not in DOCS_BY_ID:
        raise HTTPException(404, f"Study '{study_id}' not found")
    d = DOCS_BY_ID[study_id]
    meta = d.get("metadata") or {}
    lines = [_line_summary(l) for l in iter_lines(d)]
    main = lines[0]

    return {
        "study_id":      study_id,
        "metadata":      meta,
        "spec_start":    d.get("spec_start"),
        # lines[0] is always the main line; the picker lists them all.
        "lines":         lines,
        "n_lines":       len(lines),
        "main_line_uci": main["uci_moves"],
        "themes":        sorted((d.get("aggregated") or {}).get("all_themes_detected", set()) or []),
        "general_flags": sorted((d.get("aggregated") or {}).get("all_dynamic_general", set()) or []),
    }


@app.post("/api/similar")
def find_similar(req: SimilarRequest):
    if req.query_id not in DOCS_BY_ID:
        raise HTTPException(404, f"Query study '{req.query_id}' not found")

    _attach_thread()
    query_doc = DOCS_BY_ID[req.query_id]
    try:
        q_line = get_line(query_doc, req.query_line)
    except KeyError as e:
        raise HTTPException(404, str(e))
    # The model compares the two studies' MAIN lines, so it can only answer a
    # search with the query's main line.
    if req.rank_by == "abml" and q_line["line_id"] != "main":
        raise HTTPException(400, "The ABML model compares the studies' main lines — "
                                 "search with the query's main line to rank by it.")

    # Resolve weights & field boosts: profile override or user-supplied values.
    if req.profile and req.profile in PROFILES:
        preset = PROFILES[req.profile]
        weights_norm = _normalize(preset["weights"])
        field_boosts = dict(preset["field_boosts"])
    else:
        # A weight of None is the off switch: the key never reaches the blend,
        # so `score_line_pair` does not compute that measure at all. Dropping
        # it here rather than downstream keeps one meaning for the dict —
        # every key in it is a measure that runs.
        weights_norm = _normalize({k: v for k, v in req.weights.model_dump().items()
                                   if v is not None})
        field_boosts = req.field_boosts.model_dump()

    # ── The query in every orientation ──────────────────────────────────────
    # Each orientation retrieves and scores in full; see `query_variants`.
    variants = query_variants(query_doc, q_line)

    # Apply field boosts to the module-level dict that build_boosted_query reads.
    # (We mutate-and-restore so concurrent requests don't trip over each other.)
    saved_boosts = dict(FIELD_BOOSTS)
    try:
        FIELD_BOOSTS.clear()
        FIELD_BOOSTS.update(field_boosts)
        # ONE normalization reference for all orientations. The self-score is
        # what "100 %" means for this query, and only the unmirrored query is
        # in the index — a mirrored query has no self-score to measure, and
        # falling back to its best hit would silently rescale that orientation
        # to ~100 % and make it win every comparison.
        self_max = self_bm25_score(SEARCHER, query_doc, q_line) or 1.0
        hits_by_transform = {
            transform: query_index_raw(SEARCHER, v_doc, v_line,
                                       top_k=req.candidate_pool,
                                       main_only=req.main_lines_only)
            for transform, v_doc, v_line in variants
        }
    finally:
        FIELD_BOOSTS.clear()
        FIELD_BOOSTS.update(saved_boosts)

    # ── M: how close the pool's best BM25 gets to the query itself ──────────
    # Taken straight from retrieval, over every (line, orientation) hit, so it
    # is known before anything is scored or marked and does not move when the
    # weights do. max(row["bm25_pct"]) is NOT this number: a row reports the
    # orientation that won on combined_pct, and the weights pick that winner.
    #
    # Not clamped to 100 the way `bm25_pct` is: a mirrored orientation can
    # match a candidate better than the unmirrored query matches itself, and
    # that is worth seeing rather than flattening.
    pool_best = max(
        ((hit["score"], transform, hit["doc_key"])
         for transform, hits in hits_by_transform.items()
         for hit in hits
         if hit["study_id"] != req.query_id
         and not hit["study_id"].startswith("nunn_")),
        default=None,
    )
    if pool_best is None:
        raise HTTPException(
            500, f"Retrieval returned nothing but '{req.query_id}' itself — "
                 f"the index at '{INDEX_DIR}' is not usable for this query."
        )
    bm25_best_score, bm25_best_transform, bm25_best_line = pool_best

    # ── Best orientation per candidate line ─────────────────────────────────
    # Each orientation retrieves its own pool, so a line can appear in some and
    # not others; `combined_pct_by_transform` records only the orientations
    # that actually reached the pool. Scores are never summed — the orientation
    # with the highest combined score wins, `id` first on a tie because
    # `query_variants` yields it first and the comparison is strict.
    winners: dict[str, dict] = {}
    by_transform: dict[str, dict[str, float]] = {}
    n_hits = 0
    for transform, v_doc, v_line in variants:
        for hit in hits_by_transform[transform]:
            n_hits += 1
            cid = hit["study_id"]
            if cid == req.query_id or cid.startswith("nunn_"):
                continue
            cand_doc = DOCS_BY_ID.get(cid)
            if cand_doc is None:
                continue
            c_line = get_line(cand_doc, hit["line_id"])
            scored = score_line_pair(v_line, c_line, hit["score"], self_max, weights_norm)

            key = hit["doc_key"]
            by_transform.setdefault(key, {})[transform] = round(scored["combined_pct"], 2)
            prev = winners.get(key)
            if prev is None or scored["combined_pct"] > prev["scored"]["combined_pct"]:
                winners[key] = {"hit": hit, "transform": transform, "scored": scored,
                                "c_line": c_line, "cand_doc": cand_doc,
                                "q_line": v_line, "q_start": v_doc["spec_start"]}

    # One row per candidate LINE. A study appears once per line that matched,
    # so study_3's main line and study_3's var1 are two separate results.
    #
    # This is a deliberate departure from spec G7 ("ocena(študija) = max po
    # njenih linijah"). G7 keeps the answer at study level and shows only the
    # winning line; but if two lines of one study are both similar to the
    # query, that is information the expert wants to see and mark separately —
    # and the export format is keyed on (candidate_id, candidate_line), which
    # only means something if a line is individually markable. The study-level
    # maximum is not lost: the row that achieved it carries study_best=True, so
    # G7's number is still recoverable from this output.
    rows: list[dict] = []
    lines_per_study: dict[str, int] = {}
    for key, win in winners.items():
        hit, c_line, cand_doc = win["hit"], win["c_line"], win["cand_doc"]
        cid = hit["study_id"]
        scored = win["scored"]

        # The spec features and the reason chips describe the pair as it was
        # actually scored, so they read the WINNING orientation's query line —
        # computed once, here, rather than for every orientation, because they
        # are the expensive part and only the winner is ever shown.
        spec = spec_pair_features(win["q_line"], c_line, win["q_start"],
                                  cand_doc.get("spec_start"))
        lines_per_study[cid] = lines_per_study.get(cid, 0) + 1

        # How this line ends for ITS OWN solver — the candidate's, not the
        # query's. `spec_start['solver']` is the collection's stipulation side
        # (White unless Result is "0-1"), which is not the same as the side to
        # move at the start: study_65927 is "black to move, white draws".
        solver_is_white = cand_doc["spec_start"]["solver"] == "beli"
        outcome, last_mover = line_outcome(c_line, solver_is_white)
        filtered = outcome in FILTERED_OUTCOMES

        cand_meta = cand_doc.get("metadata") or {}
        row = {
            # A result is identified by (study, line), not by study alone.
            "line_key":            hit["doc_key"],          # "study_555#var3"
            "study_id":            cid,
            "candidate_line":      hit["line_id"],
            "candidate_line_role": hit["line_role"],
            # The LINE's own starting position — a variation begins mid-game,
            # so the study root would not replay it.
            "fen_start":           hit["fen_start"],
            "study_fen_start":     cand_meta.get("fen_start"),
            "event":               cand_meta.get("event"),
            "white":               cand_meta.get("white"),
            "black":               cand_meta.get("black"),
            "result":              cand_meta.get("result"),
            "bm25_score":          scored["bm25_score"],
            "bm25_pct":            round(scored["bm25_pct"], 2),
            "tactic_jaccard":      None if scored["tactic_jaccard"] is None else round(scored["tactic_jaccard"], 2),
            "move_edit_sim":       None if scored["move_edit_sim"] is None else round(scored["move_edit_sim"], 2),
            "general_jaccard":     None if scored["general_jaccard"] is None else round(scored["general_jaccard"], 2),
            "aesthetic_sim":       None if scored["aesthetic_sim"] is None else round(scored["aesthetic_sim"], 2),
            "aesthetic_parts":     scored["aesthetic_parts"],
            "combined_pct":        round(scored["combined_pct"], 2),
            # The ABML model's score of the two studies; None unless the pool
            # is ranked by it (`_rank_by_abml`).
            "abml_score":          None,
            "active_measures":     scored["active_measures"],
            "weights_effective":   scored["weights_effective"],
            # Which orientation of the query this row was scored in, and what
            # every orientation scored. Kept apart so the left-right and the
            # colour mapping can be measured separately even though they
            # arrive together.
            "match_transform":           win["transform"],
            "combined_pct_by_transform": by_transform[key],
            # How the line ends for its own solver, and whether that keeps it
            # off the screen. Recorded on every row, displayed or not.
            "line_last_mover":      last_mover,
            "line_ends_favourably": None if last_mover is None else last_mover == "solver",
            "line_outcome":         outcome,
            "filtered":             filtered,
            "filter_reason":        outcome if filtered else None,
            "line_uci":            list(c_line.get("uci_moves") or []),
            "spec":                spec,
            "reasons":             _build_reasons(scored=scored, q_line=win["q_line"],
                                                  c_line=c_line, spec=spec,
                                                  outcome=outcome, filtered=filtered,
                                                  transform=win["transform"]),
        }
        rows.append(row)

    if req.rank_by == "abml":
        _rank_by_abml(req.query_id, rows)
    else:
        rows.sort(key=lambda r: r["combined_pct"], reverse=True)

    # Annotate each study's best row (spec G7's study-level score) and how many
    # of its lines scored, so the UI can say "2 of study_3's lines matched".
    # This stays the maximum over the WHOLE pool: it is the study's score, and
    # the display filter must not silently redefine it.
    seen_best: set[str] = set()
    for rank, row in enumerate(rows, 1):          # already sorted, so first wins
        sid = row["study_id"]
        row["rank_in_pool"] = rank
        row["study_best"] = sid not in seen_best
        seen_best.add(sid)
        row["lines_from_this_study"] = lines_per_study[sid]

    # ── What gets DISPLAYED: one line per study, the best-scoring one that
    #    does not end badly for its own solver ────────────────────────────────
    # The learning example is still a line — the full pool below keeps every
    # line individually identified and markable. Only the display is filtered
    # and de-duplicated: de-duplicated because a study with seven similar
    # variations would otherwise fill the visible set with a single idea (e.g.
    # 70418 and 69622, same FEN, six variations each), filtered because a line
    # in which the candidate's own solver fails cannot be similar to a query
    # that succeeds, however alike the positions are.
    displayed = _select_displayed(rows, req.top_k)
    for pos, row in enumerate(displayed, 1):
        row["displayed"] = True
        row["display_position"] = pos
        if req.rank_by == "abml":
            row["reasons"] = (_abml_reasons(req.query_id, row["study_id"], row["abml_score"])
                              + row["reasons"])

    # ── The FULL POOL, recorded for the export ──────────────────────────────
    # Re-ranking decides which of the pool is shown, so every mark is an argmax
    # sample of the current weights. Without the pool, changing the weights
    # changes which candidates appear and old numbers cannot be compared to new
    # ones. With it, what was available / what was shown / why stays on record,
    # recall becomes measurable separately from ranking, and runs stay
    # comparable retrospectively.
    #
    # Deliberately omits `reasons` and `spec` (43 features): those are for the
    # rows on screen. Keeping fen_start and line_uci means an undisplayed
    # sibling line can still be shown and marked without another round trip.
    pool = [{
        "rank_in_pool":        r["rank_in_pool"],
        "line_key":            r["line_key"],
        "candidate_id":        r["study_id"],
        "candidate_line":      r["candidate_line"],
        "candidate_line_role": r["candidate_line_role"],
        "fen_start":           r["fen_start"],
        "line_uci":            r["line_uci"],
        "bm25_score":          r["bm25_score"],
        "bm25_pct":            r["bm25_pct"],
        "tactic_jaccard":      r["tactic_jaccard"],
        "move_edit_sim":       r["move_edit_sim"],
        "general_jaccard":     r["general_jaccard"],
        "aesthetic_sim":       r["aesthetic_sim"],
        "aesthetic_parts":     r["aesthetic_parts"],
        "combined_pct":        r["combined_pct"],
        "abml_score":          r["abml_score"],
        "active_measures":     r["active_measures"],
        "study_best":          r["study_best"],
        "lines_from_this_study": r["lines_from_this_study"],
        "match_transform":           r["match_transform"],
        "combined_pct_by_transform": r["combined_pct_by_transform"],
        "line_last_mover":      r["line_last_mover"],
        "line_ends_favourably": r["line_ends_favourably"],
        "line_outcome":         r["line_outcome"],
        "filtered":             r["filtered"],
        "filter_reason":        r["filter_reason"],
        "displayed":           r.get("displayed", False),
        "display_position":    r.get("display_position"),
    } for r in rows]

    enriched = displayed

    return {
        "query_id":        req.query_id,
        "query_line":      req.query_line,
        "query_line_role": q_line["role"],
        "query_fen_start": q_line["fen_start"],
        "query_uci":       list(q_line.get("uci_moves") or []),
        "weights_used":    weights_norm,
        "field_boosts":    field_boosts,
        "candidate_pool":  req.candidate_pool,
        "main_lines_only": req.main_lines_only,
        # What ordered the pool: "combined" (the blend) or "abml" (the model).
        "rank_by":         req.rank_by,
        # Orientations of the query that were actually built. `lr` and `lrbw`
        # are missing when the query still has castling rights.
        "transforms":      [t for t, _, _ in variants],
        "n_candidates":    n_hits,
        "n_scored":        len(rows),
        "n_displayed":     len(enriched),
        "n_studies":       len({r["study_id"] for r in rows}),
        # Lines the outcome filter kept off the screen, out of `n_scored`.
        "n_filtered":      sum(1 for r in rows if r["filtered"]),
        # M: known before anything is marked — the pre-session statistic.
        "bm25_pool_max":           round(100.0 * bm25_best_score / self_max, 2),
        "bm25_pool_max_line":      bm25_best_line,
        "bm25_pool_max_transform": bm25_best_transform,
        # One row per study, best line first — what the grid shows.
        "results":         enriched,
        # Every scored line, displayed or not. The export writes this whole
        # list so a session records what was available, not only what was seen.
        "pool":            pool,
    }


_STUDY_ID_RE = re.compile(r"^study_(\d+)$")


"""def _display_id(study_id: str) -> str:
    m = _STUDY_ID_RE.match(study_id)
    if m:
        return f"study_{int(m.group(1))}"
    if study_id.startswith("nunn_"):
        return study_id          # Nunn ids are already their own display id
    raise HTTPException(400, f"Unexpected study_id format: '{study_id}'")
"""

_STUDY_ID_RE = re.compile(r"^study_(\d+)$")
# Book sets keep their own id as the display id: nunn_<n> (Nunn) and No_<n>
# (Kuznetsov, the n-th game of the book PGN; its Event holds the No<book>_... label).
_BOOK_ID_RE = re.compile(r"^(nunn|No)_\d+$")


def _display_id(study_id: str) -> str:
    m = _STUDY_ID_RE.match(study_id)
    if m:
        return f"study_{int(m.group(1))}"
    if _BOOK_ID_RE.match(study_id):
        return study_id
    raise HTTPException(400, f"Unexpected study_id format: '{study_id}'")


def _to_jsonable(obj: Any) -> Any:
    """Recursively turn sets into sorted lists so a unified doc serializes."""
    if isinstance(obj, dict):
        return {k: _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (set, frozenset)):
        return sorted(_to_jsonable(v) for v in obj)
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    return obj


@app.get("/api/encodings")
def get_encodings(ids: str):
    """
    Full unified-document encodings for a comma-separated list of study ids —
    static features, every line with its own tokens/role/spec, the study-level
    spec_start, aggregated and metadata.

    Used by the default page's export so the saved bundle carries every
    exported study's encoding. Keyed by the canonical ``study_<n>`` id; each
    entry also carries its 1-based ``display_id``.
    """
    wanted = [s for s in (ids or "").split(",") if s]
    if not wanted:
        raise HTTPException(400, "Query param 'ids' must list at least one study id.")
    out: dict[str, dict] = {}
    for sid in wanted:
        if sid not in DOCS_BY_ID:
            raise HTTPException(404, f"Study '{sid}' not found")
        doc = _to_jsonable(DOCS_BY_ID[sid])
        doc["display_id"] = _display_id(sid)
        out[sid] = doc
    return {"encodings": out}


# ── Per-study scalar metrics for the analysis table ───────────────────────────
# Computed here rather than imported from study_metrics, whose move_count /
# variation_count / theme_kinds read the doc['main_line'] and doc['variations']
# keys that the line-based document no longer has.

_FEN_PIECE_RE = re.compile(r"[a-zA-Z]")


def study_metrics_for(doc: dict) -> dict:
    """Move count (main line, plies), starting material, line count, motifs."""
    lines = iter_lines(doc)
    board_part = doc["metadata"]["fen_start"].split()[0]
    return {
        "move_count":      lines[0]["solution_length"],
        "material_count":  len(_FEN_PIECE_RE.findall(board_part)),
        # Counts variations only, so the main line is excluded — the same
        # meaning the old variation_count() had.
        "variation_count": len(lines) - 1,
        "themes":          sorted({t.split(":", 1)[0] if ":" in t else t
                                   for l in lines
                                   for t in (l.get("dynamic_tactics") or [])}),
    }


@app.get("/api/analysis")
def list_analysis():
    """
    Per-study scalar metrics for the analysis table. Returns every indexed
    study in one shot — the table filters and sorts client-side.
    """
    items = []
    for sid, doc in DOCS_BY_ID.items():
        m = study_metrics_for(doc)
        items.append({
            "study_id":        sid,
            "display_id":      _display_id(sid),
            "move_count":      m["move_count"],
            "material_count":  m["material_count"],
            "variation_count": m["variation_count"],
            "themes":          m["themes"],
        })
    all_themes = sorted({t for it in items for t in it["themes"]})
    return {"total": len(items), "themes": all_themes, "items": items}


# ── The locked test set — zaklenjena.py ─────────────────────────────────────────
class OznakaRequest(BaseModel):
    poizvedba: int
    kandidat: int
    linija: str
    oznaka: str


def _zak(fn, *args):
    """Run a zaklenjena.py step; an unmet precondition is a 409, not a 500."""
    try:
        return fn(*args)
    except zak.NapakaZaklenjene as e:
        raise HTTPException(409, str(e))


@app.post("/api/zaklenjena/zamrzni")
def zaklenjena_zamrzni():
    """
    Freeze, once, the 12 candidates per block-1 query that a development
    session would have shown: the query's main line, the default blend, ABML
    off, one line per study, the outcome filter on.
    """
    shown = {}
    for q in zak.BLOK_1:
        resp = find_similar(SimilarRequest(query_id=zak.study_id(q), top_k=zak.N_KANDIDATOV))
        if resp["rank_by"] != "combined" or resp["query_line"] != "main":
            raise HTTPException(500, f"query {q}: not the development-session settings")
        shown[q] = resp["results"]
    return {"razlicica": RAZLICICA["razlicica"],
            "seznam": _zak(zak.zamrzni, shown, RAZLICICA["razlicica"])}


@app.get("/api/zaklenjena")
def zaklenjena_stanje():
    _zak(zak.seznam)                     # the list must be frozen before labelling
    st = _zak(zak.stanje)
    return {"razlicica": RAZLICICA["razlicica"], "poizvedbe": st,
            "z_obema_razredoma": zak.z_obema_razredoma(st)}


@app.get("/api/zaklenjena/poizvedba/{n}")
def zaklenjena_poizvedba(n: int):
    """One block-1 query and its frozen candidates, shuffled, with no scores."""
    rows = [r for r in _zak(zak.seznam) if r["poizvedba"] == n]
    if not rows:
        raise HTTPException(404, f"{n} is not a block-1 query")
    first = zak.prve_oznake(zak.dnevnik())
    q_doc = DOCS_BY_ID[zak.study_id(n)]
    kandidati = []
    for r in rows:
        doc = DOCS_BY_ID[zak.study_id(r["kandidat"])]
        line = get_line(doc, r["linija"])
        label = first.get((n, r["kandidat"], r["linija"]))
        kandidati.append({"kandidat": r["kandidat"], "linija": r["linija"],
                          "dogodek": doc["metadata"].get("event", ""),
                          "fen_start": line["fen_start"],
                          "uci": list(line.get("uci_moves") or []),
                          "oznaka": label["oznaka"] if label else None})
    random.SystemRandom().shuffle(kandidati)
    return {"poizvedba": n, "vrstni_red": rows[0]["vrstni_red"],
            "dogodek": q_doc["metadata"].get("event", ""),
            "fen_start": q_doc["metadata"]["fen_start"],
            "uci": list(q_doc["lines"][0]["uci_moves"]),
            "kandidati": kandidati}


@app.post("/api/zaklenjena/oznaka")
def zaklenjena_oznaka(req: OznakaRequest):
    first = _zak(zak.zapisi_oznako, req.poizvedba, req.kandidat, req.linija,
                 req.oznaka, RAZLICICA["razlicica"])
    return {"oznaka": first["oznaka"], "cas": first["cas"]}


@app.get("/api/zaklenjena/izvoz")
def zaklenjena_izvoz():
    text = _zak(zak.izvoz, ABML.score, ABML0.score, RAZLICICA["razlicica"])
    name = f"zaklenjena_blok1_{RAZLICICA['razlicica']}.csv"
    return Response(text, media_type="text/csv; charset=utf-8",
                    headers={"Content-Disposition": f'attachment; filename="{name}"'})


# ── Static frontend ───────────────────────────────────────────────────────────
# Mounted last so /api/* routes win.
_STATIC_DIR = Path(__file__).parent / "static"


@app.get("/testing")
def testing_page():
    """
    Serve the single-page app in 'testing' mode (the original behavior).
    The default page is served by the static mount at '/'. The frontend
    reads the mode from ``location.pathname``. Registered before the mount
    so it isn't shadowed by the catch-all static handler.
    """
    index = _STATIC_DIR / "index.html"
    if not index.is_file():
        raise HTTPException(404, "index.html not found")
    return FileResponse(str(index))


@app.get("/zaklenjena")
def zaklenjena_page():
    """The blind labelling page of the locked test set."""
    page = _STATIC_DIR / "zaklenjena.html"
    if not page.is_file():
        raise HTTPException(404, "zaklenjena.html not found")
    return FileResponse(str(page))


@app.get("/analysis")
def analysis_page():
    """
    Serve the study-analysis table page. Registered before the static mount
    so it isn't shadowed by the catch-all static handler.
    """
    page = _STATIC_DIR / "analysis.html"
    if not page.is_file():
        raise HTTPException(404, "analysis.html not found")
    return FileResponse(str(page))


if _STATIC_DIR.is_dir():
    app.mount("/", StaticFiles(directory=str(_STATIC_DIR), html=True), name="static")
