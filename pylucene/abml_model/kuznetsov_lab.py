"""kuznetsov_lab.py — helper functions for the Kuznetsov notebooks (01–03).

Everything here reads Jernej's exported files; nothing is reconstructed from memory.
Pickles are loaded with a builtins-only unpickler: no code from the pickle is executed,
and an unexpected class stops the load with its name.
"""
from __future__ import annotations

import csv
import hashlib
import io
import math
import pickle
import re
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field

import numpy as np

# ---------------------------------------------------------------- files

def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class _BuiltinsOnly(pickle.Unpickler):
    ALLOWED = {("builtins", n) for n in ("set", "frozenset", "dict", "list", "tuple",
                                          "str", "int", "float", "bool", "bytes", "complex")}
    ALLOWED |= {("collections", "OrderedDict"), ("collections", "defaultdict"),
                ("collections", "Counter")}

    def find_class(self, module, name):
        if (module, name) in self.ALLOWED:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(
            f"pickle references {module}.{name}; not loaded (send this name to the analyst)")


def safe_load_pickle(path: str):
    with open(path, "rb") as f:
        return _BuiltinsOnly(f).load()


# ---------------------------------------------------------------- Kuznetsov inputs

SLOTS = (("zgoraj", "Main", "Dodatno main"), ("levo", "*", "Dodatno *"), ("desno", "**", "Dodatno **"))


def _ids(cell: str) -> list[int]:
    return [int(x) for x in re.split(r"[,\s]+", cell or "") if x.strip()]


def read_kuznetsov_csv(path: str) -> dict:
    """{no: {mesto: {"id": int|None, "label": str, "dodatno": [int]}}}; transcripts have id None."""
    out = {}
    with open(path, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            no = int(row["No"])
            out[no] = {}
            for mesto, col, col_dod in SLOTS:
                raw = row[col].strip()
                if raw == "0":
                    raise ValueError(
                        f"kuznetsov.csv No{no} {mesto}: ID 0 — to je stara različica (13. 10.). "
                        "Uporabi kuznetsov.csv iz Plan_1.zip (14. 10.), kjer so prepisi označeni "
                        "kot Zgoraj4, Zgoraj17, Desno36.")
                sid = int(raw) if raw.isdigit() else None
                out[no][mesto] = {"id": sid if sid else None, "label": raw,
                                  "dodatno": _ids(row[col_dod]), "komentar": row.get("Komentar", "")}
    assert len(out) == 150, f"kuznetsov.csv: expected 150 rows, got {len(out)}"
    return out


def read_dvojniki(path: str, meja: int = 2) -> dict:
    """{(no, mesto): set(duplicate display IDs)} under the meeting rule min(prvi_q, prvi_c) <= meja."""
    out = defaultdict(set)
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    need = {"no", "mesto", "id", "dvojnik_id", "prvi_q", "prvi_c"}
    assert need <= set(rows[0]), f"kuznetsov_dvojniki.csv lacks {need - set(rows[0])}"
    for r in rows:
        if min(int(r["prvi_q"]), int(r["prvi_c"])) <= meja:
            out[(int(r["no"]), r["mesto"])].add(int(r["dvojnik_id"]))
    return out


def read_pgn_mainlines(path: str) -> dict:
    """{event: {"fen": str, "uci": [str], "result": str}} — every main line is replayed."""
    import chess.pgn
    out = {}
    with open(path, encoding="utf-8") as f:
        while (g := chess.pgn.read_game(f)) is not None:
            assert not g.errors, f"{g.headers.get('Event')}: {g.errors}"
            board = g.board()
            uci = []
            for m in g.mainline_moves():
                assert board.is_legal(m)
                uci.append(m.uci())
                board.push(m)
            out[g.headers["Event"]] = {"fen": g.headers["FEN"], "uci": uci,
                                       "result": g.headers.get("Result", "*"),
                                       "white": g.headers.get("White", ""),
                                       "date": g.headers.get("Date", "")}
    return out


def event_name(k: dict, no: int, mesto: str) -> str:
    main = k[no]["zgoraj"]["label"]
    if mesto == "zgoraj":
        return f"No{no}_{main}"
    return f"No{no}_{main}_{k[no][mesto]['label']}"


# ---------------------------------------------------------------- material class (Plan 1 §5)

def _side_class(pieces: str) -> str:
    if "q" in pieces: return "dama"
    if "r" in pieces: return "trdnjava"
    if "b" in pieces or "n" in pieces: return "lahke figure"
    return "kmeti"


EIGHT_CLASSES = {"lahke figure : lahke figure", "trdnjava : trdnjava", "lahke figure : trdnjava",
                 "trdnjava : lahke figure", "dama : dama", "trdnjava : dama",
                 "lahke figure : kmeti", "kmeti : kmeti"}


def material_class(fen: str, result: str) -> str:
    board = fen.split()[0]
    white = "".join(c.lower() for c in board if c.isupper() and c != "K")
    black = "".join(c for c in board if c.islower() and c != "k")
    solver_white = result != "0-1"           # HHdb: solver is White unless 0-1
    s, d = (white, black) if solver_white else (black, white)
    c = f"{_side_class(s)} : {_side_class(d)}"
    return c if c in EIGHT_CLASSES else "ostalo"


# ---------------------------------------------------------------- compact corpus

FAMILIES_STATIC = ("static_positions", "static_pawns")
FAMILIES_LINE = ("dynamic_general", "dynamic_solution", "dynamic_tactics")
SPEC_KEEP = ("final_outcome_type", "ends_in_mate", "mating_piece_type", "mate_line_orientation",
             "stalemate_happens", "stalemate_cage_pieces", "stalemated_king_in_corner",
             "stalemated_king_on_edge", "stalemate_offer_count", "stalemate_offer_piece",
             "quiet_sacrifices", "quiet_sacrifice_piece", "sacrifices_by_solver", "promo_attacker",
             "promo_defender", "underpromotion", "desperado_offers", "desperado_piece", "battery",
             "battery_side", "quiet_battery", "lone_queen_phase_plies", "ends_in_queen_ending",
             "main_line_ends_in_repetition", "end_material", "n_plies", "move_tokens_L1")
START_KEEP = ("attacker_piece_set", "defender_piece_set", "material_signature", "solver", "result")


def _h64(s: str) -> int:
    return int.from_bytes(hashlib.blake2b(s.encode(), digest_size=8).digest(), "little", signed=True)


def compact_doc(doc: dict) -> dict:
    """Main line only (Plan 1: V0 ≈ V1). Positions are kept as stable 64-bit hashes."""
    mains = [l for l in doc["lines"] if l.get("line_id") == "main"]
    assert len(mains) == 1, f"{doc['metadata'].get('study_id')}: {len(mains)} main lines"
    m = mains[0]
    spec = m.get("spec", {}) or {}
    return {
        "study_id": doc["metadata"].get("study_id"),
        "event": doc["metadata"].get("event"),
        "fen": doc["metadata"].get("fen_start"),
        "result": doc["metadata"].get("result"),
        "uci": list(m.get("uci_moves", [])),
        "fam": {**{f: list(doc["static"].get(f, [])) for f in FAMILIES_STATIC},
                **{f: list(m.get(f, [])) for f in FAMILIES_LINE}},
        "spec": {k: spec.get(k) for k in SPEC_KEEP},
        "start": {k: (doc.get("spec_start") or {}).get(k) for k in START_KEEP},
        "pos": tuple(_h64(p) for p in spec.get("positions", []) or []),
        "n_lines": len(doc["lines"]),
    }


def infer_id_rule(docs: list, known: dict) -> dict:
    """known: {display_id: (fen, uci)} for HHdb studies in the 450.
    Tests which hypothesis maps every known display ID to a doc with the same start + main line."""
    key = {}
    for i, d in enumerate(docs):
        key.setdefault((" ".join(d["fen"].split()[:4]), tuple(d["uci"])), []).append(i)
    hyps = {
        "position+1": lambda i, d: i + 1,
        "position": lambda i, d: i,
        "study_id": lambda i, d: _as_int(d["study_id"]),
        "study_id+1": lambda i, d: (_as_int(d["study_id"]) or -10) + 1,
    }
    score = {}
    for name, fn in hyps.items():
        ok = 0
        for did, (fen, uci) in known.items():
            cand = key.get((" ".join(fen.split()[:4]), tuple(uci)), [])
            if any(fn(i, docs[i]) == did for i in cand):
                ok += 1
        score[name] = ok
    unmatched = [did for did, (fen, uci) in known.items()
                 if (" ".join(fen.split()[:4]), tuple(uci)) not in key]
    best = max(score, key=score.get)
    return {"scores": score, "best": best, "n_known": len(known), "no_fen_match": unmatched}


def _as_int(x):
    """int, or the trailing digits of a string such as 'study_12345'; None otherwise."""
    if isinstance(x, int):
        return x
    m = re.search(r"(\d+)$", str(x) if x is not None else "")
    return int(m.group(1)) if m else None


def apply_id_rule(docs: list, rule: str) -> None:
    for i, d in enumerate(docs):
        d["display_id"] = {"position+1": i + 1, "position": i,
                           "study_id": _as_int(d["study_id"]),
                           "study_id+1": (_as_int(d["study_id"]) or -10) + 1}[rule]


# ---------------------------------------------------------------- idea tokens (orientation-free)

def idea_tokens(spec: dict, start: dict) -> list[str]:
    """Tokens that do not depend on squares, colour or orientation. Chosen from the spec a priori,
    not from any Kuznetsov result."""
    t = []
    g = lambda k: spec.get(k)
    add = lambda s: t.append(s)
    add(f"out:{g('final_outcome_type')}")
    if g("ends_in_mate"):
        add(f"mate:{g('mating_piece_type')}"); add(f"mateor:{g('mate_line_orientation')}")
    if g("stalemate_happens"):
        add("pat"); add(f"cage:{g('stalemate_cage_pieces')}")
        if g("stalemated_king_in_corner"): add("pat_corner")
        elif g("stalemated_king_on_edge"): add("pat_edge")
    if (g("stalemate_offer_count") or 0) > 0: add(f"patoffer:{g('stalemate_offer_piece')}")
    if (g("quiet_sacrifices") or 0) > 0: add(f"qsac:{g('quiet_sacrifice_piece')}")
    add(f"sac:{min(g('sacrifices_by_solver') or 0, 3)}")
    if g("promo_attacker"): add(f"promoA:{g('promo_attacker')}")
    if g("promo_defender"): add(f"promoD:{g('promo_defender')}")
    if g("underpromotion"): add("under")
    if (g("desperado_offers") or 0) > 0: add(f"desp:{g('desperado_piece')}")
    if g("battery"): add(f"battery:{g('battery_side')}")
    if g("quiet_battery"): add("qbattery")
    if (g("lone_queen_phase_plies") or 0) > 0: add("lonequeen")
    if g("ends_in_queen_ending"): add("qend")
    if g("main_line_ends_in_repetition"): add("rep")
    if g("end_material"): add(f"endmat:{g('end_material')}")
    if start.get("attacker_piece_set"): add(f"atk:{start['attacker_piece_set']}")
    if start.get("defender_piece_set"): add(f"def:{start['defender_piece_set']}")
    L1 = list(g("move_tokens_L1") or [])
    t += [f"m3:{L1[i]}>{L1[i+1]}>{L1[i+2]}" for i in range(len(L1) - 2)]
    return t


# ---------------------------------------------------------------- BM25 (Lucene defaults)

class BM25Field:
    """Document-side BM25 weights in CSC form, so a query only touches its own columns."""

    def __init__(self, token_lists: list[list[str]], k1: float = 1.2, b: float = 0.75):
        from scipy.sparse import csr_matrix
        self.vocab = {}
        rows, cols, tfs = [], [], []
        dl = np.zeros(len(token_lists))
        for i, toks in enumerate(token_lists):
            c = Counter(toks)
            dl[i] = len(toks)
            for tok, n in c.items():
                j = self.vocab.setdefault(tok, len(self.vocab))
                rows.append(i); cols.append(j); tfs.append(n)
        n_docs = len(token_lists)
        tfm = csr_matrix((np.array(tfs, float), (rows, cols)), shape=(n_docs, len(self.vocab)))
        df = np.bincount(np.array(cols, dtype=np.int64), minlength=len(self.vocab))
        self.idf = np.log(1 + (n_docs - df + 0.5) / (df + 0.5))
        avgdl = dl.mean() if n_docs else 0.0
        norm = k1 * (1 - b + b * dl / (avgdl or 1.0))
        tfm = tfm.tocoo()
        w = self.idf[tfm.col] * tfm.data * (k1 + 1) / (tfm.data + norm[tfm.row])
        self.W = csr_matrix((w, (tfm.row, tfm.col)), shape=tfm.shape).tocsc()
        self.df = df
        self.n_docs = n_docs

    def score(self, query_tokens: list[str]) -> np.ndarray:
        c = Counter(t for t in query_tokens if t in self.vocab)
        if not c:
            return np.zeros(self.n_docs)
        idx = np.fromiter((self.vocab[t] for t in c), int, len(c))
        val = np.fromiter(c.values(), float, len(c))
        return np.asarray(self.W[:, idx] @ val).ravel()


# ---------------------------------------------------------------- pairs (Plan 1 rules)

@dataclass
class Pair:
    smer: str
    no: int
    mesto_cilja: str
    query_id: int
    targets: set
    excluded: set
    shared: set = field(default_factory=set)


def build_pairs(k: dict, dvoj: dict) -> tuple[list, list]:
    """Rules 1.1–1.2 of nacrt1_pravila.md: T(c) = c ∪ Dodatno ∪ duplicates; excl(q) = q ∪ Dodatno ∪
    duplicates; own-group members are never excluded; a study that is a version of both query and
    target stays excluded and does not count (⚖️5); transcripts are skipped as queries."""
    pairs, skipped = [], []

    def members(no, mesto):
        s = k[no][mesto]
        return ({s["id"]} if s["id"] else set()) | set(s["dodatno"]) | dvoj.get((no, mesto), set())

    for no in sorted(k):
        group_ids = {k[no][m]["id"] for m, _, _ in SLOTS if k[no][m]["id"]}
        plan = [("A", "zgoraj", "levo"), ("A", "zgoraj", "desno"),
                ("B", "levo", "zgoraj"), ("B", "desno", "zgoraj")]
        for smer, qm, tm in plan:
            q = k[no][qm]["id"]
            if q is None:
                skipped.append((smer, no, tm, f"query {k[no][qm]['label']} is a transcript"))
                continue
            excl = (members(no, qm) - group_ids) | {q}
            tgt = members(no, tm)
            shared = tgt & excl
            tgt = tgt - excl
            if not tgt:
                raise ValueError(f"No{no} {smer}->{tm}: target set empty after exclusions")
            pairs.append(Pair(smer, no, tm, q, tgt, excl, shared))
    return pairs, skipped


def rank_of(scores: np.ndarray, idx: int) -> float:
    s = scores[idx]
    return 1.0 + float((scores > s).sum()) + 0.5 * (float((scores == s).sum()) - 1.0)


def pair_rank(scores: np.ndarray, pair: Pair, id2row: dict) -> float | None:
    s = scores.copy()
    ex = [id2row[i] for i in pair.excluded if i in id2row]
    s[ex] = -np.inf
    rows = [id2row[i] for i in pair.targets if i in id2row]
    if not rows:
        return None
    return min(rank_of(s, r) for r in rows)


def recall_at(ranks: list, depths=(10, 100, 200, 500, 1000, 5000)) -> dict:
    r = [x for x in ranks if x is not None]
    n = len(ranks)
    return {d: round(sum(1 for x in r if x <= d) / n, 3) for d in depths} | {"n": n}


# ---------------------------------------------------------------- pairwise cost probes

def levenshtein(a: list, b: list) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def time_it(fn, *args, repeat: int = 1):
    t = time.perf_counter()
    for _ in range(repeat):
        out = fn(*args)
    return (time.perf_counter() - t) / repeat, out
