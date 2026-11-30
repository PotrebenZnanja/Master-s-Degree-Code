"""abml_pari.py — učna in preizkusna tabela parov za ABML, druga faza (Kuznetsov).

Gradi točno to, kar določa studies_kuznetsov_nacrt2_abml.md:
  §1  pozitivni pari: glavna študija – levo (*), glavna – desno (**); pari Dodatno niso vključeni;
  §2  negativni pari: dvojčki med skupinami znotraj iste razdelitve, ujeti po izidu in naboru figur
      (madžarska metoda, vsaka sorodna študija natanko enkrat), nikoli z različico ali z študijo,
      s katero si poizvedba deli položaj glavne linije;
  §4  atributi para iz značilk, ki jih je izračunala aplikacija (predpomnilnik), in parnih mer;
  §5  zapis .tab za Orange: atributi, razred `razred` (podobno/različno), meta stolpci, `Arguments`.

Vrednosti značilk posamezne študije so iz predpomnilnika aplikacije (ista koda kot v aplikaciji).
Parne mere (skupni položaji, poravnava L1, Jaccard družin) računa ta modul iz istih podatkov.
"""
from __future__ import annotations

import csv
import json
import math
from collections import Counter, defaultdict

import numpy as np

import kuznetsov_lab as kl

RAZRED = ("podobno", "različno")
CONTROLS = ("enak_izid", "jaccard_nabora_figur")   # površina, po kateri so negativi ujeti: samo meta
DA_NE = ("ne", "da")

BOOL_SPEC = ("ends_in_mate", "stalemate_happens", "underpromotion", "battery", "quiet_battery",
             "ends_in_queen_ending", "main_line_ends_in_repetition", "stalemated_king_in_corner",
             "stalemated_king_on_edge")
NUM_SPEC = ("quiet_sacrifices", "sacrifices_by_solver", "desperado_offers", "stalemate_offer_count",
            "lone_queen_phase_plies", "n_plies")
CAT_SPEC_Q = ("final_outcome_type", "mating_piece_type", "promo_attacker", "promo_defender")
CAT_SPEC_EQ = CAT_SPEC_Q + ("stalemate_cage_pieces", "quiet_sacrifice_piece", "desperado_piece",
                            "end_material")
CAT_START_EQ = ("attacker_piece_set", "defender_piece_set", "material_signature")


# ------------------------------------------------------------------ zapisi študij

def reference_doc(p: dict, sf) -> dict:
    """Kompakten dokument za prepis iz knjige, izračunan z referenčno izvedbo (studies_features.py).
    Na 438 Kuznetsovovih študijah iz HHdbVI se ta izvedba z aplikacijo ujema v vseh značilkah, ki jih
    uporablja tabela; razlike so le pri treh študijah s črnim na potezi (konvencija reševalca).
    Družin oznak (static_*, dynamic_*) ne izračuna — te so iz kode aplikacije — zato je `fam` None."""
    import chess
    mv = [chess.Move.from_uci(u) for u in p["uci"]]
    ref = sf.document_features(p["fen"], mv, include_positions=True, result=p["result"])
    solver = sf.solver_color(p["result"])
    spec = {k: ref.get(k) for k in kl.SPEC_KEEP}
    spec["move_tokens_L1"] = sf.move_tokens(p["fen"], mv, solver, 1)
    return {"study_id": None, "event": None, "fen": p["fen"], "result": p["result"], "uci": list(p["uci"]),
            "fam": None, "spec": spec, "start": {k: ref.get(k) for k in kl.START_KEEP},
            "pos": tuple(kl._h64(x) for x in ref.get("positions") or []), "n_lines": 1, "vir": "referenca"}


def study_records(K: dict, pgn: dict, docs: list, kuz_docs: list | None = None, ref_module=None) -> dict:
    """{(no, mesto): zapis} — zapis je kompakten dokument iz predpomnilnika in glavna linija iz PGN.
    Študije iz HHdbVI se vzamejo iz korpusa po prikaznem ID; prepisi iz Kuznetsovovega
    predpomnilnika po imenu dogodka, če je ta že narejen iz PGN z dne 14. 10."""
    by_id = {d["display_id"]: d for d in docs if d.get("display_id") is not None}
    by_event = {}
    for d in kuz_docs or []:
        by_event[d["metadata"]["event"]] = kl.compact_doc(d)
    rec, missing = {}, []
    for no in K:
        for mesto, _, _ in kl.SLOTS:
            ev = kl.event_name(K, no, mesto)
            sid = K[no][mesto]["id"]
            doc = by_id.get(sid) if sid else by_event.get(ev)
            p = pgn[ev]
            if doc is None and sid is None and ref_module is not None:
                doc = reference_doc(p, ref_module)
            if doc is None:
                missing.append(ev)
                continue
            same = (" ".join(doc["fen"].split()[:4]) == " ".join(p["fen"].split()[:4])
                    and list(doc["uci"]) == list(p["uci"]))
            if not same:
                missing.append(ev + " (dokument se ne ujema s PGN)")
                continue
            rec[(no, mesto)] = {"no": no, "mesto": mesto, "event": ev, "id": sid,
                                "label": K[no][mesto]["label"], "doc": doc, "pgn": p,
                                "vir": doc.get("vir", "predpomnilnik")}
    return rec, missing


def piece_set(fen: str) -> frozenset:
    return frozenset(c for c in fen.split()[0] if c.isalpha() and c not in "Kk")


def jaccard(a, b) -> float:
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if (a | b) else 1.0


# ------------------------------------------------------------------ pari

def positives(rec: dict, split: dict) -> list:
    out = []
    for no in sorted(split):
        for mesto, vrsta in (("levo", "poz_levo"), ("desno", "poz_desno")):
            if (no, "zgoraj") in rec and (no, mesto) in rec:
                out.append({"q": rec[(no, "zgoraj")], "c": rec[(no, mesto)], "vrsta": vrsta,
                            "razdelitev": split[no]})
    return out


def _forbidden(qrec, crec, K, dvoj) -> bool:
    """Negativ ne sme biti različica ali dvojnik katere koli študije poizvedbine skupine, ne sme biti
    iz iste skupine in si s poizvedbo ne sme deliti položaja glavne linije."""
    if crec["no"] == qrec["no"]:
        return True
    group_versions = set()
    for m, _, _ in kl.SLOTS:
        s = K[qrec["no"]][m]
        group_versions |= ({s["id"]} if s["id"] else set()) | set(s["dodatno"]) | dvoj.get((qrec["no"], m), set())
    c_versions = ({crec["id"]} if crec["id"] else set()) | set(K[crec["no"]][crec["mesto"]]["dodatno"]) \
        | dvoj.get((crec["no"], crec["mesto"]), set())
    if group_versions & c_versions:
        return True
    if set(qrec["doc"]["pos"]) & set(crec["doc"]["pos"]):
        return True
    return False


def twin_negatives(pos: list, K: dict, dvoj: dict, big: float = 10.0, big_set: float = 1.0) -> tuple[list, dict]:
    """Za vsak pozitivni par (q, c) en negativni (q, c'): c' je sorodna študija iz druge skupine iste
    razdelitve, z enakim odnosom izida do q kot c, z enakim odnosom »enak nabor figur« (utež big_set)
    in čim bližjim Jaccardom nabora figur.
    Vsak c' se uporabi natanko enkrat (madžarska metoda)."""
    from scipy.optimize import linear_sum_assignment
    out, report = [], {}
    for part in sorted({p["razdelitev"] for p in pos}):
        P = [p for p in pos if p["razdelitev"] == part]
        C = [p["c"] for p in P]                       # kandidati: vse sorodne študije te razdelitve
        cost = np.full((len(P), len(C)), 1e6)
        for i, p in enumerate(P):
            q = p["q"]
            r_p = q["pgn"]["result"] == p["c"]["pgn"]["result"]
            qs = piece_set(q["pgn"]["fen"])
            j_p = jaccard(qs, piece_set(p["c"]["pgn"]["fen"]))
            e_p = qs == piece_set(p["c"]["pgn"]["fen"])
            for j, c in enumerate(C):
                if _forbidden(q, c, K, dvoj):
                    continue
                r = q["pgn"]["result"] == c["pgn"]["result"]
                cs = piece_set(c["pgn"]["fen"])
                cost[i, j] = abs(jaccard(qs, cs) - j_p) + big * (r != r_p) + big_set * ((qs == cs) != e_p)
        rows, cols = linear_sum_assignment(cost)
        rel = lambda q, c: piece_set(q["pgn"]["fen"]) == piece_set(c["pgn"]["fen"])
        n_set_bad = sum(rel(P[i]["q"], C[j]) != rel(P[i]["q"], P[i]["c"]) for i, j in zip(rows, cols))
        bad = int((cost[rows, cols] >= 1e6).sum())
        if bad:
            raise ValueError(f"{part}: {bad} pozitivnih parov ni dobilo dovoljenega dvojčka")
        for i, j in zip(rows, cols):
            out.append({"q": P[i]["q"], "c": C[j], "vrsta": "neg", "razdelitev": part,
                        "dvojcek_od": pair_id(P[i])})
        report[part] = {"n": len(rows), "povprecna_cena": round(float(cost[rows, cols].mean()), 4),
                        "neujet_izid": int(sum(cost[i, j] >= big for i, j in zip(rows, cols))),
                        "neujet_enak_nabor": int(n_set_bad)}
    return out, report


def pair_id(p: dict) -> str:
    return f"No{p['q']['no']}_{p['q']['label']}__No{p['c']['no']}_{p['c']['label']}"


def surface_table(pairs: list) -> dict:
    out = {}
    for lab, sel in (("pozitivni", [p for p in pairs if p["vrsta"] != "neg"]),
                     ("negativni", [p for p in pairs if p["vrsta"] == "neg"])):
        if not sel:
            continue
        ps = [(piece_set(p["q"]["pgn"]["fen"]), piece_set(p["c"]["pgn"]["fen"])) for p in sel]
        out[lab] = {"n": len(sel),
                    "enak_izid": round(sum(p["q"]["pgn"]["result"] == p["c"]["pgn"]["result"] for p in sel) / len(sel), 3),
                    "enak_nabor_figur": round(sum(a == b for a, b in ps) / len(sel), 3),
                    "jaccard_nabora": round(float(np.mean([jaccard(a, b) for a, b in ps])), 3)}
    return out


# ------------------------------------------------------------------ atributi para

def _norm_cat(v) -> str:
    if v is None or v == "" or v is False:
        return "-"
    if isinstance(v, (list, tuple, set)):
        return ",".join(sorted(map(str, v))) or "-"
    return str(v)


def _num(v) -> float:
    try:
        x = float(v)
        return x if math.isfinite(x) else 0.0
    except (TypeError, ValueError):
        return 0.0


def pair_features(q: dict, c: dict) -> dict:
    """Atributi para. Imena so slovenska in kratka; vsak atribut je izračunljiv za poljuben par."""
    f = {}
    qs, cs = q["doc"]["spec"], c["doc"]["spec"]
    qt, ct = q["doc"]["start"], c["doc"]["start"]
    for k in BOOL_SPEC:
        a, b = bool(qs.get(k)), bool(cs.get(k))
        f[f"{k}_oba"] = int(a and b); f[f"{k}_vsaj_en"] = int(a or b); f[f"{k}_q"] = int(a)
    for k in NUM_SPEC:
        a, b = _num(qs.get(k)), _num(cs.get(k))
        f[f"{k}_q"] = a; f[f"{k}_c"] = b; f[f"{k}_razlika"] = abs(a - b); f[f"{k}_min"] = min(a, b)
    for k in CAT_SPEC_EQ:
        f[f"{k}_enako"] = int(_norm_cat(qs.get(k)) == _norm_cat(cs.get(k)) and _norm_cat(qs.get(k)) != "-")
    for k in CAT_SPEC_Q:
        f[f"{k}_q"] = _norm_cat(qs.get(k))
    for k in CAT_START_EQ:
        f[f"{k}_enako"] = int(_norm_cat(qt.get(k)) == _norm_cat(ct.get(k)))
    # parne mere iz podatkov aplikacije
    sp = len(set(q["doc"]["pos"]) & set(c["doc"]["pos"]))
    f["skupni_polozaji"] = float(sp); f["skupni_polozaj_vsaj_en"] = int(sp > 0)
    L1q, L1c = list(qs.get("move_tokens_L1") or []), list(cs.get("move_tokens_L1") or [])
    m = max(len(L1q), len(L1c))
    f["poravnava_L1"] = 1.0 - kl.levenshtein(L1q, L1c) / m if m else 1.0
    for fam in kl.FAMILIES_STATIC + kl.FAMILIES_LINE:
        if q["doc"]["fam"] is None or c["doc"]["fam"] is None:
            f[f"jaccard_{fam}"] = float("nan")          # prepis: družin oznak ni (koda aplikacije)
        else:
            f[f"jaccard_{fam}"] = jaccard(q["doc"]["fam"][fam], c["doc"]["fam"][fam])
    f["jaccard_idea"] = jaccard(kl.idea_tokens(qs, qt), kl.idea_tokens(cs, ct))
    # površina (po njej so negativi ujeti, zato naj ne loči razredov — kontrola)
    f["enak_izid"] = int(q["pgn"]["result"] == c["pgn"]["result"])
    f["jaccard_nabora_figur"] = jaccard(piece_set(q["pgn"]["fen"]), piece_set(c["pgn"]["fen"]))
    return f


def san_line(p: dict) -> str:
    import chess
    b = chess.Board(p["fen"]); out = []
    for u in p["uci"]:
        mv = chess.Move.from_uci(u)
        num = f"{b.fullmove_number}." if b.turn else (f"{b.fullmove_number}..." if not out else "")
        out.append(f"{num}{b.san(mv)}"); b.push(mv)
    return " ".join(out)


# ------------------------------------------------------------------ zapis .tab

def write_tab(path: str, pairs: list, extra: dict | None = None) -> list:
    """extra: {par_id: {ime_atributa: vrednost}} — npr. mere sistema od Jerneja."""
    feats = [pair_features(p["q"], p["c"]) | (extra or {}).get(pair_id(p), {}) for p in pairs]
    names = [n for n in feats[0].keys() if n not in CONTROLS]
    disc_vals = {}
    for n in names:
        vals = [fe[n] for fe in feats]
        if all(isinstance(v, str) for v in vals):
            disc_vals[n] = sorted(set(vals))
        elif all(isinstance(v, int) and v in (0, 1) for v in vals) and not n.endswith(("_q", "_c", "_razlika", "_min")):
            disc_vals[n] = list(DA_NE)
    metas = ["id", "no", "vrsta_para", "dvojcek_od", "razdelitev", "q_id", "c_id", "q_avtor_datum",
             "c_avtor_datum", "q_vir", "c_vir", *CONTROLS, "q_fen", "c_fen", "q_resitev", "c_resitev", "Arguments"]
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, delimiter="\t", lineterminator="\n")
        w.writerow(names + ["razred"] + metas)
        w.writerow([" ".join(disc_vals[n]) if n in disc_vals else "continuous" for n in names]
                   + [" ".join(RAZRED)] + ["string"] * len(metas))
        w.writerow([""] * len(names) + ["class"] + ["meta"] * len(metas))
        for p, fe in zip(pairs, feats):
            row = []
            for n in names:
                v = fe[n]
                if n in disc_vals and not isinstance(v, str):
                    v = DA_NE[int(v)]
                row.append(v if isinstance(v, str) else ("?" if isinstance(v, float) and math.isnan(v) else f"{v:.6g}"))
            q, c = p["q"], p["c"]
            row += ["podobno" if p["vrsta"] != "neg" else "različno"]
            row += [pair_id(p), str(q["no"]), p["vrsta"], p.get("dvojcek_od", ""), p["razdelitev"],
                    q["label"], c["label"], f'{q["pgn"].get("white","")} {q["pgn"].get("date","")}'.strip(),
                    f'{c["pgn"].get("white","")} {c["pgn"].get("date","")}'.strip(), q.get("vir", ""), c.get("vir", ""),
                    *[f"{fe[n]:.6g}" for n in CONTROLS], q["pgn"]["fen"], c["pgn"]["fen"],
                    san_line(q["pgn"]), san_line(c["pgn"]), ""]
            w.writerow(row)
    return names


def read_split(path: str) -> dict:
    return {int(r["no"]): r["razdelitev"] for r in csv.DictReader(open(path, encoding="utf-8"))}
