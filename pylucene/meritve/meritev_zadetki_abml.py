"""
meritev_zadetki_abml.py
=======================
Meritev na zadetkih: razvrstitev bazena z modelom ABML (rank_by="abml") proti
razvrstitvi s skupno oceno (rank_by="combined"), na poizvedbah iz 120 UČNIH
skupin Kuznetsovove knjige. 30 preizkusnih skupin se ne dotakne.

Kaj je zadetek, določa mentorjeva koda (kuznetsov_lab.build_pairs, pravila
načrta 1): za vsak par (poizvedba, ciljno mesto) so cilji študija na ciljnem
mestu ∪ njene »Dodatno« ∪ njeni dvojniki; izločene so poizvedba, njene »Dodatno«
in njeni dvojniki. Prepisi (Zgoraj4, Zgoraj17, Desno36) kot poizvedbe odpadejo.

Rang para = najboljši rang katerega koli cilja med ŠTUDIJAMI bazena (vsaka
študija šteje enkrat, na mestu svoje najbolje uvrščene linije), po odstranitvi
izločenih študij. Bazen je pri obeh razvrstitvah isti; razlikuje se le vrstni red.

POGANJANJE (iz korenske mape projekta, kjer sta code/ in data/; aplikacija teče):
    python meritev_zadetki_abml.py --url http://127.0.0.1:8000

Izhod: out/zadetki_abml.csv (en par na vrstico) in out/zadetki_abml.json (povzetek).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT / "code"))
import kuznetsov_lab as kl  # noqa: E402

EXPECTED = {   # iste vrednosti kot v zvezku 03 (načrt 1, žreb 02: N_TEST 30, SEED 36)
    "kuznetsov.csv": "1acb8f991ed3cc180bbdae842ffacec70e3b337d5ed1e88d58de7567f6c9cbea",
    "kuznetsov_dvojniki.csv": "9eb954e05b4827c57a56bdc8d5e404b31c13fb16c62b2161aa71cdb9529d5ddd",
    "kuznetsov_razdelitev.csv": "f2370940556a1c359f6a326cb60001a76efba7bea296c20b42f89b61cf65725a",
}
MEJA_SRECANJA = 2          # kot v zvezku 03
TOP = 12                   # velikost prikaza v sejah
N_BOOT = 2000
SEED = 0


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def check_inputs(data: Path) -> None:
    for name, want in EXPECTED.items():
        p = data / name
        if not p.exists():
            raise FileNotFoundError(p)
        got = sha256(p)
        if got != want:
            raise ValueError(f"{name}: SHA {got[:12]} ni pričakovani {want[:12]}")


def learning_pairs(data: Path) -> list:
    K = kl.read_kuznetsov_csv(str(data / "kuznetsov.csv"))
    D = kl.read_dvojniki(str(data / "kuznetsov_dvojniki.csv"), MEJA_SRECANJA)
    split = {int(r["no"]): r["razdelitev"]
             for r in csv.DictReader(open(data / "kuznetsov_razdelitev.csv", encoding="utf-8"))}
    if len(split) != 150 or sum(v == "preizkus" for v in split.values()) != 30:
        raise ValueError("razdelitev mora imeti 150 skupin, od tega 30 preizkusnih")
    pairs, _ = kl.build_pairs(K, D)
    out = [p for p in pairs if split[p.no] == "ucna"]
    if any(split[p.no] != "ucna" for p in out):
        raise AssertionError("preizkusna skupina v meritvi")
    return out


def fetch_pool(url: str, query: int, rank_by: str, pool_size: int) -> list[dict]:
    body = json.dumps({"query_id": f"study_{query}", "query_line": "main",
                       "candidate_pool": pool_size, "rank_by": rank_by}).encode()
    req = urllib.request.Request(f"{url}/api/similar", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        resp = json.load(r)
    if resp["rank_by"] != rank_by:
        raise ValueError(f"study_{query}: odgovor je razvrščen po {resp['rank_by']}, ne po {rank_by}")
    return resp["pool"]


HHDB_ID = re.compile(r"^study_(\d+)$")
BOOK_ID = re.compile(r"^No_\d+$")


def book_studies(pool: list[dict]) -> int:
    """Število dokumentov Kuznetsovove knjige (No_<n>) v bazenu."""
    return len({r["candidate_id"] for r in pool if BOOK_ID.match(r["candidate_id"])})


def study_order(pool: list[dict]) -> list[int]:
    """Študije HHdbVI v vrstnem redu bazena, vsaka na mestu svoje najboljše linije.

    Indeks aplikacije vsebuje tudi 450 študij Kuznetsovove knjige kot ločene
    dokumente No_<n> (prepisi istih študij, dodani za drugo fazo). Cilji in
    izločene študije so študije HHdbVI, zato dokumenti knjige v vrstnem redu ne
    štejejo; vsak drug identifikator ustavi meritev."""
    rows = sorted(pool, key=lambda r: r["rank_in_pool"])
    seen, order = set(), []
    for r in rows:
        m = HHDB_ID.match(r["candidate_id"])
        if m is None:
            if BOOK_ID.match(r["candidate_id"]):
                continue
            raise ValueError(f"neznan identifikator kandidata: {r['candidate_id']}")
        sid = int(m.group(1))
        if sid not in seen:
            seen.add(sid)
            order.append(sid)
    return order


def pair_rank(order: list[int], targets: set, excluded: set) -> int | None:
    kept = [s for s in order if s not in excluded]
    ranks = [i for i, s in enumerate(kept, 1) if s in targets]
    return min(ranks) if ranks else None


def summarize(rows: list[dict], key: str) -> dict:
    r = [x[key] for x in rows]
    found = [x for x in r if x is not None]
    return {"parov": len(r),
            "v_bazenu": len(found),
            f"v_prvih_{TOP}": sum(1 for x in found if x <= TOP),
            "MRR": round(float(np.mean([1.0 / x if x else 0.0 for x in r])), 4),
            "mediana_ranga_v_bazenu": float(np.median(found)) if found else None}


def paired_bootstrap(rows: list[dict], metric) -> dict:
    """Parna razlika abml − combined; vzorčijo se SKUPINE (pari iste skupine niso neodvisni)."""
    groups = sorted({x["skupina"] for x in rows})
    by = {g: [x for x in rows if x["skupina"] == g] for g in groups}
    diff = lambda rs: metric(rs, "rang_abml") - metric(rs, "rang_combined")
    point = diff(rows)
    rng = np.random.default_rng(SEED)
    boots = []
    for _ in range(N_BOOT):
        pick = rng.choice(groups, len(groups), replace=True)
        boots.append(diff([x for g in pick for x in by[g]]))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"razlika": round(point, 4), "interval_95": [round(float(lo), 4), round(float(hi), 4)]}


def mrr(rs, k):
    return float(np.mean([1.0 / x[k] if x[k] else 0.0 for x in rs]))


def hit_top(rs, k):
    return float(np.mean([1.0 if x[k] and x[k] <= TOP else 0.0 for x in rs]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--pool", type=int, default=200, help="candidate_pool, kot v aplikaciji")
    a = ap.parse_args()

    data, out = ROOT / "data", ROOT / "out"
    out.mkdir(exist_ok=True)
    check_inputs(data)
    pairs = learning_pairs(data)
    queries = sorted({p.query_id for p in pairs})
    print(f"{len(pairs)} parov iz {len({p.no for p in pairs})} učnih skupin, {len(queries)} poizvedb")

    orders = {}
    for i, q in enumerate(queries, 1):
        pc = fetch_pool(a.url, q, "combined", a.pool)
        pa = fetch_pool(a.url, q, "abml", a.pool)
        oc, oa = study_order(pc), study_order(pa)
        if set(oc) != set(oa):
            raise AssertionError(f"study_{q}: bazena se razlikujeta med razvrstitvama")
        orders[q] = (oc, oa)
        print(f"  {i}/{len(queries)} study_{q}: {len(oc)} študij v bazenu", flush=True)

    rows = []
    for p in pairs:
        oc, oa = orders[p.query_id]
        rows.append({"skupina": p.no, "smer": p.smer, "cilj": p.mesto_cilja,
                     "poizvedba": p.query_id,
                     "cilji": " ".join(map(str, sorted(p.targets))),
                     "rang_combined": pair_rank(oc, p.targets, p.excluded),
                     "rang_abml": pair_rank(oa, p.targets, p.excluded)})

    with open(out / "zadetki_abml.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    found = [x for x in rows if x["rang_combined"] is not None]
    summary = {
        "skupin": len({x["skupina"] for x in rows}), "parov": len(rows), "poizvedb": len(queries),
        "candidate_pool": a.pool, "prikaz": TOP,
        "combined": summarize(rows, "rang_combined"),
        "abml": summarize(rows, "rang_abml"),
        "razlika_MRR_abml_minus_combined": paired_bootstrap(rows, mrr),
        f"razlika_delez_v_prvih_{TOP}_abml_minus_combined": paired_bootstrap(rows, hit_top),
        "pari_v_bazenu_abml_bolje": sum(1 for x in found if x["rang_abml"] < x["rang_combined"]),
        "pari_v_bazenu_enako": sum(1 for x in found if x["rang_abml"] == x["rang_combined"]),
        "pari_v_bazenu_abml_slabse": sum(1 for x in found if x["rang_abml"] > x["rang_combined"]),
    }
    json.dump(summary, open(out / "zadetki_abml.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
