"""
meritev_bazen.py
================
Priklic pri različnih velikostih bazena (RV4, razdelek 7.9).

Isti pari kot v meritvi na zadetkih (meritev_zadetki_abml.py): 476 parov iz 358
poizvedb 120 učnih skupin, glavna linija poizvedbe, ista opredelitev cilja.
Profil, uteži polj in zrcaljenje ostanejo privzeti, razvrščanje je skupna ocena.
Spremeni se le candidate_pool.

candidate_pool šteje LINIJE NA ORIENTACIJO: vsaka orientacija poizvedbe (dve ali
štiri) prikliče svojih N linij, bazen je njihova unija brez poizvedbe same
(app.find_similar). Cilj je v bazenu, če je v njem katera koli linija katere koli
ciljne študije, tudi linija, ki jo filter izida umakne iz prikaza: bazen v
odgovoru /api/similar vsebuje vse linije, filtrirane le označi.

Mesto cilja je mesto med ŠTUDIJAMI bazena (vsaka študija šteje enkrat, na mestu
svoje najboljše linije), brez izločenih študij (poizvedba, njene dodatne različice
in dvojniki), kot v 7.9. Za vsako poizvedbo so zapisani trije vrstni redi istega
bazena:
  studije         po skupni oceni, vse linije (mera iz 7.9)
  studije_prikaz  po skupni oceni, le linije, ki jih filter izida ne umakne;
                  to je vrstni red prikaza, brez omejitve na prvih top_k
  studije_bm25    po samem BM25 (profil bm25-only: iste uteži polj, ista
                  poizvedba, zato isti bazen, razvrščen le po BM25)

POGANJANJE (iz mape, kjer sta code/ in data/ in kjer leži meritev_zadetki_abml.py;
aplikacija teče in se med meritvijo ne spreminja):
    python meritev_bazen.py --url http://127.0.0.1:8000 --velikosti 200 1000 5000

Za vsako poizvedbo sta dve zahtevi: privzeta in s profilom bm25-only. Čas na
poizvedbo je čas privzete zahteve.

Vsaka velikost piše out/bazen_<N>.jsonl, eno vrstico na poizvedbo, sproti. Ob
ponovnem zagonu so že izmerjene poizvedbe preskočene, zato lahko meritev
prekineš in nadaljuješ. Na koncu skripta zapiše out/bazen_pari.csv in
out/bazen_povzetek.json za vse velikosti, ki so izmerjene v celoti.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
import urllib.request
from pathlib import Path

import numpy as np

from meritev_zadetki_abml import (N_BOOT, ROOT, SEED, TOP, book_studies, check_inputs,
                                  learning_pairs, pair_rank, study_order)


def get_json(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=60) as r:
        return json.load(r)


BM25_ONLY = {"bm25_pct": 1.0, "tactic_jaccard": 0.0, "move_edit_sim": 0.0, "general_jaccard": 0.0}


def fetch(url: str, query: int, pool_size: int, profile: str | None) -> tuple[dict, float]:
    """Odgovor /api/similar in čas od zahteve do razčlenjenega odgovora."""
    req_body = {"query_id": f"study_{query}", "query_line": "main",
                "candidate_pool": pool_size, "rank_by": "combined"}
    if profile is not None:
        req_body["profile"] = profile
    body = json.dumps(req_body).encode()
    req = urllib.request.Request(f"{url}/api/similar", data=body,
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=3600) as r:
        resp = json.load(r)
    seconds = time.perf_counter() - t0
    if resp["candidate_pool"] != pool_size or resp["rank_by"] != "combined":
        raise ValueError(f"study_{query}: odgovor ima candidate_pool={resp['candidate_pool']}, "
                         f"rank_by={resp['rank_by']}")
    return resp, seconds


def display_order(pool: list[dict]) -> list[int]:
    """Študije po skupni oceni, vsaka na mestu svoje najboljše NEFILTRIRANE linije
    (app._select_displayed brez omejitve števila). Študija s samimi filtriranimi
    linijami v prikaz ne pride."""
    return study_order([r for r in pool if not r["filtered"]])


def bm25_order(url: str, query: int, n: int, combined: dict) -> list[int]:
    """Isti bazen, razvrščen po samem BM25."""
    resp, _ = fetch(url, query, n, "bm25-only")
    if resp["weights_used"] != BM25_ONLY:
        raise ValueError(f"profil bm25-only ni uporabljen: {resp['weights_used']}")
    if (resp["n_scored"], resp["n_studies"]) != (combined["n_scored"], combined["n_studies"]):
        raise ValueError(f"study_{query}: bazen po BM25 ni isti kot po skupni oceni")
    return study_order(resp["pool"])


def read_jsonl(path: Path) -> dict[int, dict]:
    if not path.exists():
        return {}
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    return {r["poizvedba"]: r for r in rows}


def run_size(url: str, queries: list[int], n: int, version: str, out: Path) -> None:
    path = out / f"bazen_{n}.jsonl"
    done = read_jsonl(path)
    other = {r["razlicica"] for r in done.values()} - {version}
    if other:
        raise ValueError(f"{path.name}: izmerjeno z drugo različico {other}, aplikacija ima {version}. "
                         f"Zbriši datoteko ali vrni aplikacijo v isto stanje.")
    todo = [q for q in queries if q not in done]
    print(f"bazen {n}: {len(done)} poizvedb že izmerjenih, {len(todo)} ostane", flush=True)
    spent = 0.0
    with open(path, "a", encoding="utf-8") as f:
        for i, q in enumerate(todo, 1):
            t0 = time.perf_counter()
            resp, seconds = fetch(url, q, n, None)
            by_bm25 = bm25_order(url, q, n, resp)
            spent += time.perf_counter() - t0
            f.write(json.dumps({
                "poizvedba": q, "razlicica": version, "sekund": round(seconds, 3),
                "orientacij": len(resp["transforms"]),
                "zadetkov": resp["n_candidates"],      # vse (linija, orientacija), tudi poizvedba sama
                "linij": resp["n_scored"],             # različne linije v bazenu
                "studij": resp["n_studies"],           # različne študije v bazenu, tudi knjižne
                "knjiznih": book_studies(resp["pool"]),  # dokumenti Kuznetsovove knjige (No_)
                "studije": study_order(resp["pool"]),  # po skupni oceni, vsaka enkrat
                "studije_prikaz": display_order(resp["pool"]),
                "studije_bm25": by_bm25,
            }) + "\n")
            f.flush()
            eta = spent / i * (len(todo) - i)
            print(f"  {n}: {i}/{len(todo)} study_{q}: {resp['n_studies']} študij, "
                  f"{seconds:.1f} s, še ~{eta / 60:.0f} min", flush=True)


def bootstrap(rows: list[dict], stat) -> dict:
    """Vrednost in 95-odstotni interval; vzorčijo se SKUPINE, kot v 7.9."""
    groups = sorted({r["skupina"] for r in rows})
    by = {g: [r for r in rows if r["skupina"] == g] for g in groups}
    rng = np.random.default_rng(SEED)
    boots = [stat([r for g in rng.choice(groups, len(groups), replace=True) for r in by[g]])
             for _ in range(N_BOOT)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"vrednost": round(float(stat(rows)), 4),
            "interval_95": [round(float(lo), 4), round(float(hi), 4)]}


def dist(ranks: list[int]) -> dict:
    v = np.array(ranks)
    if not len(v):
        return {"n": 0}
    return {"n": len(v), "najboljse": int(v.min()), "p25": float(np.percentile(v, 25)),
            "mediana": float(np.median(v)), "v_prvih_12": int((v <= 12).sum()),
            "v_prvih_50": int((v <= 50).sum()), "v_prvih_100": int((v <= 100).sum())}


def share_in_pool(n: int):
    return lambda rs: float(np.mean([r[f"rang_{n}"] is not None for r in rs]))


def summarize(pairs: list, queries: list[int], sizes: list[int], out: Path) -> None:
    measured = {n: read_jsonl(out / f"bazen_{n}.jsonl") for n in sizes}
    complete = [n for n in sizes if set(measured[n]) == set(queries)]
    for n in sorted(set(sizes) - set(complete)):
        print(f"bazen {n} ni izmerjen v celoti ({len(measured[n])}/{len(queries)}), ni v povzetku")
    if not complete:
        raise ValueError("nobena velikost ni izmerjena v celoti")
    versions = {r["razlicica"] for n in complete for r in measured[n].values()}
    if len(versions) != 1:
        raise ValueError(f"velikosti so izmerjene z različnimi različicami: {versions}")

    rows = []
    for p in pairs:
        row = {"skupina": p.no, "smer": p.smer, "cilj": p.mesto_cilja, "poizvedba": p.query_id,
               "cilji": " ".join(map(str, sorted(p.targets)))}
        for n in complete:
            m = measured[n][p.query_id]
            row[f"rang_{n}"] = pair_rank(m["studije"], p.targets, p.excluded)
            row[f"rang_prikaz_{n}"] = pair_rank(m["studije_prikaz"], p.targets, p.excluded)
            row[f"rang_bm25_{n}"] = pair_rank(m["studije_bm25"], p.targets, p.excluded)
        rows.append(row)
    with open(out / "bazen_pari.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    per_size = []
    for n in complete:
        q = list(measured[n].values())
        found = [r[f"rang_{n}"] for r in rows if r[f"rang_{n}"] is not None]
        sec = [x["sekund"] for x in q]
        per_size.append({
            "candidate_pool": n,
            "parov": len(rows),
            "v_bazenu": len(found),
            "delez_v_bazenu": bootstrap(rows, share_in_pool(n)),
            f"v_prvih_{TOP}": sum(1 for x in found if x <= TOP),
            f"v_prvih_{TOP}_prikaz": sum(1 for r in rows if (r[f"rang_prikaz_{n}"] or 10**9) <= TOP),
            "v_bazenu_le_prek_filtriranih_linij": sum(1 for r in rows if r[f"rang_{n}"] is not None
                                                     and r[f"rang_prikaz_{n}"] is None),
            "mediana_mesta_v_bazenu": float(np.median(found)) if found else None,
            "povprecno_studij_v_bazenu": round(float(np.mean([x["studij"] for x in q])), 1),
            "povprecno_knjiznih_v_bazenu": round(float(np.mean([x["knjiznih"] for x in q])), 1),
            "povprecno_linij_v_bazenu": round(float(np.mean([x["linij"] for x in q])), 1),
            "cas_na_poizvedbo_s": {"povprecje": round(float(np.mean(sec)), 2),
                                   "mediana": round(float(np.median(sec)), 2),
                                   "najvec": round(float(np.max(sec)), 2)},
        })
    base = complete[0]
    differences = {f"{n}_minus_{base}": bootstrap(rows, lambda rs, n=n: share_in_pool(n)(rs)
                                                  - share_in_pool(base)(rs))
                   for n in complete[1:]}
    new_targets = {}
    for prev, n in zip(complete, complete[1:]):
        new = [r for r in rows if r[f"rang_{prev}"] is None and r[f"rang_{n}"] is not None]
        new_targets[str(n)] = {
            "skupna_ocena": dist([r[f"rang_{n}"] for r in new]),
            "prikaz": dist([r[f"rang_prikaz_{n}"] for r in new if r[f"rang_prikaz_{n}"] is not None]),
            "bm25": dist([r[f"rang_bm25_{n}"] for r in new]),
            "skupna_ocena_visje_kot_bm25": sum(1 for r in new if r[f"rang_{n}"] < r[f"rang_bm25_{n}"]),
            "mediana_bm25_minus_skupna": float(np.median([r[f"rang_bm25_{n}"] - r[f"rang_{n}"]
                                                          for r in new])) if new else None,
        }
    old = [r for r in rows if r[f"rang_{base}"] is not None]
    old_targets = {"n": len(old)}
    for n in complete[1:]:
        d = [r[f"rang_{n}"] - r[f"rang_{base}"] for r in old]
        old_targets[str(n)] = {"poslabsanje_mediana": float(np.median(d)),
                               "poslabsanje_p75": float(np.percentile(d, 75)),
                               "poslabsanje_najvec": int(max(d)),
                               "enako": sum(1 for x in d if x == 0),
                               "bolje": sum(1 for x in d if x < 0),
                               "mediana_mesta": float(np.median([r[f"rang_{n}"] for r in old])),
                               f"v_prvih_{TOP}": sum(1 for r in old if r[f"rang_{n}"] <= TOP)}
    summary = {"razlicica": versions.pop(), "skupin": len({r["skupina"] for r in rows}),
               "parov": len(rows), "poizvedb": len(queries),
               "velikosti": per_size, "razlika_deleza_v_bazenu": differences,
               "novi_cilji": new_targets, "stari_cilji": old_targets}
    json.dump(summary, open(out / "bazen_povzetek.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print(json.dumps(summary, ensure_ascii=False, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--velikosti", type=int, nargs="+", default=[200, 1000, 5000])
    a = ap.parse_args()
    sizes = sorted(set(a.velikosti))

    data, out = ROOT / "data", ROOT / "out"
    out.mkdir(exist_ok=True)
    check_inputs(data)
    pairs = learning_pairs(data)
    queries = sorted({p.query_id for p in pairs})
    print(f"{len(pairs)} parov iz {len({p.no for p in pairs})} učnih skupin, {len(queries)} poizvedb")

    health = get_json(f"{a.url}/api/health")
    version = health["razlicica"]["razlicica"]
    print(f"aplikacija {version}, {health['n_studies']} študij, indeks {health['index_dir']}")

    for n in sizes:
        run_size(a.url, queries, n, version, out)
    summarize(pairs, queries, sizes, out)


if __name__ == "__main__":
    main()
