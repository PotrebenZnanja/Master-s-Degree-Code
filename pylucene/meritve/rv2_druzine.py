"""
RV2 (razdelek 8.2): AUC po poizvedbah za statične in dinamične družine značk
ter parna razlika dinamične minus statične.

Postopek je isti kot pri meritvi 0,573 / 0,706 / 0,659 (16 poizvedb, prvotne oznake):
- pari: vse označene vrstice iz studies_oznake.csv brez sestavljenih (vir prazen),
  oznaka similar/different, kandidat je študija iz HHdbVI;
- oznaka: oznaka_prvotna, če obstaja, sicer oznaka;
- poizvedba: glavna linija; kandidat: označena linija (candidate_line, privzeto main);
- statične značke: static_positions in static_pawns (na ravni študije),
  dinamične: dynamic_general, dynamic_solution, dynamic_tactics (na ravni linije);
  vsaka značka dobi predpono svoje družine;
- podobnost: Jaccard nad unijo značk izbranih družin (način "pool"),
  za primerjavo še povprečje Jaccardov po družinah (način "mean");
- AUC znotraj poizvedbe (enakost šteje 0,5), le poizvedbe z obema razredoma.

Kontrola: v enem od načinov morajo povprečja dati 0,573 / 0,706 / 0,659 na 16 poizvedbah.
Za 8.2 velja način, ki to ponovi.

Uporaba (v isti mapi kot parni_interval_rv2.py):
    python rv2_druzine.py <mapa_z_izvozi_encodings> <studies_oznake.csv>
"""
import csv
import glob
import json
import sys

import numpy as np

from parni_interval_rv2 import parni_interval

FAM_S = ["static_positions", "static_pawns"]
FAM_D = ["dynamic_general", "dynamic_solution", "dynamic_tactics"]


def nalozi_kodiranja(mapa):
    enc = {}
    datoteke = sorted(glob.glob(f"{mapa}/**/*encodings.json", recursive=True))
    if not datoteke:
        raise SystemExit(f"v {mapa} ni datotek *encodings.json")
    for f in datoteke:
        with open(f, encoding="utf-8") as fh:
            podatki = json.load(fh)["encodings"]
        for e in podatki.values():
            did = str(e.get("display_id", "")).replace("study_", "")
            if not did.isdigit():
                continue
            linije = {}
            if "lines" in e:  # novejša shema
                for l in e["lines"]:
                    linije[l["line_id"].lower()] = l
            else:  # starejša shema
                linije["main"] = e["main_line"]
                for v in e.get("variations", []):
                    linije[f"var{v['variant_id']}"] = v
            enc.setdefault(did, {"static": e["static"], "lines": {}})["lines"].update(linije)
    return enc


def znacke(enc, did, lid, fam):
    e = enc[did]
    if fam in FAM_S:
        return {f"{fam}:{t}" for t in e["static"].get(fam, [])}
    l = e["lines"].get(lid)
    return None if l is None else {f"{fam}:{t}" for t in l.get(fam, [])}


def jaccard(a, b):
    u = a | b
    return len(a & b) / len(u) if u else 0.0


def auc(s, y):
    s, y = np.asarray(s, float), np.asarray(y, bool)
    pos, neg = s[y], s[~y]
    if not len(pos) or not len(neg):
        return None
    return float(np.mean([(p > n) + 0.5 * (p == n) for p in pos for n in neg]))


def pari(enc, pot_csv):
    with open(pot_csv, encoding="utf-8") as fh:
        vrstice = [r for r in csv.DictReader(fh)
                   if r["vir"] == "" and r["oznaka"] in ("similar", "different")
                   and r["candidate_id"].isdigit()]
    out, manjka = [], 0
    for r in vrstice:
        q, c = r["query_id"], r["candidate_id"]
        lid = (r["candidate_line"] or "main").lower()
        if q in enc and c in enc and "main" in enc[q]["lines"] and lid in enc[c]["lines"]:
            fam = {f: (znacke(enc, q, "main", f), znacke(enc, c, lid, f)) for f in FAM_S + FAM_D}
            oznaka = (r["oznaka_prvotna"] or r["oznaka"]) == "similar"
            out.append((int(q), oznaka, fam))
        else:
            manjka += 1
    return out, manjka


def ocene(P, druzine, nacin):
    s = []
    for _, _, F in P:
        if nacin == "pool":
            a = set().union(*(F[f][0] for f in druzine))
            b = set().union(*(F[f][1] for f in druzine))
            s.append(jaccard(a, b))
        else:
            s.append(float(np.mean([jaccard(*F[f]) for f in druzine])))
    return s


def po_poizvedbah(P, s):
    d = {}
    for q in sorted({p[0] for p in P}):
        idx = [i for i, p in enumerate(P) if p[0] == q]
        v = auc([s[i] for i in idx], [P[i][1] for i in idx])
        if v is not None:
            d[q] = v
    return d


def main(mapa, pot_csv):
    enc = nalozi_kodiranja(mapa)
    P, manjka = pari(enc, pot_csv)
    print(f"{len(P)} parov s kodiranji, {manjka} brez kodiranja, "
          f"{len({p[0] for p in P})} poizvedb")
    for nacin in ("pool", "mean"):
        S = po_poizvedbah(P, ocene(P, FAM_S, nacin))
        D = po_poizvedbah(P, ocene(P, FAM_D, nacin))
        A = po_poizvedbah(P, ocene(P, FAM_S + FAM_D, nacin))
        qs = sorted(set(S) & set(D) & set(A))
        print(f"\n[{nacin}] {len(qs)} poizvedb: statične {np.mean([S[q] for q in qs]):.3f}, "
              f"dinamične {np.mean([D[q] for q in qs]):.3f}, vse {np.mean([A[q] for q in qs]):.3f}")
        print("  poizvedba  statične  dinamične")
        for q in qs:
            print(f"  {q:>9}  {S[q]:.3f}     {D[q]:.3f}")
        print("  dinamične minus statične:", end=" ")
        parni_interval([D[q] for q in qs], [S[q] for q in qs])


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(sys.argv[1], sys.argv[2])
