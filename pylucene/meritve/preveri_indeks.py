"""
preveri_indeks.py
=================
Preveri število linij in študij v indeksu aplikacije, kot ga navaja razdelek 7.9:

    593 590 linij skupaj
    HHdbVI (study_):          93 839 študij, 588 745 linij, 494 906 variant
    Kuznetsovova knjiga (No_):   450 študij,   4 845 linij

Šteje z Lucenovimi poizvedbami (count), zato je hitra. Študij je toliko kot
glavnih linij, ker ima vsaka študija natanko eno.

POGANJANJE iz mape, v kateri je pylucene_main.py (aplikacija lahko teče):
    python preveri_indeks.py
"""
from __future__ import annotations

import pylucene_main as plm

plm.init_vm()

from org.apache.lucene.index import Term                                     # noqa: E402
from org.apache.lucene.search import (BooleanClause, BooleanQuery,           # noqa: E402
                                      MatchAllDocsQuery, PrefixQuery, TermQuery)

V_NALOGI = {                      # (študij, linij) iz razdelka 7.9
    "study_": (93_839, 588_745),
    "No_": (450, 4_845),
}
SKUPAJ_V_NALOGI = 593_590


def main() -> None:
    searcher = plm.open_searcher(plm.INDEX_DIR)
    reader = searcher.getIndexReader()
    if reader.numDocs() != reader.maxDoc():
        raise ValueError(f"indeks ima izbrisane dokumente: {reader.numDocs()} od {reader.maxDoc()}")

    total = searcher.count(MatchAllDocsQuery())
    print(f"indeks {plm.INDEX_DIR}")
    ok = total == SKUPAJ_V_NALOGI
    print(f"  skupaj linij: {total:>8}   v nalogi {SKUPAJ_V_NALOGI:>8}   {'OK' if ok else 'NE UJEMA SE'}")

    counted = 0
    for prefix, (studies_thesis, lines_thesis) in V_NALOGI.items():
        by_prefix = PrefixQuery(Term("study_id", prefix))
        lines = searcher.count(by_prefix)
        studies = searcher.count(BooleanQuery.Builder()
                                 .add(by_prefix, BooleanClause.Occur.MUST)
                                 .add(TermQuery(Term("line_id", "main")), BooleanClause.Occur.FILTER)
                                 .build())
        counted += lines
        good = (studies, lines) == (studies_thesis, lines_thesis)
        ok = ok and good
        print(f"  {prefix:<7} študij {studies:>6} (v nalogi {studies_thesis:>6}), "
              f"linij {lines:>7} (v nalogi {lines_thesis:>7}), "
              f"variant {lines - studies:>7}   {'OK' if good else 'NE UJEMA SE'}")

    if counted != total:
        ok = False
        print(f"  {total - counted} linij z drugo predpono (npr. nunn_), ki je naloga ne navaja")
    print("VSE SE UJEMA" if ok else "RAZLIKE: popravi številke v 7.9 ali preveri indeks")


if __name__ == "__main__":
    main()