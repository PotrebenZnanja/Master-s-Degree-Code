"""napovednik_abcn2.py — P(similar) for a pair of chess studies from the exported ABCN2 rules (no Orange needed).

Model: the ABML loop's ABCN2 model after iteration 10 (Kuznetsov phase 2), trained on all 480 learning pairs with the
expert's arguments; rules exported from Orange to `abcn2_model_iter10.json` by `izvozi_model.py`. INTERIM: the loop will
continue (iteration 11 onward) and add columns; re-export the model after each closed iteration.

Prediction replicates Orange's unordered rule classifier used by the loop (CN2UnorderedClassifier.unordered_predict):
  1. missing attribute values are replaced by the training-set constants stored in the JSON (Orange's Impute);
  2. every rule except the last one in the list is tried; each rule that fires adds its class probabilities
     (Laplace estimates from training) weighted by its training coverage; the sum is normalised;
  3. if no rule fires, the probabilities of the LAST rule of the list are used (Orange treats the last rule as the
     default rule; in this model it carries a condition, but it is never evaluated as a rule).
Discrete values are compared by NAME (as Orange maps values by name), continuous values by threshold.

Use the score to RE-RANK a candidate pool (higher = more similar). Do not threshold at 0.5: the learning pairs are
balanced (243 similar : 237 different), retrieval pools are not.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

DA_NE = ("ne", "da")


class ABCN2Napovednik:
    def __init__(self, pot_json: str | Path):
        m = json.load(open(pot_json, encoding="utf-8"))
        self.meta = m["meta"]
        self.atributi = {a["ime"]: a for a in m["atributi"]}
        self.razredi = m["razredi"]
        self.pos = self.razredi.index("podobno")
        self.pravila = m["pravila"]
        self.privzeto = m["privzeto"]["verjetnosti"]
        self.stolpci_konceptov = m.get("stolpci_konceptov", {})

    def atributi_para(self, q: dict, c: dict) -> dict:
        """All model attributes for a pair of study records. A record is {"doc": <the app's compact document: spec,
        start, fam, pos, ...>, "pgn": {"fen": ..., "uci": [main-line moves in UCI], "result": "1-0" | "0-1" | "1/2-1/2"}}.
        Base attributes: abml_pari.pair_features (needs abml_pari.py and kuznetsov_lab.py); expert concepts:
        koncepti_sah.py, one function per column (versions as used by the loop)."""
        import abml_pari, koncepti_sah
        f = abml_pari.pair_features(q, c)
        for col, kon in self.stolpci_konceptov.items():
            f[col] = "da" if koncepti_sah.KONCEPTI[kon]["fn"](q, c) else "ne"
        return f

    def _vrednost(self, ime: str, v):
        a = self.atributi[ime]
        manjka = v is None or (isinstance(v, float) and math.isnan(v))
        if a["vrsta"] == "diskreten":
            if manjka:
                return a["nadomestek"]
            if isinstance(v, bool) or (isinstance(v, (int, float)) and v in (0, 1) and not isinstance(v, str)):
                return DA_NE[int(v)] if set(a["vrednosti"]) == set(DA_NE) else str(v)
            return str(v)
        return a["nadomestek"] if manjka else float(v)

    @staticmethod
    def _sprozi(pogoji, x) -> bool:
        for ime, op, val in pogoji:
            v = x[ime]
            if op == "==" and not v == val: return False
            if op == "!=" and not v != val: return False
            if op == "<=" and not v <= val: return False
            if op == ">=" and not v >= val: return False
        return True

    def verjetnosti(self, atributi_para: dict) -> list:
        """Class probabilities [P(podobno), P(različno)] in the order of `razredi`. `atributi_para` maps every model
        attribute name to its value: discrete as value names ('da'/'ne', category strings) or 0/1 ints/bools for da/ne,
        continuous as numbers; None/NaN = missing."""
        manjkajo = [n for n in self.atributi if n not in atributi_para]
        if manjkajo:
            raise KeyError(f"missing attributes: {manjkajo[:5]}{' …' if len(manjkajo) > 5 else ''}")
        x = {n: self._vrednost(n, atributi_para[n]) for n in self.atributi}
        vsota, utez = [0.0] * len(self.razredi), 0.0
        for r in self.pravila:
            if self._sprozi(r["pogoji"], x):
                vsota = [s + p * r["utez"] for s, p in zip(vsota, r["verjetnosti"])]
                utez += r["utez"]
        return [s / utez for s in vsota] if utez > 0 else list(self.privzeto)

    def p_podobno(self, atributi_para: dict) -> float:
        return self.verjetnosti(atributi_para)[self.pos]

    def sprozena_pravila(self, atributi_para: dict) -> list:
        """Rules that fire on the pair (for explaining a score)."""
        x = {n: self._vrednost(n, atributi_para[n]) for n in self.atributi}
        return [r for r in self.pravila if self._sprozi(r["pogoji"], x)]


if __name__ == "__main__":       # self-test: python napovednik_abcn2.py abcn2_model_iter10.json abcn2_model_iter10_test_zunanji.json
    import sys
    nap = ABCN2Napovednik(sys.argv[1])
    test = json.load(open(sys.argv[2], encoding="utf-8"))
    d = max(abs(nap.p_podobno(r["atributi"]) - r["p_podobno_orange"]) for r in test)
    print(f"{len(test)} external pairs, max |predictor - Orange| = {d:.2e}", "OK" if d < 1e-12 else "MISMATCH")
