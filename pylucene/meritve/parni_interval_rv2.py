"""
Parni interval za RV2 (razdelek 8.2): dinamične proti statičnim družinam značk.

V zvezku, kjer si izračunal AUC 0,573 (statične) in 0,706 (dinamične) na 16
poizvedbah, imaš za vsako poizvedbo oba AUC. Ta dva seznama (ista poizvedba na
istem mestu) podaj funkciji. Isti postopek je dal interval za RV1:
bootstrap čez poizvedbe, 2000 ponovitev, seme 0.
"""
import numpy as np


def parni_interval(a, b, n_boot=2000, seed=0):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.shape != b.shape:
        raise ValueError("seznama morata imeti isto število poizvedb v istem vrstnem redu")
    d = a - b
    rng = np.random.default_rng(seed)
    boots = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n_boot)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    print(f"{len(d)} poizvedb: {a.mean():.3f} proti {b.mean():.3f}, "
          f"razlika {d.mean():+.3f} [{lo:.3f}; {hi:.3f}], "
          f"bolje {int((d > 0).sum())}, slabše {int((d < 0).sum())}, enako {int((d == 0).sum())}")
    return d.mean(), lo, hi

# Primer:
# parni_interval(auc_dinamicne, auc_staticne)          # RV2, družine značk
# parni_interval(auc_dinamicne_spec, auc_staticne_spec)  # značilke iz sej (0,773 proti 0,753)
