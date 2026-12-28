"""TabPFN on Brain-Mets-Seg lesion features: chance level and the healthy opposite side.

python chance_tabular.py <task>. Folds ignore labels, so features are computed once.
"""

import numpy as np
from sklearn.metrics import roc_auc_score

import robustness as r
from evaluate import HEADS, fold_features
from evaluate_qtim import blocks


SHUFFLES = 100


def auc(prepared, y):
    """Mean AUC over repeats, as in robustness.auc but with TabPFN."""
    scores = {}
    for seed, train, test, x, z in prepared:
        s = scores.setdefault(seed, np.zeros(len(y)))
        s[test] = HEADS["tabpfn"]().fit(x, y[train]).predict_proba(z)[:, 1]
    return np.array([roc_auc_score(y, s) for s in scores.values()])


if __name__ == "__main__":
    for variant in ("intact", "opposite", "erased", "lesion_only"):
        x = blocks(r.DATA, variant, "lesion")
        prepared = [(s, a, b, *fold_features(x, a, b)) for s, a, b in r.folds()]
        observed = auc(prepared, r.Y)
        print(f"{r.NAME} tabpfn lesion {variant:12s} {observed.mean():.3f}", flush=True)
        if variant == "intact":
            first, seen = prepared[:5], observed.mean()
    # One split per shuffle: noisier than the observed mean of three, so p is conservative.
    chance = np.array([auc(first, r.shuffled(i))[0] for i in range(SHUFFLES)])
    p = (1 + (chance >= seen).sum()) / (1 + SHUFFLES)
    print(f"{r.NAME} chance {chance.mean():.3f}, 95th percentile {np.percentile(chance, 95):.3f}, "
          f"p={p:.3f}")
