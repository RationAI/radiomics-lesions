"""Chance test across crop orientations: labels are shuffled with patient clusters kept."""

import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import robustness as r
from dataset import embeddings
from evaluate import fold_features
from sensitivity import FLIPS, load


warnings.filterwarnings("ignore")
SETS = [[*embeddings(r.DATA, "aurora")], *(load(r.DATA, k) for k in FLIPS)]
SETS.append([np.mean([s[n] for s in SETS], 0) for n in (0, 1)])
PREPARED = [[(s, a, b, *fold_features(v, a, b)) for s, a, b in r.folds()] for v in SETS]


def null(seed):
    y = r.shuffled(seed)
    return [r.auc(p, y) for p in PREPARED]


if __name__ == "__main__":
    observed = np.array([r.auc(p, r.Y) for p in PREPARED])
    with ProcessPoolExecutor(6) as pool:
        chance = np.array(list(pool.map(null, range(400), chunksize=10)))
    for i, name in enumerate(["as reported", *FLIPS, "flip-averaged"]):
        p = (1 + (chance[:, i] >= observed[i]).sum()) / (1 + len(chance))
        print(f"{name:14s} {observed[i]:.3f}, chance {chance[:, i].mean():.3f}, p={p:.3f}")
    mean, null_mean = observed[:5].mean(), chance[:, :5].mean(1)
    p = (1 + (null_mean >= mean).sum()) / (1 + len(chance))
    print(f"mean of the 5 orientations {mean:.3f}, p={p:.3f}")
