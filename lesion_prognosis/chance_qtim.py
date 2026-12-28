"""Chance test for Brain-Mets-Seg: python chance_qtim.py <task>. Patient clusters are kept."""

import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import robustness as r
from dataset import HAND
from evaluate import fold_features
from evaluate_qtim import RECIPES, blocks


warnings.filterwarnings("ignore")
HANDCRAFTED = r.DATA[HAND].to_numpy(float)
SETS = {}
for recipe in RECIPES:
    SETS[recipe] = blocks(r.DATA, "intact", recipe)
    SETS[f"{recipe}+handcrafted"] = [*SETS[recipe], HANDCRAFTED]


def prepare(name):
    return [(s, a, b, *fold_features(SETS[name], a, b)) for s, a, b in r.folds()]


def null(seed):
    y = r.shuffled(seed)
    return [r.auc(p, y) for p in PREPARED]


if __name__ == "__main__":
    PREPARED = [prepare(n) for n in SETS]
    observed = np.array([r.auc(p, r.Y) for p in PREPARED])
    with ProcessPoolExecutor(7) as pool:
        chance = np.array(list(pool.map(null, range(400), chunksize=10)))
    print(f"== {r.NAME}: {len(r.Y)} samples, {r.Y.sum()} events")
    for i, name in enumerate(SETS):
        p = (1 + (chance[:, i] >= observed[i]).sum()) / (1 + len(chance))
        print(f"{name:20s} {observed[i]:.3f}, chance {chance[:, i].mean():.3f} "
              f"(95th percentile {np.percentile(chance[:, i], 95):.3f}), p={p:.3f}")
    p = (1 + (chance.max(1) >= observed.max()).sum()) / (1 + len(chance))
    print(f"best of {len(SETS)}, corrected for picking it: p={p:.3f}")
