"""Could the cross-validated AUC be chance, scanner differences, or a few patients?"""

import sys
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from dataset import ENCODERS, OUT, samples, task
from evaluate import bootstrap, feature_sets, fold_features, linear, out_of_fold
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold


warnings.filterwarnings("ignore")
NAME = sys.argv[1] if len(sys.argv) > 1 else "next_scan"
DATA, Y = task(samples(), NAME)
DATA = DATA.reset_index(drop=True)
GROUPS = DATA.patient.to_numpy()
SETS = ["handcrafted", *ENCODERS, *(f"{e}+handcrafted" for e in ENCODERS)]


def folds(repeats=3):
    """Splits that ignore the labels, so shuffled labels can reuse the same features."""
    for seed in range(repeats):
        cv = GroupKFold(5, shuffle=True, random_state=seed)
        for train, test in cv.split(Y, Y, GROUPS):
            yield seed, train, test


def prepare(name):
    blocks = feature_sets(DATA)[name]
    return [(s, a, b, *fold_features(blocks, a, b)) for s, a, b in folds()]


def auc(prepared, y):
    scores = np.zeros((3, len(y)))
    for seed, train, test, x, z in prepared:
        if len(set(y[train])) == 2:
            scores[seed, test] = linear().fit(x, y[train]).predict_proba(z)[:, 1]
    return np.mean([roc_auc_score(y, s) for s in scores])


def shuffled(seed):
    """Move label runs to other patients, keeping events clustered as observed."""
    rng, ids = np.random.default_rng(seed), np.unique(GROUPS)
    source = np.concatenate([np.flatnonzero(g == GROUPS) for g in rng.permutation(ids)])
    target = np.concatenate([np.flatnonzero(g == GROUPS) for g in rng.permutation(ids)])
    y = np.empty_like(Y)
    y[target] = Y[source]
    return y


def null(job):
    prepared, seeds = job
    return [[auc(p, shuffled(s)) for p in prepared] for s in seeds]


if __name__ == "__main__":
    print(f"== {NAME}: {len(Y)} samples, {Y.sum()} events")
    with ProcessPoolExecutor(4) as pool:
        prepared = list(pool.map(prepare, SETS))
        observed = np.array([auc(p, Y) for p in prepared])
        jobs = [(prepared, range(i, 500, 14)) for i in range(14)]
        chance = np.array([row for part in pool.map(null, jobs) for row in part])
    best = (1 + (chance.max(1) >= observed.max()).sum()) / (1 + len(chance))
    for i, name in enumerate(SETS):
        p = (1 + (chance[:, i] >= observed[i]).sum()) / (1 + len(chance))
        print(f"{name:22s} AUC {observed[i]:.3f}, chance {chance[:, i].mean():.3f}, p={p:.3f}")
    print(f"best of {len(SETS)}, corrected for picking it: p={best:.3f}")

    scans = pd.read_csv(OUT / "scans.csv", parse_dates=["date"]).set_index("key")
    scan = scans.loc[DATA.key]
    scanner = np.c_[scan.zoom, scan.crop_empty, scan.date.dt.year]
    aurora = feature_sets(DATA)["aurora"]
    s = out_of_fold(aurora, Y, GROUPS, "linear", 5).mean(0)
    c = out_of_fold([scanner], Y, GROUPS, "linear", 5).mean(0)
    print("scanner/year only AUC", round(roc_auc_score(Y, c), 3), bootstrap(Y, c, GROUPS).round(2))
    counts = pd.Series(Y).groupby(GROUPS).sum()
    keep = ~np.isin(GROUPS, counts[counts > 2].index)
    print("aurora AUC without patients having >2 events", round(roc_auc_score(Y[keep], s[keep]), 3),
          "events", Y[keep].sum(), bootstrap(Y[keep], s[keep], GROUPS[keep]).round(2))
    patient = pd.DataFrame({"y": Y, "s": s}).groupby(GROUPS).max()
    print("aurora patient-level AUC (highest score per patient)", round(roc_auc_score(patient.y, patient.s), 3))
