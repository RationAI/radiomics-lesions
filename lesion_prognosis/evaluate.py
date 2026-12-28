"""Repeated patient-grouped cross-validation of small models on frozen features.

Everything fitted (scaling, PCA, classifier) sees training patients only. Model
settings are fixed in advance, not tuned, because there are only about 27 events.
"""

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from dataset import ENCODERS, HAND, OUT, embeddings, samples, task
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


HUB = Path(torch.hub.get_dir()) / "checkpoints"


def linear():
    return LogisticRegression(C=0.01, class_weight="balanced", max_iter=5000)


def tabpfn():
    from tabpfn import TabPFNClassifier

    return TabPFNClassifier(
        model_path=str(HUB / "tabpfn-v2-classifier.ckpt"), n_estimators=4, random_state=0,
        device="cuda",
    )


def tabicl():
    from tabicl import TabICLClassifier

    return TabICLClassifier(
        model_path=str(HUB / "tabicl-classifier-v2-20260212.ckpt"),
        allow_auto_download=False, n_estimators=4, random_state=0, device="cuda",
    )


HEADS = {"linear": linear, "tabpfn": tabpfn, "tabicl": tabicl}


def reduce(train, test, k=16):
    pipe = make_pipeline(StandardScaler(), PCA(k, whiten=True, random_state=0))
    return pipe.fit_transform(train), pipe.transform(test)


def fold_features(blocks, train, test):
    """Handcrafted columns stay as they are, embedding blocks become 16 components."""
    parts = [b if b.shape[1] <= 32 else None for b in blocks]
    out = [
        (p[train], p[test]) if p is not None else reduce(b[train], b[test])
        for p, b in zip(parts, blocks, strict=True)
    ]
    a, b = (np.concatenate(x, 1) for x in zip(*out, strict=True))
    pipe = make_pipeline(SimpleImputer(), StandardScaler())
    return pipe.fit_transform(a), pipe.transform(b)


def splits(y, groups, repeats, folds=5):
    for seed in range(repeats):
        cv = StratifiedGroupKFold(folds, shuffle=True, random_state=seed)
        for train, test in cv.split(y, y, groups):
            if len(set(groups[train]) & set(groups[test])):
                raise RuntimeError("Patient leakage")
            yield seed, train, test


def out_of_fold(blocks, y, groups, head, repeats):
    scores = np.zeros((repeats, len(y)))
    for seed, train, test in splits(y, groups, repeats):
        a, b = fold_features(blocks, train, test)
        scores[seed, test] = HEADS[head]().fit(a, y[train]).predict_proba(b)[:, 1]
    return scores


def bootstrap(y, score, groups, n=1000, other=None):
    """95% interval of the AUC (or AUC difference), resampling patients."""
    rng, members = np.random.default_rng(0), pd.Series(range(len(y))).groupby(groups).indices
    ids, values = list(members), []
    for _ in range(n):
        i = np.concatenate([members[g] for g in rng.choice(ids, len(ids))])
        if 0 < y[i].sum() < len(i):
            v = roc_auc_score(y[i], score[i])
            values.append(v - roc_auc_score(y[i], other[i]) if other is not None else v)
    return np.percentile(values, [2.5, 97.5])


def feature_sets(data):
    hand = data[HAND].to_numpy(float)
    sets = {
        "volume": hand[:, [HAND.index("log_volume")]],
        "volume+growth": hand[:, [HAND.index(c) for c in HAND[:4]]],
        "handcrafted": hand,
    }
    sets = {k: [v] for k, v in sets.items()}
    for encoder in ENCODERS:
        now, delta = embeddings(data, encoder)
        sets[encoder] = [now, delta]
        sets[f"{encoder}+handcrafted"] = [now, delta, hand]
    return sets


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", default="next_scan")
    parser.add_argument("--heads", nargs="+", default=list(HEADS))
    parser.add_argument("--repeats", type=int, default=10)
    args = parser.parse_args()
    data, y = task(samples(), args.task)
    data, groups = data.reset_index(drop=True), data.patient.to_numpy()
    print(f"{args.task}: {len(y)} samples, {y.sum()} events, {len(set(groups))} patients, "
          f"{len(set(groups[y == 1]))} with events", flush=True)
    results, predictions = [], data[["key", "patient", "lesion", "scan"]].assign(y=y)
    for head in args.heads:
        for name, blocks in feature_sets(data).items():
            scores = out_of_fold(blocks, y, groups, head, args.repeats)
            # Scores of different folds are pooled within a repeat, then averaged over repeats.
            aucs = [roc_auc_score(y, s) for s in scores]
            mean = scores.mean(0)
            low, high = bootstrap(y, mean, groups)
            results.append({
                "task": args.task, "head": head, "features": name,
                "auc": np.mean(aucs), "auc_sd_over_splits": np.std(aucs),
                "ci_low": low, "ci_high": high,
                "ap": np.mean([average_precision_score(y, s) for s in scores]),
                "prevalence": y.mean(),
            })
            predictions[f"{head}|{name}"] = mean
            print("{head:7s} {features:22s} AUC {auc:.3f} +-{auc_sd_over_splits:.3f} "
                  "[{ci_low:.2f}, {ci_high:.2f}] AP {ap:.3f}".format(**results[-1]), flush=True)
    tag = f"{args.task}_{'-'.join(args.heads)}"
    pd.DataFrame(results).to_csv(OUT / f"results_{tag}.csv", index=False)
    predictions.to_csv(OUT / f"predictions_{tag}.csv", index=False)
