"""Score Brain-Mets-Seg features: python evaluate_qtim.py <task> <linear|tabpfn|tabicl|controls>

Fixed before any score was seen. Embeddings are averaged over five orientations and the five
models are concatenated, then handled exactly like the other encoders (now + change since
plan, 16 components each, fitted in-fold).
lesion  (primary)    mean inside the lesion mask at strides 4, 8 and 16
deep    (secondary)  the AURORA recipe: two deepest levels, inside the mask and whole patch
"""

import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from dataset import HAND, samples, task
from embed_qtim import FOLDER
from evaluate import bootstrap, out_of_fold
from qtim import FILTERS


BOOK = ["n_lesions", "cavity", "days_since_plan", "days_since_prev", "had_psp"]


def columns(levels, whole):
    """Each level is stored as (inside the mask, whole patch)."""
    out, start = [], 0
    for level, f in enumerate(FILTERS):
        if level in levels:
            out.append(np.arange(start, start + f * (2 if whole else 1)))
        start += 2 * f
    return np.concatenate(out)


RECIPES = {"lesion": columns((2, 3, 4), False), "deep": columns((4, 5), True)}


def blocks(data, variant, recipe, flips=slice(None), models=slice(None)):
    with np.load(FOLDER / f"{variant}.npz") as file:
        index, x = {k: i for i, k in enumerate(file["key"])}, file["x"]
    x = x[:, flips][:, :, models][..., RECIPES[recipe]].mean(1)
    x = x.reshape(len(x), -1)
    now = x[[index[k] for k in data.key]]
    return [now, now - x[[index[k] for k in data.plan_key]]]


def main(name, head):
    warnings.filterwarnings("ignore")
    data, y = task(samples(), name)
    data = data.reset_index(drop=True)
    groups, hand = data.patient.to_numpy(), data[HAND].to_numpy(float)
    rows, kept = [], data[["key", "patient", "lesion", "scan"]].assign(y=y)
    fit, repeats = ("linear", 10) if head in ("linear", "controls") else (head, 5)

    def show(label, x, reference=None, n=repeats):
        scores = out_of_fold(x, y, groups, fit, n)
        s = scores.mean(0)
        low, high = bootstrap(y, s, groups)
        rows.append({
            "task": name, "head": fit, "features": label, "ci_low": low, "ci_high": high,
            "auc": np.mean([roc_auc_score(y, r) for r in scores]),
            "auc_averaged": roc_auc_score(y, s),
            "ap": np.mean([average_precision_score(y, r) for r in scores]),
        })
        line = f"{name} {fit:7s} {label:28s} {rows[-1]['auc']:.3f} avg {rows[-1]['auc_averaged']:.3f}"
        line += f" [{low:.2f}, {high:.2f}] AP {rows[-1]['ap']:.3f}"
        if reference is not None:
            a, b = bootstrap(y, reference, groups, other=s)
            line += f" | lesion site minus this [{a:+.2f}, {b:+.2f}]"
        print(line, flush=True)
        kept[label] = s
        return s

    if head == "controls":
        for recipe in RECIPES:
            base = show(f"{recipe} intact", blocks(data, "intact", recipe))
            for variant in ("opposite", "erased", "lesion_only", "untrained"):
                show(f"{recipe} {variant}", blocks(data, variant, recipe), base)
            for i in range(5):
                show(f"{recipe} orientation {i}", blocks(data, "intact", recipe, [i]), n=5)
            for i in range(5):
                show(f"{recipe} model {i}", blocks(data, "intact", recipe, models=[i]), n=5)
    else:
        show("no image (bookkeeping)", [data[BOOK].to_numpy(float)])
        show("handcrafted", [hand])
        for recipe in RECIPES:
            x = blocks(data, "intact", recipe)
            show(f"qtim {recipe}", x)
            show(f"qtim {recipe}+handcrafted", [*x, hand])
    pd.DataFrame(rows).to_csv(FOLDER / f"results_{name}_{head}.csv", index=False)
    kept.to_csv(FOLDER / f"predictions_{name}_{head}.csv", index=False)


if __name__ == "__main__":
    main(*sys.argv[1:])
