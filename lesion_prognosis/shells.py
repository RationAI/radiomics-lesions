"""Interpretable check: intensity and texture in shells around the lesion margin."""

import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from dataset import OUT, samples, task
from evaluate import bootstrap, out_of_fold
from scipy import ndimage as ndi
from sklearn.metrics import roc_auc_score


SHELLS = {"inside": (-99, 0), "0-2mm": (0, 2), "2-5mm": (2, 5), "5-10mm": (5, 10), "10-15mm": (10, 15)}


def measure(key):
    with np.load(OUT / "crops" / f"{key}.npz") as crop:
        image, mask = crop["image"].astype(np.float32)[::2, ::2, ::2], crop["mask"][::2, ::2, ::2]
    with np.load(OUT / "crops_opposite" / f"{key}.npz") as crop:
        other = crop["image"].astype(np.float32)[::2, ::2, ::2]
    if not mask.any():
        return {"key": key}
    distance = ndi.distance_transform_edt(~mask)  # 1 mm voxels
    distance[mask] = -1
    row = {"key": key}
    for name, (low, high) in SHELLS.items():
        shell = (distance > low) & (distance <= high)
        a, b = image[shell], other[shell]
        row[f"{name} mean"] = a.mean() - np.median(b)  # brighter than the healthy side
        row[f"{name} dark"] = np.percentile(a, 10) - np.percentile(b, 10)
        row[f"{name} bright"] = np.percentile(a, 90) - np.percentile(b, 90)
        row[f"{name} spread"] = a.std() - b.std()
    return row


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    data, y = task(samples(), "next_event")
    data = data.reset_index(drop=True)
    groups = data.patient.to_numpy()
    with ProcessPoolExecutor(5) as pool:
        table = pd.DataFrame(pool.map(measure, sorted({*data.key, *data.plan_key}))).set_index("key")
    now = table.loc[data.key].reset_index(drop=True)
    change = now - table.loc[data.plan_key].reset_index(drop=True)
    follow = (data.scan != "plan").to_numpy()
    print("univariate AUC: now (all) / change since plan (follow-ups)")
    for c in table:
        print(f"{c:16s} {roc_auc_score(y, now[c].fillna(0)):.2f} "
              f"{roc_auc_score(y[follow], change[c].fillna(0)[follow]):.2f}")
    outside = [c for c in table if not c.startswith("inside")]
    inside = [c for c in table if c.startswith("inside")]
    for name, columns in {"all shells": list(table), "outside only": outside, "inside only": inside}.items():
        s = out_of_fold([now[columns].to_numpy(), change[columns].to_numpy()], y, groups, "linear", 10).mean(0)
        print(f"{name:14s} AUC {roc_auc_score(y, s):.3f} {bootstrap(y, s, groups).round(2)}"
              f" | follow-ups {roc_auc_score(y[follow], s[follow]):.3f}")
