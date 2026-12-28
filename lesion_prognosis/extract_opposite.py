"""Control crops from the same scans at the mirrored, lesion-free side of the head.

If these predict as well as the lesion crops, the signal belongs to the scan
(protocol, scanner, patient), not to the lesion or the tissue around it.
"""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from dataset import samples, usable_scans
from extract_crops import SPACING, sample
from timeline import OUT


OPPOSITE = OUT / "crops_opposite"


def run(rows):
    mr, out = nib.load(rows[0]["mr"]), []
    data = np.asarray(mr.dataobj)
    sub = data[::5, ::5, ::5].astype(np.float32)
    head = sub > 0.1 * np.percentile(sub, 99)
    low, high = np.percentile(sub[head], [0.5, 99.5])
    clipped = np.clip(sub[head], low, high)
    world = nib.affines.apply_affine(mr.affine, np.argwhere(head) * 5)
    zoom = float(mr.header.get_zooms()[0])
    sigma = max(0.0, 0.42 * np.sqrt((SPACING / zoom) ** 2 - 1)) if zoom < SPACING else 0
    for row in rows:
        centre = np.array([row[f"centre_{a}"] for a in "xyz"])
        level = world[np.abs(world[:, 2] - centre[2]) < 10]
        middle = np.percentile(level[:, 0], [2, 98]).mean()
        mirrored = centre * [-1, 1, 1] + [2 * middle, 0, 0]
        image = sample(data, mr.affine, mirrored, 1, sigma)
        z = (np.clip(image, low, high) - clipped.mean()) / clipped.std()
        # Flip left-right so the anatomy is oriented like the lesion crop.
        np.savez_compressed(OPPOSITE / f"{row['key']}.npz", image=z[::-1].astype(np.float16))
        out.append({"key": row["key"], "midline_distance": abs(centre[0] - middle),
                    "opposite_empty": float((image <= low).mean()),
                    **{f"opposite_{a}": c for a, c in zip("xyz", mirrored, strict=True)}})
    return out


if __name__ == "__main__":
    OPPOSITE.mkdir(exist_ok=True)
    Path(OPPOSITE / ".gitignore").write_text("*\n")
    data, scans = samples(), usable_scans()
    scans = scans[scans.key.isin({*data.key, *data.plan_key})]
    groups = [g.to_dict("records") for _, g in scans.groupby("mr")]
    groups.sort(key=lambda g: -Path(g[0]["mr"]).stat().st_size)
    with ProcessPoolExecutor(6) as pool:
        rows = [r for part in pool.map(run, groups) for r in part]
    pd.DataFrame(rows).to_csv(OUT / "opposite.csv", index=False)
    print(len(rows), "opposite-side crops")
