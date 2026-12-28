"""128 mm patches at 1 mm centred on each lesion, and on the mirrored healthy side."""

import numpy as np
import pandas as pd
from brain_resample import BRAIN, scan_id
from dataset import samples, usable_scans
from timeline import OUT


SIDE = 128


def cut(volume, centre, fill=0):
    """Patch whose voxel SIDE // 2 is at `centre`; outside the scan is background."""
    start = np.rint(centre).astype(int) - SIDE // 2
    low, high = np.maximum(start, 0), np.minimum(start + SIDE, volume.shape)
    out = np.full((SIDE,) * 3, fill, np.float16)
    if (high > low).all():
        a, b = low - start, high - start
        out[a[0]:b[0], a[1]:b[1], a[2]:b[2]] = volume[
            low[0]:high[0], low[1]:high[1], low[2]:high[2]]
    return out


def main():
    data, scans = samples(), usable_scans()
    scans = scans[scans.key.isin({*data.key, *data.plan_key})]
    opposite = pd.read_csv(OUT / "opposite.csv").set_index("key")
    parts = {"key": [], "image": [], "mask": [], "opposite": []}
    quality = []
    for _, rows in scans.groupby("mr"):
        rows = rows.to_dict("records")
        name = scan_id(rows[0])
        volume = np.load(BRAIN / "prepared" / f"{name}.npy")
        brain = np.load(BRAIN / "masks" / f"{name}.npy")
        with np.load(BRAIN / f"{name}.npz") as file:
            origin = file["affine"][:3, 3]
            for row in rows:
                key = row["key"]
                box, inside = file[f"{key}|box"], file[f"{key}|mask"].astype(np.float32)
                mask = np.zeros(volume.shape, np.float16)
                where = tuple(slice(*b) for b in box)
                mask[where] = inside
                centre = box.mean(1) - 0.5
                mirrored = opposite.loc[key, [f"opposite_{a}" for a in "xyz"]].to_numpy(float)
                mirrored = np.rint(mirrored - origin) + [1, 0, 0]  # the flip moves voxel 63 to 64
                parts["key"].append(key)
                parts["image"].append(cut(volume, centre))
                parts["mask"].append(cut(mask, centre))
                parts["opposite"].append(cut(volume, mirrored)[::-1])
                quality.append({
                    "key": key, "brain_litres": brain.sum() / 1e6,
                    "lesion_in_brain": float((inside * brain[where]).sum() / inside.sum()),
                    "mask_kept": float(parts["mask"][-1].sum(dtype=float) / inside.sum(dtype=float)),
                })
    for name in ("image", "mask", "opposite"):
        np.save(BRAIN / f"patches_{name}.npy", np.stack(parts[name]))
    np.save(BRAIN / "patches_key.npy", np.array(parts["key"]))
    quality = pd.DataFrame(quality)
    quality.to_csv(OUT / "brain_quality.csv", index=False)
    print(quality.describe().round(3).to_string())
    print(quality[(quality.lesion_in_brain < 0.9) | ~quality.brain_litres.between(0.9, 1.9)].to_string())


if __name__ == "__main__":
    main()
