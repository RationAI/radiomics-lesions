"""Cut lesion-centred 80 mm crops (0.5 mm, RAS) and measure handcrafted features.

Each crop is centred on the lesion mask of its own scan, so residual registration
error between scans does not move the lesion inside the crop.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from timeline import OUT, load


SIZE, SPACING = 160, 0.5
CROPS = OUT / "crops"


def sample(data, affine, centre, order, sigma=0.0):
    """Resample a (SIZE,)*3 RAS cube around a world-space centre."""
    target = np.diag([SPACING] * 3 + [1.0])
    target[:3, 3] = centre - SPACING * (SIZE - 1) / 2
    to_voxel = np.linalg.solve(affine, target)
    corners = np.array(np.meshgrid(*[[0, SIZE - 1]] * 3)).reshape(3, -1)
    box = to_voxel[:3, :3] @ corners + to_voxel[:3, 3:]
    low = np.clip(np.floor(box.min(1)).astype(int) - 4, 0, None)
    high = np.minimum(np.ceil(box.max(1)).astype(int) + 5, data.shape)
    block = np.asarray(data[tuple(map(slice, low, high))], dtype=np.float32)
    if sigma > 0:
        block = ndi.gaussian_filter(block, sigma)
    return ndi.affine_transform(
        block, to_voxel[:3, :3], to_voxel[:3, 3] - low,
        output_shape=(SIZE,) * 3, order=order, cval=0.0, prefilter=False,
    )


def measure(image, mask, dose):
    """Size, shape, contrast-to-surroundings, texture and dose statistics."""
    voxel = SPACING**3
    inside = ndi.distance_transform_edt(mask) * SPACING
    outside = ndi.distance_transform_edt(~mask) * SPACING
    ring = (outside > 3) & (outside <= 10) & (image > 0)
    rim, core = mask & (inside <= 2), mask & (inside > 2)
    values = image[mask]
    reference = np.median(image[ring]) if ring.any() else np.nan
    points = np.argwhere(mask)
    eigen = np.sqrt(np.maximum(np.linalg.eigvalsh(np.cov(points.T)), 1e-6))
    volume = mask.sum() * voxel
    area = np.linalg.norm(np.gradient(ndi.gaussian_filter(mask * 1.0, 1)), axis=0)
    area = area.sum() * SPACING**2
    out = {
        "volume": volume,
        "extent": np.ptp(points, 0).max() * SPACING,
        "thickness": inside.max(),
        "sphericity": np.pi ** (1 / 3) * (6 * volume) ** (2 / 3) / area,
        "elongation": eigen[1] / eigen[2],
        "flatness": eigen[0] / eigen[2],
        "components": ndi.label(mask)[1],
        "mean_ratio": values.mean() / reference,
        "p10_ratio": np.percentile(values, 10) / reference,
        "p90_ratio": np.percentile(values, 90) / reference,
        "cv": values.std() / values.mean(),
        "rim_core": image[rim].mean() / image[core].mean() if core.any() else 1.0,
        "enhancing": (values > 1.3 * reference).mean(),
        "hypointense": (values < 0.8 * reference).mean(),
        "ring_cv": image[ring].std() / reference if ring.any() else np.nan,
        "gradient": np.linalg.norm(np.gradient(image), axis=0)[rim].mean() / reference,
    }
    if dose is not None:
        d = dose[mask]
        out |= {
            "dose_mean": d.mean(), "dose_d98": np.percentile(d, 2),
            "dose_d2": np.percentile(d, 98), "dose_ring": dose[ring].mean(),
            "dose_v12": (dose > 12).sum() * voxel / 1000,
        }
    return out


def run_patient(rows):
    out, first = [], rows[0]
    dose_image = nib.load(first["dose"]) if Path(first["dose"]).exists() else None
    for mr_path in sorted({r["mr"] for r in rows}):
        mr = nib.load(mr_path)
        data = np.asarray(mr.dataobj)  # one sequential read; mmap is slow on NFS
        sub = data[::5, ::5, ::5].astype(np.float32)
        head = sub[sub > 0.1 * np.percentile(sub, 99)]
        low, high = np.percentile(head, [0.5, 99.5])
        clipped = np.clip(head, low, high)
        zoom = float(mr.header.get_zooms()[0])
        sigma = max(0.0, 0.42 * np.sqrt((SPACING / zoom) ** 2 - 1)) if zoom < SPACING else 0
        for row in (r for r in rows if r["mr"] == mr_path):
            seg_image = nib.load(row["mask"])
            seg = np.asarray(seg_image.dataobj)
            record = {"key": row["key"], "zoom": zoom, "mask_voxels": int(seg.sum())}
            record["geometry_ok"] = seg.shape == data.shape and np.allclose(
                seg_image.affine, mr.affine, atol=1e-3
            )
            if not record["mask_voxels"] or not record["geometry_ok"]:
                out.append(record)
                continue
            boxes = ndi.find_objects(seg.astype(np.uint8))[0]
            centre = np.array([(s.start + s.stop - 1) / 2 for s in boxes])
            centre = nib.affines.apply_affine(mr.affine, centre)
            image = sample(data, mr.affine, centre, 1, sigma)
            mask = sample(seg, mr.affine, centre, 1, sigma) >= 0.5
            dose = None
            if dose_image is not None:
                dose = sample(dose_image.dataobj, dose_image.affine, centre, 1)
            record |= {f"centre_{a}": c for a, c in zip("xyz", centre, strict=True)}
            record["native_volume"] = record["mask_voxels"] * zoom**3
            record["crop_empty"] = float((image <= low).mean())
            record["lesion_empty"] = float((image[mask] <= low).mean()) if mask.any() else 1.0
            if mask.sum() >= 8:
                record |= measure(image, mask, dose)
            z = (np.clip(image, low, high) - clipped.mean()) / clipped.std()
            np.savez_compressed(
                CROPS / f"{row['key']}.npz", image=z.astype(np.float16), mask=mask,
                dose=np.zeros(0) if dose is None else dose.astype(np.float16),
            )
            out.append(record)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--patients", nargs="*")
    args = parser.parse_args()
    CROPS.mkdir(parents=True, exist_ok=True)
    table = load()
    if args.patients:
        table = table[table.patient.isin(args.patients)]
    groups = [g.to_dict("records") for _, g in table.groupby("patient")]
    # Largest first keeps the pool busy to the end.
    groups.sort(key=lambda g: -Path(g[0]["mr"]).stat().st_size * len(g))
    records = []
    with ProcessPoolExecutor(args.workers) as pool:
        for i, result in enumerate(pool.map(run_patient, groups), 1):
            records += result
            print(f"{i}/{len(groups)} {result[0]['key']}", flush=True)
    merged = table.merge(pd.DataFrame(records), on="key", how="left")
    merged.to_csv(OUT / ("scans_test.csv" if args.patients else "scans.csv"), index=False)
