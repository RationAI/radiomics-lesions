"""Whole scans and lesion masks on a 1 mm RAS grid, for encoders that expect a brain-only scan."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from dataset import samples, usable_scans
from scipy import ndimage as ndi
from timeline import OUT
from torch.nn import functional as F


BRAIN = OUT / "brain_1mm"


def scan_id(row):
    return f"{row['patient']}_{row['scan']}"


def load(rows):
    def read(path):
        file = nib.load(path)
        return np.asarray(file.dataobj).astype(np.float32), file.affine

    return rows, *read(rows[0]["mr"]), [read(r["mask"])[0] for r in rows]


@torch.inference_mode()
def resample(data, spacing, matrix, offset, size):
    """Gaussian anti-aliasing, then linear interpolation at output index -> source voxel."""
    x = torch.from_numpy(data).cuda()[None, None]
    for axis, zoom in enumerate(spacing):
        if zoom < 1:
            sigma = 0.42 * np.sqrt(zoom**-2 - 1)
            radius = int(np.ceil(3 * sigma))
            t = torch.arange(-radius, radius + 1, device="cuda", dtype=torch.float32)
            kernel = torch.exp(-0.5 * (t / sigma) ** 2)
            shape, pad = [1] * 5, [0] * 3
            shape[2 + axis], pad[axis] = len(t), radius
            x = F.conv3d(x, (kernel / kernel.sum()).view(shape), padding=pad)
    n = torch.tensor(data.shape, device="cuda", dtype=torch.float32)
    matrix, offset = (torch.tensor(a, device="cuda", dtype=torch.float32) for a in (matrix, offset))
    axes = [torch.arange(int(k), device="cuda", dtype=torch.float32) for k in size]
    grid = torch.stack(torch.meshgrid(*axes, indexing="ij"), -1) @ matrix.T + offset
    grid = (2 * grid / (n - 1) - 1).flip(-1)[None]
    return F.grid_sample(x, grid, align_corners=True)[0, 0].cpu().numpy()


def run(loaded):
    rows, image, affine, masks = loaded
    corners = np.array(np.meshgrid(*[[-0.5, n - 0.5] for n in image.shape])).reshape(3, -1).T
    world = nib.affines.apply_affine(affine, corners)
    low, high = world.min(0), world.max(0)
    size = np.ceil(high - low).astype(int)
    grid = np.eye(4)
    grid[:3, 3] = low + 0.5
    to_voxel = np.linalg.solve(affine, grid)
    args = nib.affines.voxel_sizes(affine), to_voxel[:3, :3], to_voxel[:3, 3], size
    out = {"image": np.rint(resample(image, *args)).astype(np.int16), "affine": grid}
    for row, mask in zip(rows, masks, strict=True):
        # Occupancy (0-1) is kept so lesions smaller than a few voxels do not vanish.
        mask = resample(mask, *args)
        box = ndi.find_objects((mask > 0.01).astype(np.uint8))[0]
        out[f"{row['key']}|box"] = np.array([[s.start, s.stop] for s in box])
        out[f"{row['key']}|mask"] = mask[box].astype(np.float16)
    np.savez(BRAIN / f"{scan_id(rows[0])}.npz", **out)


if __name__ == "__main__":
    BRAIN.mkdir(exist_ok=True)
    Path(BRAIN / ".gitignore").write_text("*\n")
    data, scans = samples(), usable_scans()
    scans = scans[scans.key.isin({*data.key, *data.plan_key})]
    groups = [g.to_dict("records") for _, g in scans.groupby("mr")]
    groups = [g for g in groups if not (BRAIN / f"{scan_id(g[0])}.npz").exists()]
    print(len(groups), "scans", flush=True)
    size = 6  # scans in memory at once
    with ThreadPoolExecutor(size) as pool:
        waiting = [pool.submit(load, g) for g in groups[:size]]
        rest = iter(groups[size:])
        while waiting:
            run(waiting.pop(0).result())
            if (g := next(rest, None)) is not None:
                waiting.append(pool.submit(load, g))
    print("done")
