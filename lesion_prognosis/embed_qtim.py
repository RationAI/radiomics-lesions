"""Frozen Brain-Mets-Seg features of every lesion, five models x five orientations.

python embed_qtim.py <variant> ...   variants: intact opposite erased lesion_only untrained
Fixed 128 mm field of view at 1 mm: nothing is resized to the lesion.
"""

import sys
from pathlib import Path

import numpy as np
import torch
from brain_resample import BRAIN
from embed import pool
from qtim import BrainMetsSeg
from timeline import OUT
from torch.nn import functional as F


FOLDER = OUT / "qtim"
FLIPS = [(), (2,), (3,), (2, 3), (4,)]
WEIGHTS = Path(torch.hub.get_dir()) / "checkpoints"


def network(index, trained=True):
    net = BrainMetsSeg(WEIGHTS / f"brain_mets_seg_{index}.npz")
    if not trained:
        torch.manual_seed(index)
        for layer in net.modules():
            if isinstance(layer, (torch.nn.Conv3d, torch.nn.ConvTranspose3d)):
                torch.nn.init.kaiming_normal_(layer.weight, a=0.01)
                torch.nn.init.zeros_(layer.bias)
            elif isinstance(layer, torch.nn.InstanceNorm3d):
                layer.reset_parameters()
    return net.cuda().eval()


def grow(mask, mm):
    for axis in range(3):
        size, pad = [1] * 3, [0] * 3
        size[axis], pad[axis] = 2 * mm + 1, mm
        mask = F.max_pool3d(mask, size, 1, pad)
    return mask


def change(image, mask, variant):
    """Same recipe as controls.py, on the 1 mm grid and inside the brain only."""
    if variant not in ("erased", "lesion_only"):
        return image
    dims, brain = (2, 3, 4), image != 0
    seed = (mask > 0.1).float()
    near = grow(seed, 2) > 0
    ring = (grow(seed, 8) > 0) & ~near & brain
    count = ring.sum(dims, True).clamp(min=1)
    mean = (image * ring).sum(dims, True) / count
    if variant == "lesion_only":
        return torch.where(near, image, mean)
    std = (((image - mean) ** 2 * ring).sum(dims, True) / count).sqrt()
    noise = F.avg_pool3d(torch.randn_like(image), 3, 1, 1)
    return torch.where(near & brain, mean + std * noise / noise.std(), image)


@torch.inference_mode()
def embed(variant, limit=None):
    keys = np.load(BRAIN / "patches_key.npy")[:limit]
    images = np.load(BRAIN / f"patches_{'opposite' if variant == 'opposite' else 'image'}.npy", "r")
    masks = np.load(BRAIN / "patches_mask.npy", "r")
    nets = [network(i, variant != "untrained") for i in range(5)]
    torch.manual_seed(0)
    out = []
    for start in range(0, len(keys), 4):
        image, mask = (torch.from_numpy(np.array(x[start:start + 4][: len(keys) - start], np.float32))
                       [:, None].cuda() for x in (images, masks))
        image = change(image, mask, variant)
        flips = []
        for axes in FLIPS:
            x, m = image.flip(axes), mask.flip(axes)
            with torch.autocast("cuda", torch.bfloat16):
                maps = [net.encode(x) for net in nets]
            flips.append(torch.stack([torch.cat([pool(f.float(), m) for f in y], 1) for y in maps], 1))
        out.append(torch.stack(flips, 1).cpu().numpy())
    return keys, np.concatenate(out)  # lesions x flips x models x (inside, global per level)


if __name__ == "__main__":
    FOLDER.mkdir(exist_ok=True)
    for name in sys.argv[1:]:
        keys, x = embed(name)
        np.savez(FOLDER / f"{name}.npz", key=keys, x=x)
        print(name, x.shape, bool(np.isfinite(x).all()), flush=True)
