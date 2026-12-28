"""Where does the AURORA signal come from? Re-embed crops with parts of the evidence removed.

intact        the published pipeline
lesion_only   everything further than 2 mm from the lesion replaced by a flat background
erased        lesion (+2 mm) replaced by noise like its surroundings; zoom and pooling still
              follow the lesion mask, so size and shape can leak through
erased_blind  as erased, but zoom and pooling use a fixed 10 mm ball: only context is left
outline       binary mask instead of MRI: size and shape, no intensities
"""

import sys
import warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from timeline import OUT
from torch.nn import functional as F


VARIANTS = ["intact", "lesion_only", "erased", "erased_blind", "outline"]
FILE = OUT / "embeddings_aurora_controls.npz"


def grow(mask, mm):
    k = int(2 * mm) * 2 + 1
    for size in ((k, 1, 1), (1, k, 1), (1, 1, k)):  # same as a k**3 box, much faster
        mask = F.max_pool3d(mask, size, 1, tuple(n // 2 for n in size))
    return mask


def variants(image, mask):
    near = grow(mask, 2) > 0.5
    ring = (grow(mask, 8) > 0.5) & ~near
    count = ring.sum((2, 3, 4), True).clamp(min=1)
    mean = (image * ring).sum((2, 3, 4), True) / count
    std = (((image - mean) ** 2 * ring).sum((2, 3, 4), True) / count).sqrt()
    noise = F.avg_pool3d(torch.randn_like(image), 3, 1, 1)
    noise = mean + std * noise / noise.std()
    axis = torch.arange(160, device=image.device) - 79.5
    ball = (axis[:, None, None] ** 2 + axis[:, None] ** 2 + axis**2 <= 400).float()
    ball = ball.expand_as(mask).contiguous()
    erased = torch.where(near, noise, image)
    return {
        "lesion_only": (torch.where(near, image, mean), mask),
        "erased": (erased, mask),
        "erased_blind": (erased, ball),
        "outline": (mask * 3 - 0.5, mask),
    }


@torch.inference_mode()
def embed():
    from dataset import samples
    from embed import Aurora

    torch.manual_seed(0)
    data, model = samples(), Aurora()
    files = [OUT / "crops" / f"{k}.npz" for k in sorted({*data.key, *data.plan_key})]

    def read(file):
        with np.load(file) as crop:
            return crop["image"].astype(np.float32), crop["mask"].astype(np.float32)

    out = {v: [] for v in VARIANTS[1:]}
    with ThreadPoolExecutor(8) as threads:
        for start in range(0, len(files), 8):
            batch = list(threads.map(read, files[start : start + 8]))
            image, mask = (torch.from_numpy(np.stack(x))[:, None].cuda() for x in zip(*batch))
            for name, pair in variants(image, mask).items():
                out[name].append(model(*pair).float().cpu().numpy())
    np.savez_compressed(FILE, key=[f.stem for f in files],
                        **{k: np.concatenate(v) for k, v in out.items()})


def score(name):
    from dataset import samples, task
    from evaluate import bootstrap, out_of_fold

    warnings.filterwarnings("ignore")
    data, y = task(samples(), name)
    data = data.reset_index(drop=True)
    groups, lines = data.patient.to_numpy(), [f"== {name}: {len(y)} samples, {y.sum()} events"]
    with np.load(FILE) as file:
        index = {k: i for i, k in enumerate(file["key"])}
        x = {v: file[v] for v in VARIANTS[1:]}
    with np.load(OUT / "embeddings_aurora.npz") as file:
        place = {k: i for i, k in enumerate(file["key"])}
        x = {"intact": file["x"][[place[k] for k in index]]} | x
    i, j = ([index[k] for k in data[c]] for c in ("key", "plan_key"))
    sets = {v: [x[v][i], x[v][i] - x[v][j]] for v in VARIANTS}
    sets["intact, inside mask"] = [np.c_[e[:, :128], e[:, 256:512]] for e in sets["intact"]]
    sets["intact, this scan only"] = sets["intact"][:1]
    sets["intact, change only"] = sets["intact"][1:]
    book = ["n_lesions", "cavity", "days_since_plan", "days_since_prev", "had_psp"]
    sets["bookkeeping, no image"] = [data[book].to_numpy(float)]
    reference = None
    for label, blocks in sets.items():
        s = out_of_fold(blocks, y, groups, "linear", 10)
        auc, mean = np.mean([roc_auc_score(y, r) for r in s]), s.mean(0)
        low, high = bootstrap(y, mean, groups)
        line = f"{label:24s} AUC {auc:.3f} [{low:.2f}, {high:.2f}]"
        if reference is None:
            reference = mean
        else:
            a, b = bootstrap(y, reference, groups, other=mean)
            line += f"   intact minus this [{a:+.2f}, {b:+.2f}]"
        lines.append(line)
    return "\n".join(lines)


if __name__ == "__main__":
    if sys.argv[1] == "embed":
        embed()
    else:
        print(score(sys.argv[1]))
