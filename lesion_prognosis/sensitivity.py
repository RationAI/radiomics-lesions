"""Does the AURORA result survive equally valid choices, and does it need trained weights?

python sensitivity.py embed <variant> ...   then   python sensitivity.py score <task>
"""

import sys
import warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from controls import FILE, grow, variants
from sklearn.metrics import roc_auc_score
from timeline import OUT
from torch.nn import functional as F


FOLDER = OUT / "sensitivity"
FLIPS = {"flip_lr": (2,), "flip_ap": (3,), "flip_both": (2, 3), "flip_si": (4,)}
ZOOMS = {"zoom_2x": 2, "zoom_4x": 4}
ERASED = {"erased_5mm": 5, "erased_10mm": 10}
UNTRAINED = {"untrained_0": 0, "untrained_1": 1, "untrained_2": 2}
OPPOSITE = {"opposite": (), **{f"opposite_{k}": v for k, v in FLIPS.items()}}
# "<mode>_<flip>" for the controls in controls.py, e.g. erased_flip_lr
MASKED = {f"{m}_{k}": (m, v) for m in ("erased", "lesion_only") for k, v in FLIPS.items()}
# Fixed 48 mm field of view at 0.5 mm: no resizing by lesion size.
FIXED = {"fixed": (), **{f"fixed_{k}": v for k, v in FLIPS.items()}}
VARIANTS = [*FLIPS, *ZOOMS, *ERASED, *UNTRAINED, *OPPOSITE, *FIXED]


def erase(image, mask, mm):
    near = grow(mask, mm) > 0.5
    ring = (grow(mask, mm + 6) > 0.5) & ~near
    count = ring.sum((2, 3, 4), True).clamp(min=1)
    mean = (image * ring).sum((2, 3, 4), True) / count
    std = (((image - mean) ** 2 * ring).sum((2, 3, 4), True) / count).sqrt()
    noise = F.avg_pool3d(torch.randn_like(image), 3, 1, 1)
    return torch.where(near, mean + std * noise / noise.std(), image)


@torch.inference_mode()
def embed(names):
    if any(n in OPPOSITE for n in names) and not all(n in OPPOSITE for n in names):
        raise ValueError("Embed opposite-side variants in a separate call")
    from dataset import samples
    from embed import Aurora

    FOLDER.mkdir(exist_ok=True)
    torch.manual_seed(0)
    data, models = samples(), {}
    keys = sorted({*data.key, *data.plan_key})
    for name in names:
        models[name] = Aurora()
        models[name].factor = ZOOMS.get(name, 3)
        models[name].fixed_mm = 48 if name in FIXED else None
        if name in UNTRAINED:
            torch.manual_seed(UNTRAINED[name])
            for layer in models[name].net.modules():
                if hasattr(layer, "reset_parameters"):
                    layer.reset_parameters()

    def read(key):
        with np.load(OUT / "crops" / f"{key}.npz") as crop:
            image, mask = crop["image"], crop["mask"]
        if names[0] in OPPOSITE:
            with np.load(OUT / "crops_opposite" / f"{key}.npz") as crop:
                image = crop["image"]
        return image.astype(np.float32), mask.astype(np.float32)

    out = {n: [] for n in names}
    with ThreadPoolExecutor(3) as threads:
        for start in range(0, len(keys), 8):
            batch = list(threads.map(read, keys[start : start + 8]))
            image, mask = (torch.from_numpy(np.stack(x))[:, None].cuda() for x in zip(*batch))
            for name, model in models.items():
                x, m = image, mask
                if name in MASKED:
                    mode, axes = MASKED[name]
                    x, m = variants(x, m)[mode]
                    x, m = x.flip(axes), m.flip(axes)
                axes = {**FLIPS, **OPPOSITE, **FIXED}.get(name)
                if axes:
                    x, m = x.flip(axes), m.flip(axes)
                if name in ERASED:
                    x = erase(x, m, ERASED[name])
                out[name].append(model(x, m).float().cpu().numpy())
    for name, parts in out.items():
        np.savez_compressed(FOLDER / f"{name}.npz", key=keys, x=np.concatenate(parts))


def load(data, name):
    with np.load(FOLDER / f"{name}.npz") as file:
        index, x = {k: i for i, k in enumerate(file["key"])}, file["x"]
    now = x[[index[k] for k in data.key]]
    return [now, now - x[[index[k] for k in data.plan_key]]]


def score(name):
    import evaluate
    from dataset import embeddings, samples, task

    warnings.filterwarnings("ignore")
    data, y = task(samples(), name)
    data = data.reset_index(drop=True)
    groups = data.patient.to_numpy()
    print(f"== {name}: {len(y)} samples, {y.sum()} events", flush=True)

    def show(label, blocks):
        s = evaluate.out_of_fold(blocks, y, groups, "linear", 6)
        low, high = evaluate.bootstrap(y, s.mean(0), groups, 500)
        auc = np.mean([roc_auc_score(y, r) for r in s])
        print(f"{label:28s} {auc:.3f} [{low:.2f}, {high:.2f}]", flush=True)

    base = [*embeddings(data, "aurora")]
    show("as reported", base)
    for variant in VARIANTS:
        if (FOLDER / f"{variant}.npz").exists():
            show(variant, load(data, variant))
    reduce, linear = evaluate.reduce, evaluate.linear
    for k in (4, 8, 32):
        evaluate.reduce = lambda a, b, k=k: reduce(a, b, k)
        show(f"PCA {k} components", base)
    evaluate.reduce = reduce
    from sklearn.linear_model import LogisticRegression

    for c in (0.001, 0.1, 1.0):
        evaluate.HEADS["linear"] = lambda c=c: LogisticRegression(
            C=c, class_weight="balanced", max_iter=5000)
        show(f"regularisation C={c}", base)
    evaluate.HEADS["linear"] = linear


def flips(name):
    """Average embeddings over five orientations, for the lesion site and each control."""
    from dataset import embeddings, samples, task
    from evaluate import bootstrap, out_of_fold

    warnings.filterwarnings("ignore")
    data, y = task(samples(), name)
    data = data.reset_index(drop=True)
    groups, results = data.patient.to_numpy(), {}
    with np.load(FILE) as file:
        index = {k: i for i, k in enumerate(file["key"])}
        i, j = ([index[k] for k in data[c]] for c in ("key", "plan_key"))
        first = {m: [file[m][i], file[m][i] - file[m][j]] for m in ("erased", "lesion_only")}
    first |= {"intact": [*embeddings(data, "aurora")], "opposite": load(data, "opposite"),
              "fixed": load(data, "fixed")}
    print(f"== {name}: {len(y)} samples, {y.sum()} events")
    for mode in ("intact", "erased", "lesion_only", "opposite", "fixed"):
        prefix = "" if mode == "intact" else f"{mode}_"
        sets = [first[mode], *(load(data, prefix + k) for k in FLIPS)]
        single = [roc_auc_score(y, out_of_fold(b, y, groups, "linear", 5).mean(0)) for b in sets]
        average = [np.mean([b[n] for b in sets], 0) for n in (0, 1)]
        s = results[mode] = out_of_fold(average, y, groups, "linear", 10).mean(0)
        low, high = bootstrap(y, s, groups)
        line = f"{mode:12s} averaged {roc_auc_score(y, s):.3f} [{low:.2f}, {high:.2f}]"
        if mode != "intact":
            a, b = bootstrap(y, results["intact"], groups, other=s)
            line += f"  intact minus this [{a:+.2f}, {b:+.2f}]"
        print(line, "| single orientations", np.round(single, 2).tolist(), "mean", round(np.mean(single), 3))


if __name__ == "__main__":
    if sys.argv[1] == "embed":
        embed(sys.argv[2:])
    else:
        {"score": score, "flips": flips}[sys.argv[1]](sys.argv[2])
