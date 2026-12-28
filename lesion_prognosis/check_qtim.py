"""Does the ported network find the annotated lesions? Never looks at outcomes."""

import numpy as np
import pandas as pd
import torch

from brain_resample import BRAIN
from embed_qtim import grow, network
from timeline import OUT


@torch.inference_mode()
def main():
    keys = np.load(BRAIN / "patches_key.npy")
    images, masks = (np.load(BRAIN / f"patches_{n}.npy", "r") for n in ("image", "mask"))
    nets, rows = [network(i) for i in range(5)], []
    for start in range(0, len(keys), 4):
        x, m = (torch.from_numpy(np.array(a[start:start + 4], np.float32))[:, None].cuda()
                for a in (images, masks))
        for name, y in {"as_is": x, "upside_down": x.flip(4)}.items():
            with torch.autocast("cuda", torch.bfloat16):
                logits = torch.stack([net(y).float() for net in nets]).mean(0)
            if name == "upside_down":
                logits = logits.flip(4)
            truth = m > 0.5
            near = grow((m > 0.1).float(), 5) > 0
            found, dims = (logits > 0) & near, (1, 2, 3, 4)
            dice = 2 * (found & truth).sum(dims) / (found.sum(dims) + truth.sum(dims)).clamp(min=1)
            hit = (found & (m > 0.1)).flatten(1).any(1)
            for k, d, h, v in zip(keys[start:start + 4], dice.tolist(), hit.tolist(),
                                  m.sum(dims).tolist(), strict=True):
                rows.append({"key": k, "view": name, "dice": d, "found": h, "mm3": v})
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "qtim_dice.csv", index=False)
    table["scan"] = np.where(table.key.str.endswith("plan"), "plan", "follow-up")
    table["size"] = pd.cut(table.mm3, [0, 100, 500, 2000, 1e6])
    show = {"n": ("dice", "size"), "median_dice": ("dice", "median"), "mean_dice": ("dice", "mean"),
            "found": ("found", "mean")}
    for by in ("view", ["view", "scan"], ["view", "size"]):
        print(table.groupby(by, observed=True).agg(**show).round(2).to_string(), "\n")


if __name__ == "__main__":
    main()
