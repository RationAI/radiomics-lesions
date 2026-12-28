"""Compare registration quality of _registered vs _registered_using_binarized_MR against the shared fixed scan."""

import json
import re
from concurrent.futures import ProcessPoolExecutor, as_completed

import nibabel as nib
import numpy as np
import paths


EXP = paths.EXPORT
CACHE = paths.CACHE
REGS = ("_registered", "_registered_using_binarized_MR")
MR_RE = re.compile(r"^MR \d+ .*(?<!RTSTRUCT)_registered\.nii$")


def load(p, s=3):
    return np.asarray(nib.load(p).dataobj[::s, ::s, ::s], dtype=np.float32)


def headmask(d):
    nz = d[d > 0]
    return d > (0.1 * np.percentile(nz, 99)) if nz.size else d > 0


def metrics(fixed, moving):
    fm, mm = headmask(fixed), headmask(moving)
    both = fm & mm
    a, b = fixed[both], moving[both]
    ncc = float(np.corrcoef(a, b)[0, 1]) if a.size > 10 else float("nan")
    # mutual information (32 bins)
    h, _, _ = np.histogram2d(a, b, bins=32)
    p = h / h.sum()
    px, py = p.sum(1), p.sum(0)
    nz = p > 0
    mi = float((p[nz] * np.log(p[nz] / (px[:, None] * py[None, :])[nz])).sum())
    dice = float(2 * both.sum() / max(1, fm.sum() + mm.sum()))
    return {"ncc": ncc, "mi": mi, "head_dice": dice}


def patient(name):
    out = CACHE / f"reg__{name}.json"
    if out.exists():
        return name
    e = json.load(open(CACHE / f"exp__{name}.json"))
    mrs = sorted(
        f["name"]
        for f in e["regs"].get(REGS[0], [])
        if "RTSTRUCT" not in f["name"] and f["name"].startswith("MR")
    )
    identical = {
        p["name"] for p in e["pairs"] if p.get("frac_diff") == 0 and p["name"] in mrs
    }
    res = {"patient": name, "fixed": sorted(identical), "scans": {}}
    if len(identical) != 1:
        res["note"] = f"{len(identical)} MR scans identical in both folders"
    if not identical:
        out.write_text(json.dumps(res))
        return name
    fx = sorted(identical)[0]
    fixed = load(EXP / name / REGS[0] / fx)
    for m in mrs:
        if m == fx:
            continue
        r = {}
        for reg in REGS:
            p = EXP / name / reg / m
            if p.exists():
                r[reg] = metrics(fixed, load(p))
        res["scans"][m] = r
    out.write_text(json.dumps(res))
    return name


if __name__ == "__main__":
    names = sorted(f.name[5:-5] for f in CACHE.glob("exp__*.json"))
    with ProcessPoolExecutor(8) as ex:
        for f in as_completed([ex.submit(patient, n) for n in names]):
            try:
                f.result()
            except Exception as e:
                print("ERROR", repr(e), flush=True)
    print("ALL DONE", flush=True)
