"""Dose-alignment sanity check: dose statistics inside lesion masks of every scan (targets on the plan MR should be ~Rx)."""

import json
from concurrent.futures import ProcessPoolExecutor, as_completed

import nibabel as nib
import numpy as np
import paths


EXP = paths.EXPORT
CACHE = paths.CACHE
REGS = ("_registered", "_registered_using_binarized_MR")


def patient(name):
    out = CACHE / f"dose__{name}.json"
    if out.exists():
        return name
    res = {"patient": name, "regs": {}}
    for reg in REGS:
        d = EXP / name / reg
        if not (d / "RTDOSE_registered.nii").exists():
            continue
        dose = np.asarray(nib.load(d / "RTDOSE_registered.nii").dataobj, np.float32)
        rows = []
        for m in sorted(d.glob("*RTSTRUCT*_registered.nii")):
            try:
                k = np.asarray(nib.load(m).dataobj) > 0
            except Exception as e:
                rows.append({"mask": m.name, "error": repr(e)})
                continue
            if k.shape != dose.shape:
                rows.append(
                    {"mask": m.name, "error": f"shape {k.shape} != dose {dose.shape}"}
                )
                continue
            v = dose[k]
            rows.append(
                {
                    "mask": m.name,
                    "n": int(k.sum()),
                    "mean": float(v.mean()) if v.size else None,
                    "min": float(v.min()) if v.size else None,
                    "max": float(v.max()) if v.size else None,
                    "d95": float(np.percentile(v, 5)) if v.size else None,
                }
            )
        idx = np.unravel_index(int(dose.argmax()), dose.shape)
        res["regs"][reg] = {
            "dmax": float(dose.max()),
            "argmax": [int(i) for i in idx],
            "shape": list(dose.shape),
            "masks": rows,
        }
    out.write_text(json.dumps(res))
    return name


if __name__ == "__main__":
    names = sorted(f.name[5:-5] for f in CACHE.glob("exp__*.json"))
    with ProcessPoolExecutor(6) as ex:
        for f in as_completed([ex.submit(patient, n) for n in names]):
            try:
                f.result()
            except Exception as e:
                print("ERROR", repr(e), flush=True)
    print("ALL DONE", flush=True)
