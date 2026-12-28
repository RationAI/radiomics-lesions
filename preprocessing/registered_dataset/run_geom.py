import json
from concurrent.futures import ProcessPoolExecutor, as_completed

import paths
from geom import CACHE, fit_geometry


OUT = paths.WORK / "geometry"
OUT.mkdir(parents=True, exist_ok=True)


def job(p):
    o = OUT / f"{p}.json"
    if o.exists():
        return p
    e = json.loads((CACHE / f"exp__{p}.json").read_text())
    fx = [
        x["name"]
        for x in e["pairs"]
        if x.get("frac_diff") == 0
        and x["name"].startswith("MR")
        and "RTSTRUCT" not in x["name"]
    ]
    if not fx:  # incomplete export: fall back to the binarized folder's first MR
        fx = sorted(
            x["name"]
            for x in e["regs"]["_registered_using_binarized_MR"]
            if x["name"].startswith("MR 01") and "RTSTRUCT" not in x["name"]
        )
    r = fit_geometry(p, fx[0])
    o.write_text(
        json.dumps(
            {
                "patient": p,
                "fixed": fx[0],
                "best_corr": r[0][0],
                "second_corr": r[1][0] if len(r) > 1 else None,
                "key": [list(k) for k in r[0][1]],
                "affine": r[0][2].tolist(),
                "n_candidates": len(r),
            }
        )
    )
    return p


if __name__ == "__main__":
    names = sorted(
        f.name[5:-5]
        for f in CACHE.glob("exp__*.json")
        if "old_incomplete" not in f.name
    )
    with ProcessPoolExecutor(8) as ex:
        for f in as_completed([ex.submit(job, n) for n in names]):
            try:
                print("ok", f.result(), flush=True)
            except Exception as e:
                print("ERROR", repr(e), flush=True)
    print("ALL DONE", flush=True)
