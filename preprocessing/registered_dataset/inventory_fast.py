"""Same output as inventory.py's exp__ cache, but parallel per file and with cheap statistics (for huge grids)."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor

import nibabel as nib
import numpy as np
from inventory import CACHE, EXP, REGS, pair_diff


def nifti(p):
    try:
        img = nib.load(p)
        hdr = img.header
        d = np.asarray(img.dataobj)
        isint = d.dtype.kind in "iu"
        nz = d != 0
        sub = d[::2, ::2, ::2]
        info = {
            "name": p.name,
            "shape": list(d.shape),
            "stored_dtype": str(img.get_data_dtype()),
            "array_dtype": str(d.dtype),
            "zooms": [float(z) for z in hdr.get_zooms()],
            "affine": img.affine.round(4).tolist(),
            "qform_code": int(hdr["qform_code"]),
            "sform_code": int(hdr["sform_code"]),
            "scl_slope": float(hdr["scl_slope"]),
            "scl_inter": float(hdr["scl_inter"]),
            "n_nonfinite": 0 if isint else int((~np.isfinite(d)).sum()),
            "min": float(d.min()),
            "max": float(d.max()),
            "mean": float(d.mean(dtype=np.float64)),
            "nonzero_frac": float(nz.mean()),
            "n_nonzero": int(nz.sum()),
            "n_negative": int((d < 0).sum()) if d.dtype.kind != "u" else 0,
            "size_bytes": p.stat().st_size,
            "integer_valued": True
            if isint
            else bool(np.all(np.mod(sub[np.isfinite(sub)], 1) == 0)),
            "approx_stats": True,
        }
        if isint:
            lo = int(d.min())
            bc = np.bincount((d.ravel().astype(np.int64) - lo) if lo < 0 else d.ravel())
            u = np.nonzero(bc)[0] + min(lo, 0)
            info["n_unique"] = int(u.size)
            info["unique_head"] = u[:8].tolist()
        else:
            us = np.unique(sub)
            info["n_unique"] = int(us.size)
            info["unique_head"] = us[:8].tolist()
        if nz.any():
            sz = sub[sub != 0]
            info["nz_pct"] = (
                np.percentile(sz, [0.5, 1, 50, 99, 99.5]).tolist() if sz.size else []
            )
            lo_hi = []
            for i in range(3):
                proj = np.nonzero(nz.any(axis=tuple(j for j in range(3) if j != i)))[0]
                lo_hi.append((int(proj[0]), int(proj[-1])))
            info["bbox_nz"] = [[a for a, _ in lo_hi], [b for _, b in lo_hi]]
            info["border_nonzero"] = int(
                nz[0].sum()
                + nz[-1].sum()
                + nz[:, 0].sum()
                + nz[:, -1].sum()
                + nz[:, :, 0].sum()
                + nz[:, :, -1].sum()
            )
        return info
    except Exception as e:
        return {"name": p.name, "error": repr(e)}


if __name__ == "__main__":
    names = sys.argv[1:]
    with ProcessPoolExecutor(6) as ex:  # up to ~6 GB per worker on 1024^3 grids
        for name in names:
            if (CACHE / f"exp__{name}.json").exists():
                continue
            pdir = EXP / name
            jobs = {
                reg: [
                    ex.submit(nifti, p)
                    for p in sorted((pdir / reg).iterdir())
                    if p.is_file()
                ]
                for reg in REGS
                if (pdir / reg).is_dir()
            }
            a, b = pdir / REGS[0], pdir / REGS[1]
            pj = [
                ex.submit(pair_diff, fa, b / fa.name)
                for fa in sorted(a.iterdir())
                if (b / fa.name).exists()
            ]
            res = {
                "patient": name,
                "entries": sorted(str(p.relative_to(pdir)) for p in pdir.rglob("*")),
                "regs": {reg: [j.result() for j in js] for reg, js in jobs.items()},
                "pairs": [j.result() for j in pj],
            }
            (CACHE / f"exp__{name}.json").write_text(json.dumps(res))
            print("done", name, flush=True)
    print("ALL DONE", flush=True)
