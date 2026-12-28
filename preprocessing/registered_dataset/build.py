"""Build /mnt/projects/radiomics/registered_raw_data: one corrected copy per patient from the registered export.
Source files are only read. Usage: python build.py [--dry-run] [patient ...]
"""

import json
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

import nibabel as nib
import numpy as np
import paths


SRC = paths.EXPORT
DST = paths.DATASET
HERE = paths.WORK
AUDIT = paths.CACHE
R, B = "_registered", "_registered_using_binarized_MR"

# Decisions from the visual review and the annotators; names and scans as in the export.
FIXES = paths.corrections()
SKIP_PATIENTS = FIXES["skip_patients"]
USE_BINARIZED_PATIENT = FIXES["use_binarized_patients"]
# (patient, scan[, lesion]) -> reason or new name; the default variant is _registered
USE_BINARIZED, EXCLUDE_SCANS, SERIES_RENAME, ROI_RENAME = (
    {tuple(key): value for *key, value in FIXES[name]}
    for name in ("use_binarized_scans", "exclude_scans", "rename_scans", "rename_lesions")
)


def dose_flagged():
    out = {}
    for f in AUDIT.glob("dose__*.json"):
        d = json.loads(f.read_text())
        for reg, r in d["regs"].items():
            means = [m["mean"] for m in r["masks"] if "error" not in m and m.get("n")]
            if means and r["dmax"] > 0 and max(means) < 0.3 * r["dmax"]:
                out[d["patient"]] = (
                    f"dose does not cover any annotated lesion (max lesion mean {max(means):.2f} Gy vs Dmax {r['dmax']:.2f} Gy) - misregistered dose"
                )
    return out


def norm_roi(r):
    s = r.strip()
    s = re.sub(r"^a(?=M\d)", "", s)  # aM1 KAVITA2 -> M1 KAVITA2
    s = re.sub(r"^MTS(\d+)\s+(KAVITA)", r"M\1 \2", s)  # MTS1 KAVITA2 -> M1 KAVITA2
    s = re.sub(
        r"\b(PD|PSP|N|SD|PR)\s+(KAVITA|MTS)(?=\d|$)", r"\2 \1", s
    )  # PD KAVITA2 -> KAVITA PD2
    s = re.sub(r"([A-Z])\s+(\d+)$", r"\1\2", s)  # KAVITA 5 -> KAVITA5
    return s


def split(fn):
    base = fn[: -len("_registered.nii")]
    return base.split(" RTSTRUCT-", 1) if " RTSTRUCT-" in base else (base, None)


def plan(patient):
    """Decide, for every output file, its source path, new name, kind and the fixes applied."""
    reg_default = B if patient in USE_BINARIZED_PATIENT else R
    files = {
        reg: sorted(p.name for p in (SRC / patient / reg).iterdir())
        for reg in (R, B)
        if (SRC / patient / reg).is_dir()
    }
    series = sorted({split(f)[0] for f in files[reg_default] if f.startswith("MR")})
    flagged = dose_flagged()
    items, notes = [], []
    if patient in USE_BINARIZED_PATIENT:
        notes.append(f"all files from {B}: {USE_BINARIZED_PATIENT[patient]}")
    for s in series:
        if (patient, s) in EXCLUDE_SCANS:
            notes.append(f"EXCLUDED '{s}' and its masks: {EXCLUDE_SCANS[(patient, s)]}")
            continue
        reg = B if (patient, s) in USE_BINARIZED else reg_default
        if (patient, s) in USE_BINARIZED:
            notes.append(f"'{s}' taken from {B}: {USE_BINARIZED[(patient, s)]}")
        new_s = SERIES_RENAME.get((patient, s), s)
        for f in files[reg]:
            fs, roi = split(f) if f.endswith("_registered.nii") else (None, None)
            if fs != s:
                continue
            if roi is None:
                items.append(
                    dict(src=f"{reg}/{f}", dst=f"{new_s}_registered.nii", kind="mr")
                )
            else:
                new_roi = ROI_RENAME.get((patient, s, roi), norm_roi(roi))
                items.append(
                    dict(
                        src=f"{reg}/{f}",
                        dst=f"{new_s} RTSTRUCT-{new_roi}_registered.nii",
                        kind="mask",
                        renamed=(roi != new_roi or s != new_s)
                        and f"{s} / {roi} -> {new_s} / {new_roi}",
                    )
                )
        if new_s != s:
            notes.append(
                f"series '{s}' renamed to '{new_s}' (scan label lost in export; assigned in acquisition order)"
            )
    dose_src = (
        reg_default if "RTDOSE_registered.nii" in files.get(reg_default, []) else None
    )
    if patient in flagged:
        notes.append(f"RTDOSE NOT COPIED: {flagged[patient]}")
    elif dose_src:
        items.append(
            dict(
                src=f"{dose_src}/RTDOSE_registered.nii",
                dst="RTDOSE_registered.nii",
                kind="dose",
            )
        )
    else:
        notes.append("no RTDOSE in export")
    dst = [i["dst"] for i in items]
    assert len(dst) == len(set(dst)), f"name collision in {patient}: {dst}"
    return items, notes


def write(patient, item, affine):
    out = DST / patient / item["dst"]
    if out.exists():
        return {"dst": item["dst"], "skipped": "exists"}
    img = nib.load(SRC / patient / item["src"])
    d = np.asarray(img.dataobj)
    info = {"dst": item["dst"], "src": item["src"], "fixes": []}
    if item["kind"] == "mr":
        sub = d[::4, ::4, ::4]
        nzs = sub[sub > 0]
        if nzs.size and np.percentile(nzs, 1) >= 30000:
            d = np.clip(d.astype(np.int32) - 32768, 0, None)
            info["fixes"].append("removed GE 32768 background offset")
        if d.min() < 0:
            info["fixes"].append(
                f"clipped {int((d < 0).sum())} negative interpolation voxels (min {int(d.min())}) to 0"
            )
            d = np.clip(d, 0, None)
        if d.max() > 32767:
            raise ValueError(f"{item['dst']}: max {d.max()} does not fit int16")
        d = d.astype(np.int16)
    elif item["kind"] == "mask":
        u = np.unique(d[::2, ::2, ::2])
        assert set(u.tolist()) <= {0, 1}, u
        d = (d > 0).astype(np.uint8)
        info["fixes"].append("int16 -> uint8")
    else:
        d = np.asarray(d, np.float32)
        if d.min() < 0:
            raise ValueError("negative dose")
    out_img = nib.Nifti1Image(d, affine)
    out_img.header.set_xyzt_units("mm")
    out_img.set_qform(affine, code=1)
    out_img.set_sform(affine, code=1)
    if item.get("renamed"):
        info["fixes"].append("renamed: " + item["renamed"])
    info["fixes"].append("affine replaced by the true common grid geometry")
    tmp = out.with_name(".tmp_" + out.name)
    nib.save(out_img, tmp)
    os.replace(tmp, out)
    info.update(
        shape=list(d.shape), dtype=str(d.dtype), min=float(d.min()), max=float(d.max())
    )
    return info


def build(patient, dry):
    items, notes = plan(patient)
    affine = np.array(
        json.loads((HERE / "geometry" / f"{patient}.json").read_text())["affine"]
    )
    if dry:
        return patient, items, notes, None
    (DST / patient).mkdir(parents=True, exist_ok=True)
    done = [write(patient, it, affine) for it in items]
    prov = {
        "patient": patient,
        "source": str(SRC / patient),
        "grid_affine": affine.tolist(),
        "notes": notes,
        "files": done,
    }
    (DST / patient / "provenance.json").write_text(json.dumps(prov, indent=1))
    return patient, items, notes, done


if __name__ == "__main__":
    dry = "--dry-run" in sys.argv
    pats = [a for a in sys.argv[1:] if not a.startswith("--")] or sorted(
        p.name
        for p in SRC.iterdir()
        if p.is_dir() and p.name.startswith("RADIOMIKA") and p.name not in SKIP_PATIENTS
    )
    if dry:
        for p in pats:
            _, items, notes, _ = build(p, True)
            ren = [i["renamed"] for i in items if i.get("renamed")]
            if notes or ren:
                print("##", p, f"({len(items)} files)")
                [print("  note:", n) for n in notes]
                [print("  rename:", r) for r in ren]
        print("patients:", len(pats), "files:", sum(len(plan(p)[0]) for p in pats))
    else:
        with ProcessPoolExecutor(int(os.environ.get("WORKERS", 6))) as ex:
            for f in as_completed([ex.submit(build, p, False) for p in pats]):
                try:
                    print("done", f.result()[0], flush=True)
                except Exception as e:
                    print("ERROR", repr(e), flush=True)
        print("ALL DONE", flush=True)
