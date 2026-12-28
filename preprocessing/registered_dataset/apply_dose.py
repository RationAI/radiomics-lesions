"""Apply approved dose placements at full resolution to registered_raw_data (group 1: CT->MR, group 2: recalculated 1 mm dose)."""

import json
import os
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import paths
import rt
import SimpleITK as sitk
from dose_tools import Case, read_dose
from geom import to_sitk


DST = paths.DATASET
RECALC = paths.RECALC
APPROVED = "2026-11-19"


def write_dose(pdir, arr, A, entry, note):
    img = nib.Nifti1Image(arr.astype(np.float32), A)
    img.header.set_xyzt_units("mm")
    img.set_qform(A, code=1)
    img.set_sform(A, code=1)
    tmp = pdir / ".tmp_RTDOSE_registered.nii"
    nib.save(img, tmp)
    os.replace(tmp, pdir / "RTDOSE_registered.nii")
    prov = json.loads((pdir / "provenance.json").read_text())
    prov["files"] = [
        f for f in prov["files"] if f["dst"] != "RTDOSE_registered.nii"
    ] + [
        dict(
            entry,
            dst="RTDOSE_registered.nii",
            shape=list(arr.shape),
            dtype="float32",
            min=float(arr.min()),
            max=float(arr.max()),
        )
    ]
    prov["notes"] = [
        n for n in prov["notes"] if not n.startswith("RTDOSE NOT COPIED")
    ] + [note]
    (pdir / "provenance.json").write_text(json.dumps(prov, indent=1))


def group1(pid):
    c = Case(pid)
    p = json.load(open(paths.MANUAL / f"dose_{pid}_refine.json"))["params"]
    t = c.T(p)
    sitk.WriteTransform(t, str(paths.MANUAL / f"dose_{pid}_ct2mr_transform.tfm"))
    pdir = DST / c.patient
    ref_img = nib.load(pdir / c.mr_name)
    A = ref_img.affine
    ref = to_sitk(np.zeros(ref_img.shape, np.float32), A)
    files = [f for f, ok in zip(c.e["doses"], c.e["dose_for_match"]) if ok]
    dose = sum(
        rt.from_sitk(
            sitk.Resample(read_dose(f), ref, t, sitk.sitkLinear, 0.0, sitk.sitkFloat32)
        )
        for f in files
    )
    srcs = ", ".join(Path(f).name for f in files)
    note = (
        f"RTDOSE re-placed by MANUAL CT->MR rigid registration (approved {APPROVED}): planning CT aligned to '{c.mr_name}', "
        f"rx,ry,rz deg / tx,ty,tz mm = {p} on top of head-anchor initialisation (full transform: outputs/fix/manual/dose_{pid}_ct2mr_transform.tfm); dose from {srcs}"
    )
    if pid in paths.corrections()["add_second_plan"]:
        note += " - ONLY the plan calculated on the available CT (second plan pending)"
    write_dose(
        pdir, dose, A, {"src": f"raw DICOM RTDOSE {srcs}", "fixes": [note]}, note
    )
    les = {
        f.name: np.asarray(nib.load(f).dataobj) > 0
        for f in pdir.glob(c.mr_name.replace("_registered.nii", "") + " RTSTRUCT-*")
    }
    return {
        k.split("RTSTRUCT-")[1][:-15]: round(float(dose[v].mean()), 2)
        for k, v in les.items()
        if v.any()
    }, round(float(dose.max()), 2)


def group2(pid):
    pdir = next(d for d in DST.iterdir() if d.name.startswith(f"RADIOMIKA {pid}"))
    old = nib.load(pdir / "RTDOSE_registered.nii")
    A = old.affine
    ref = to_sitk(np.zeros(old.shape, np.float32), A)
    t = sitk.ReadTransform(str(paths.MANUAL / f"dose_{pid}_recalc_transform.tfm"))
    rf = next((RECALC / pid).glob("RD*.dcm"))
    new = rt.from_sitk(
        sitk.Resample(read_dose(rf), ref, t, sitk.sitkLinear, 0.0, sitk.sitkFloat32)
    )
    o = np.asarray(old.dataobj, np.float32)
    m = (o > 0.05 * o.max()) | (new > 0.05 * o.max())
    corr = float(np.corrcoef(o[m][::7], new[m][::7])[0, 1])
    note = (
        f"RTDOSE replaced by the 1 mm recalculated dose ({rf.name} from raw_data/DAVKA PREPOCET.ZIP, approved {APPROVED}), placed with the transform "
        f"recovered from the export's own (coarse-grid) dose placement (outputs/fix/manual/dose_{pid}_recalc_transform.tfm); correlation with the previous dose {corr:.4f}"
    )
    write_dose(
        pdir,
        new,
        A,
        {"src": f"raw_data/DAVKA PREPOCET.ZIP: {rf.name}", "fixes": [note]},
        note,
    )
    return round(corr, 4), round(float(o.max()), 2), round(float(new.max()), 2)


if __name__ == "__main__":
    group = sys.argv[1]
    default = {"1": "dose_from_planning_ct", "2": "dose_recalculated"}[group]
    pids = sys.argv[2:] or paths.corrections()[default]
    for pid in pids:
        print(pid, group1(pid) if group == "1" else group2(pid), flush=True)
