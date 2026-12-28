"""Verify the built copy: readable, one shared affine per patient, dtypes, value ranges, data identical to source except intended fixes,
and geometry re-checked against the raw reference DICOM.
"""

import json
import sys

import nibabel as nib
import numpy as np
import paths
import SimpleITK as sitk
from geom import raw_dir, read_series, to_sitk


DST = paths.DATASET
SRC = paths.EXPORT


def verify(patient, raw_check=True):
    prov = json.loads((DST / patient / "provenance.json").read_text())
    A = np.array(prov["grid_affine"])
    problems = []
    for f in prov["files"]:
        img = nib.load(DST / patient / f["dst"])
        d = np.asarray(img.dataobj)
        if not np.allclose(img.affine, A, atol=1e-5):
            problems.append(f"{f['dst']}: affine differs")
        src = np.asarray(nib.load(SRC / patient / f["src"]).dataobj)
        if src.shape != d.shape:
            problems.append(f"{f['dst']}: shape changed")
        if "RTSTRUCT" in f["dst"]:
            if d.dtype != np.uint8 or not np.array_equal(d > 0, src > 0):
                problems.append(f"{f['dst']}: mask changed")
        elif f["dst"].startswith("RTDOSE"):
            if not np.array_equal(d, src.astype(np.float32)):
                problems.append("dose changed")
        else:
            exp_ = src.astype(np.int64)
            if any("32768" in x for x in f["fixes"]):
                exp_ = np.clip(exp_ - 32768, 0, None)
            exp_ = np.clip(exp_, 0, None)
            if d.dtype != np.int16 or not np.array_equal(d, exp_):
                problems.append(
                    f"{f['dst']}: MR values differ from source beyond intended fixes"
                )
    if (
        raw_check
    ):  # resample the raw reference series onto the output grid via the stored affine
        geo = json.loads((paths.WORK / "geometry" / f"{patient}.json").read_text())
        name = geo["fixed"].replace("_registered.nii", "")
        out = next(
            f["dst"] for f in prov["files"] if f["src"].endswith("/" + geo["fixed"])
        )
        img = nib.load(DST / patient / out)
        d = np.asarray(img.dataobj[::3, ::3, ::3], np.float32)
        As = img.affine.copy()
        As[:3, :3] *= 3
        r = sitk.GetArrayFromImage(
            sitk.Resample(
                read_series(raw_dir(patient, name)),
                to_sitk(d, As),
                sitk.Transform(),
                sitk.sitkLinear,
                0.0,
                sitk.sitkFloat32,
            )
        ).transpose(2, 1, 0)
        m = (r > 0) & (d > 0)
        c = np.corrcoef(r[m], d[m])[0, 1]
        if c < 0.98:
            problems.append(f"raw reference correlation only {c:.3f}")
    return patient, len(prov["files"]), problems


if __name__ == "__main__":
    for p in sys.argv[1:]:
        print(verify(p))
