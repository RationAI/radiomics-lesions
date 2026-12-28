"""Apply approved manual rigid registrations at full resolution and add the results to registered_raw_data."""

import json
import os
import sys

import manual
import nibabel as nib
import numpy as np
import paths
import rt
import SimpleITK as sitk
from geom import read_series, to_sitk


DST = manual.DST


def apply(e):
    p = e["patient"]
    ref_img = nib.load(DST / p / e["reference"])
    A = ref_img.affine
    shape = ref_img.shape
    d4, A4 = manual.load_ref(p, e["reference"])
    center = manual.head_center(d4, A4)  # same centre as used for the visual fit
    t = manual.transform(e["params_deg_mm"], center)
    sdir = rt.series_dir(p, e["raw_series"])
    mv = read_series(sdir)
    ref = to_sitk(np.zeros(shape, np.float32), A)
    out, files = DST / p, []
    m = rt.from_sitk(sitk.Resample(mv, ref, t, sitk.sitkLinear, 0.0, sitk.sitkFloat32))
    m = np.clip(np.rint(m), 0, 32767).astype(np.int16)

    def save(arr, name, fixes):
        img = nib.Nifti1Image(arr, A)
        img.header.set_xyzt_units("mm")
        img.set_qform(A, code=1)
        img.set_sform(A, code=1)
        tmp = out / (".tmp_" + name)
        nib.save(img, tmp)
        os.replace(tmp, out / name)
        files.append(
            {
                "dst": name,
                "src": f"raw DICOM: data/{p}/.../{e['raw_series']}",
                "fixes": fixes,
                "shape": list(arr.shape),
                "dtype": str(arr.dtype),
                "min": float(arr.min()),
                "max": float(arr.max()),
            }
        )

    reg_note = f"MANUAL rigid registration (approved {e['approved']}): rx,ry,rz deg / tx,ty,tz mm (LPS, about head centre {np.round(center, 2).tolist()}) = {e['params_deg_mm']}"
    save(
        m,
        f"{e['out_series']}_registered.nii",
        [reg_note, "linear interpolation from raw DICOM", "int16, clipped >= 0"],
    )
    ds = rt.rtstruct_for(sdir)
    for roi, new in e["rois"].items():
        k = (
            rt.from_sitk(
                sitk.Resample(
                    sitk.Cast(rt.rasterize(ds, roi, mv), sitk.sitkFloat32),
                    ref,
                    t,
                    sitk.sitkLinear,
                    0.0,
                    sitk.sitkFloat32,
                )
            )
            >= 0.5
        )
        save(
            k.astype(np.uint8),
            f"{e['out_series']} RTSTRUCT-{new}_registered.nii",
            [
                reg_note,
                "rasterised from raw RTSTRUCT, partial-volume resampled, threshold 0.5",
                "uint8",
            ],
        )
    prov = json.loads((out / "provenance.json").read_text())
    prov["files"] = [
        f for f in prov["files"] if f["dst"] not in {x["dst"] for x in files}
    ] + files
    prov["notes"] = [
        n
        for n in prov["notes"]
        if not (n.startswith("EXCLUDED") and e["out_series"] in n)
    ] + [f"'{e['out_series']}' and its masks added by {reg_note.lower()} - {e['note']}"]
    (out / "provenance.json").write_text(json.dumps(prov, indent=1))
    return [
        (
            f["dst"],
            f["dtype"],
            f["max"],
            int(np.asarray(nib.load(out / f["dst"]).dataobj).astype(bool).sum()),
        )
        for f in files
    ]


if __name__ == "__main__":
    todo = json.loads((paths.MANUAL / "approved.json").read_text())
    for e in todo:
        if len(sys.argv) > 1 and e["patient"] not in sys.argv[1:]:
            continue
        print(e["patient"], apply(e), flush=True)
