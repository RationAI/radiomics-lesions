"""Apply the approved group-3 placement: RTDOSE = plan A (CT->MR) + plan B (PTV fit on the planning CT, then CT->MR)."""

import json
import sys
from pathlib import Path

import group3 as g
import nibabel as nib
import numpy as np
import paths
import rt
import SimpleITK as sitk
from apply_dose import DST, write_dose
from dose_tools import INV, read_dose
from geom import to_sitk


for pid in sys.argv[1:] or paths.corrections()["add_second_plan"]:
    info, comp, fa, fb = g.propose(
        pid
    )  # re-fits deterministically and rewrites the plan-B .tfm
    saved = json.load(open(paths.MANUAL / f"dose_{pid}_planB_check.json"))
    assert info["params"] == saved["params"], (info["params"], saved["params"])
    tct = sitk.ReadTransform(str(paths.MANUAL / f"dose_{pid}_ct2mr_transform.tfm"))
    pdir = DST / INV[pid]["patient"]
    ref_img = nib.load(pdir / INV[pid]["plan_mr"])
    A = ref_img.affine
    ref = to_sitk(np.zeros(ref_img.shape, np.float32), A)
    da = rt.from_sitk(
        sitk.Resample(read_dose(fa), ref, tct, sitk.sitkLinear, 0.0, sitk.sitkFloat32)
    )
    db = rt.from_sitk(
        sitk.Resample(read_dose(fb), ref, comp, sitk.sitkLinear, 0.0, sitk.sitkFloat32)
    )
    tot = da + db
    note = (
        f"RTDOSE = SUM of both plans (approved 2026-11-19): {Path(fa).name} placed by the manual CT->MR registration "
        f"(outputs/fix/manual/dose_{pid}_ct2mr_transform.tfm) + {Path(fb).name}, whose planning CT is not in the data, placed by fitting its "
        f"prescription isodose ({g.CFG[pid]['rx']:g} Gy) to '{g.CFG[pid]['ptv']}' on the available planning CT (Dice {info['dice']}, "
        f"outputs/fix/manual/dose_{pid}_planB_ptvfit_transform.tfm; method error on known plans 0.2-1.8 mm mean, max 2.9 mm), then the same CT->MR transform"
    )
    write_dose(
        pdir,
        tot,
        A,
        {"src": f"raw DICOM RTDOSE {Path(fa).name} + {Path(fb).name}", "fixes": [note]},
        note,
    )
    prov = json.loads((pdir / "provenance.json").read_text())
    prov["notes"] = [n for n in prov["notes"] if "second plan pending" not in n]
    (pdir / "provenance.json").write_text(json.dumps(prov, indent=1))
    les = {
        f.name.split("RTSTRUCT-")[1][:-15]: round(
            float(tot[np.asarray(nib.load(f).dataobj) > 0].mean()), 1
        )
        for f in pdir.glob(INV[pid]["plan_mr"][:-15] + " RTSTRUCT-*")
    }
    print(pid, "lesion mean dose", les, "Dmax", round(float(tot.max()), 2), flush=True)
