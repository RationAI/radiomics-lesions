"""For the dose-problem patients: CT series, RTDOSE files, CT RTSTRUCT target ROIs and frames of reference."""

import json
import re
from pathlib import Path

import paths
import pydicom


DATA = paths.RAW
EXTRA = paths.EXTRA
DST = paths.DATASET
PATIENTS = paths.corrections()["dose_from_planning_ct"]
UNZIPPED = paths.corrections()["planning_ct_unzipped"]


def sources(pid):
    """Planning CT folder + RTDOSE files in the same frame of reference (some come from a separate CT zip)."""
    if pid in UNZIPPED:
        root = EXTRA / f"RADIOMIKA {pid} CT"
    else:
        root = next(d for d in DATA.iterdir() if d.name.startswith(f"RADIOMIKA {pid}"))
    ct_dirs, doses, rs = set(), [], []
    for f in root.rglob("*.dcm"):
        d = pydicom.dcmread(f, stop_before_pixels=True)
        if d.Modality == "CT":
            ct_dirs.add((f.parent, d.FrameOfReferenceUID))
        elif d.Modality == "RTDOSE":
            doses.append((f, d.FrameOfReferenceUID))
        elif d.Modality == "RTSTRUCT" and d.ReferencedFrameOfReferenceSequence[
            0
        ].FrameOfReferenceUID in {u for _, u in ct_dirs} | {
            pydicom.dcmread(
                next(iter(f.parent.glob("*.dcm"))), stop_before_pixels=True
            ).get("FrameOfReferenceUID")
        }:
            rs.append(f)
    return root, ct_dirs, doses, rs


if __name__ == "__main__":
    out = {}
    for pid in PATIENTS:
        root, ct, doses, _ = sources(pid)
        ctdir, ctfor = next(iter(ct))
        rsf = [
            f
            for f in root.rglob("RS*.dcm")
            if pydicom.dcmread(f, stop_before_pixels=True)
            .ReferencedFrameOfReferenceSequence[0]
            .FrameOfReferenceUID
            == ctfor
        ]
        rois = (
            [
                r.ROIName
                for r in pydicom.dcmread(
                    rsf[0], stop_before_pixels=True
                ).StructureSetROISequence
            ]
            if rsf
            else []
        )
        targets = [r for r in rois if re.match(r"(?i)^(gtv|ptv|ctv)", r)]
        pdir = next(d for d in DST.iterdir() if d.name.startswith(f"RADIOMIKA {pid}"))
        mrs = sorted(
            f.name for f in pdir.glob("MR*_registered.nii") if "RTSTRUCT" not in f.name
        )
        plan_mr = [m for m in mrs if " plan" in m]
        out[pid] = dict(
            patient=pdir.name,
            ct_dir=str(ctdir),
            ct_for=ctfor,
            doses=[str(f) for f, u in doses],
            dose_for_match=[u == ctfor for _, u in doses],
            ct_rtstruct=str(rsf[0]) if rsf else None,
            targets=targets,
            plan_mr=plan_mr[0] if plan_mr else None,
            mrs=mrs,
        )
        print(
            pid,
            "| CT",
            len(list(Path(ctdir).glob("*.dcm"))),
            "files | doses",
            len(doses),
            "same FoR as CT:",
            out[pid]["dose_for_match"],
            "| plan MR:",
            out[pid]["plan_mr"],
            "| targets:",
            targets[:8],
        )
    (paths.WORK / "dose_inventory.json").write_text(json.dumps(out, indent=1))
