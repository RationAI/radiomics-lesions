"""Independent checks + proposal figure for a refined CT->MR transform: lesion dose on the plan MR, CT GTVs vs MR lesions."""

import json
import re
import sys

import numpy as np
import paths
import pydicom
from dose_tools import Case


pid = sys.argv[1]
r = json.load(open(paths.MANUAL / f"dose_{pid}_refine.json"))
p = r["params"]
c = Case(pid)
sp = np.linalg.norm(c.A[:3, :3], axis=0)
cen = lambda x: np.argwhere(x).mean(0) * sp
cov, dmax = c.coverage(p)
rois = [
    x.ROIName
    for x in pydicom.dcmread(
        c.e["ct_rtstruct"], stop_before_pixels=True
    ).StructureSetROISequence
]
gtvs = [
    n
    for n in rois
    if re.match(r"(?i)^gtv", n) and "flair" not in n.lower() and "max" not in n.lower()
] or [n for n in rois if re.match(r"(?i)^ptv", n)][:3]
res = {
    "pid": pid,
    "patient": c.patient,
    "params": p,
    "mi": r["mi"],
    "head_dice": round(c.head_dice(p), 3),
    "dmax": round(dmax, 2),
    "lesion_dose": cov,
    "ct_targets": {},
}
for n in gtvs:
    try:
        g = c.ct_roi(n, p)
    except Exception as e:
        res["ct_targets"][n] = f"error {e}"
        continue
    if not g.any():
        continue
    best = min(
        (
            (
                np.linalg.norm(cen(g) - cen(k)),
                m,
                2 * (g & k).sum() / (g.sum() + k.sum()),
            )
            for m, k in c.mr_masks.items()
            if k.any()
        ),
        default=None,
    )
    res["ct_targets"][n] = (
        dict(
            mm3=round(float(g.sum() * sp.prod())),
            nearest_mr_lesion=best[1],
            centroid_mm=round(float(best[0]), 1),
            dice=round(float(best[2]), 2),
        )
        if best
        else None
    )
print(json.dumps(res))
json.dump(res, open(paths.MANUAL / f"dose_{pid}_check.json", "w"), indent=1)
c.render(
    p,
    str(paths.MANUAL / f"dose_{pid}_proposal.png"),
    targets=gtvs[:3],
    title=f"{c.patient} | planning CT -> {c.mr_name} | rx,ry,rz = {p[:3]} deg, tx,ty,tz = {p[3:]} mm",
)
