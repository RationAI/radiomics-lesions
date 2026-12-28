"""Group A: recover where the export placed the (coarse) RTDOSE by registering it to the exported dose (dose-to-dose, rigid),
then map the 1 mm recalculated RTDOSE of the same plan with that transform.
"""

import json
import sys

import nibabel as nib
import numpy as np
import paths
import rt
import SimpleITK as sitk
from dose_tools import read_dose
from geom import to_sitk


DATA = paths.RAW
RECALC = paths.RECALC
DST = paths.DATASET


def run(pid):
    pdir = next(d for d in DST.iterdir() if d.name.startswith(f"RADIOMIKA {pid}"))
    img = nib.load(pdir / "RTDOSE_registered.nii")
    step = max(1, int(round(1.0 / float(np.linalg.norm(img.affine[:3, 0])))))
    ex = np.asarray(img.dataobj[::step, ::step, ::step], np.float32)
    A = img.affine.copy()
    A[:3, :3] *= step
    fixed = to_sitk(ex, A)
    coarse_f = next(
        next(d for d in DATA.iterdir() if d.name.startswith(f"RADIOMIKA {pid}")).rglob(
            "RD*.dcm"
        )
    )
    recalc_f = next((RECALC / pid).glob("RD*.dcm"))
    coarse = read_dose(coarse_f)
    recalc = read_dose(recalc_f)
    t0 = sitk.CenteredTransformInitializer(
        fixed,
        coarse,
        sitk.Euler3DTransform(),
        sitk.CenteredTransformInitializerFilter.MOMENTS,
    )
    R = sitk.ImageRegistrationMethod()
    R.SetMetricAsCorrelation()
    R.SetInterpolator(sitk.sitkLinear)
    R.SetMetricFixedMask(
        sitk.Cast(sitk.BinaryThreshold(fixed, 0.5, 1e9, 1, 0), sitk.sitkUInt8)
    )
    R.SetOptimizerAsRegularStepGradientDescent(1.0, 1e-5, 500, relaxationFactor=0.7)
    R.SetOptimizerScalesFromPhysicalShift()
    R.SetShrinkFactorsPerLevel([4, 2])
    R.SetSmoothingSigmasPerLevel([2, 1])
    t = sitk.Euler3DTransform(t0)
    R.SetInitialTransform(t, inPlace=True)
    R.Execute(fixed, coarse)
    # stage 2: full (~1 mm) resolution, mean squares (same quantity, same units)
    R2 = sitk.ImageRegistrationMethod()
    R2.SetMetricAsMeanSquares()
    R2.SetInterpolator(sitk.sitkLinear)
    R2.SetMetricFixedMask(
        sitk.Cast(sitk.BinaryThreshold(fixed, 0.5, 1e9, 1, 0), sitk.sitkUInt8)
    )
    R2.SetOptimizerAsRegularStepGradientDescent(0.5, 1e-6, 800, relaxationFactor=0.8)
    R2.SetOptimizerScalesFromPhysicalShift()
    R2.SetInitialTransform(t, inPlace=True)
    R2.Execute(fixed, coarse)
    a = rt.from_sitk(
        sitk.Resample(coarse, fixed, t, sitk.sitkLinear, 0.0, sitk.sitkFloat32)
    )
    b = rt.from_sitk(
        sitk.Resample(recalc, fixed, t, sitk.sitkLinear, 0.0, sitk.sitkFloat32)
    )
    m = (ex > 0.05 * ex.max()) | (a > 0.05 * ex.max())
    res = dict(
        pid=pid,
        patient=pdir.name,
        coarse=coarse_f.name,
        recalc=str(recalc_f),
        step=step,
        corr_coarse_vs_exported=round(float(np.corrcoef(a[m], ex[m])[0, 1]), 4),
        mean_abs_diff_Gy=round(float(np.abs(a[m] - ex[m]).mean()), 3),
        corr_recalc_vs_exported=round(float(np.corrcoef(b[m], ex[m])[0, 1]), 4),
        dmax_exported=round(float(ex.max()), 2),
        dmax_recalc_mapped=round(float(b.max()), 2),
        peak_shift_mm=round(
            float(
                np.linalg.norm(
                    (
                        np.array(np.unravel_index(b.argmax(), b.shape))
                        - np.array(np.unravel_index(ex.argmax(), ex.shape))
                    )
                    * np.linalg.norm(A[:3, :3], axis=0)
                )
            ),
            1,
        ),
        transform=dict(params=list(t.GetParameters()), center=list(t.GetCenter())),
    )
    # store the full transform for applying at full resolution later
    sitk.WriteTransform(t, str(paths.MANUAL / f"dose_{pid}_recalc_transform.tfm"))
    return res


if __name__ == "__main__":
    out = [run(p) for p in sys.argv[1:]]
    for r in out:
        print(json.dumps({k: v for k, v in r.items() if k != "transform"}))
    json.dump(out, open(paths.MANUAL / "dose_recalc_check.json", "w"), indent=1)
