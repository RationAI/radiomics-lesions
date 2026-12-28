"""Group 3: place the second plan's dose (its CT is missing) by fitting its prescription isodose onto its PTV on the available CT."""

import sys

import nibabel as nib
import numpy as np
import paths
import pydicom
import rt
import SimpleITK as sitk
from dose_tools import read_ct, read_dose
from geom import to_sitk


DATA = paths.RAW
DST = paths.DATASET
CFG = paths.corrections()["two_plans"]  # plan labels a/b, target of b, prescription


def files(pid):
    root = next(d for d in DATA.iterdir() if d.name.startswith(f"RADIOMIKA {pid}"))
    cfg = CFG[pid]
    rd = {
        pydicom.dcmread(f, stop_before_pixels=True)
        .ReferencedRTPlanSequence[0]
        .ReferencedSOPInstanceUID: f
        for f in root.rglob("RD*.dcm")
    }
    plans = {
        pydicom.dcmread(f, stop_before_pixels=True).RTPlanLabel: pydicom.dcmread(
            f, stop_before_pixels=True
        ).SOPInstanceUID
        for f in root.rglob("RP*.dcm")
    }
    ct_for = pydicom.dcmread(
        rd[plans[cfg["a"]]], stop_before_pixels=True
    ).FrameOfReferenceUID
    ct_dir = next(
        f.parent
        for f in root.rglob("*.dcm")
        if pydicom.dcmread(f, stop_before_pixels=True).Modality == "CT"
        and pydicom.dcmread(f, stop_before_pixels=True).FrameOfReferenceUID == ct_for
    )
    rs = next(
        f
        for f in root.rglob("RS*.dcm")
        if pydicom.dcmread(f, stop_before_pixels=True)
        .ReferencedFrameOfReferenceSequence[0]
        .FrameOfReferenceUID
        == ct_for
    )
    return root, rd[plans[cfg["a"]]], rd[plans[cfg["b"]]], ct_dir, rs


def which_exported(pid):
    """Which raw plan dose does the exported RTDOSE reproduce? (dose-to-dose rigid fit, as in group 2)"""
    pdir = next(d for d in DST.iterdir() if d.name.startswith(f"RADIOMIKA {pid}"))
    img = nib.load(pdir / "RTDOSE_registered.nii")
    step = max(1, int(round(1.0 / float(np.linalg.norm(img.affine[:3, 0])))))
    ex = np.asarray(img.dataobj[::step, ::step, ::step], np.float32)
    A = img.affine.copy()
    A[:3, :3] *= step
    fixed = to_sitk(ex, A)
    _, fa, fb, _, _ = files(pid)
    out = {}
    for tag, f in (("a", fa), ("b", fb)):
        mv = read_dose(f)
        t0 = sitk.CenteredTransformInitializer(
            fixed,
            mv,
            sitk.Euler3DTransform(),
            sitk.CenteredTransformInitializerFilter.MOMENTS,
        )
        t = sitk.Euler3DTransform(t0)
        for metric, shrink in (("corr", [4, 2]), ("ms", [1])):
            R = sitk.ImageRegistrationMethod()
            R.SetMetricAsCorrelation() if metric == "corr" else R.SetMetricAsMeanSquares()
            R.SetInterpolator(sitk.sitkLinear)
            R.SetMetricFixedMask(
                sitk.Cast(sitk.BinaryThreshold(fixed, 0.5, 1e9, 1, 0), sitk.sitkUInt8)
            )
            R.SetOptimizerAsRegularStepGradientDescent(
                1.0 if metric == "corr" else 0.5, 1e-6, 800, relaxationFactor=0.8
            )
            R.SetOptimizerScalesFromPhysicalShift()
            R.SetShrinkFactorsPerLevel(shrink)
            R.SetSmoothingSigmasPerLevel([s // 2 for s in shrink])
            R.SetInitialTransform(t, inPlace=True)
            R.Execute(fixed, mv)
        a = rt.from_sitk(
            sitk.Resample(mv, fixed, t, sitk.sitkLinear, 0.0, sitk.sitkFloat32)
        )
        m = (ex > 0.05 * ex.max()) | (a > 0.05 * ex.max())
        out[tag] = (
            round(float(np.corrcoef(a[m], ex[m])[0, 1]), 4),
            round(float(np.abs(a[m] - ex[m]).mean()), 3),
        )
        sitk.WriteTransform(
            t, str(paths.MANUAL / f"dose_{pid}_export_{tag}_transform.tfm")
        )
    return out


if __name__ == "__main__":
    for pid in sys.argv[1:]:
        print(
            pid,
            "exported dose vs plan a (CT present) / plan b (CT missing): (corr, mean|diff| Gy)",
            which_exported(pid),
            flush=True,
        )


def ptv_setup(pid, ptv_name):
    _, fa, fb, ct_dir, rs = files(pid)
    ct = read_ct(ct_dir)
    ds = pydicom.dcmread(rs)
    ptv = rt.rasterize(ds, ptv_name, ct)
    a = sitk.GetArrayViewFromImage(ptv)
    k = np.argwhere(a > 0)[:, ::-1]
    lo = np.array(ptv.TransformIndexToPhysicalPoint([int(x) for x in k.min(0)]))
    hi = np.array(ptv.TransformIndexToPhysicalPoint([int(x) for x in k.max(0)]))
    lo, hi = np.minimum(lo, hi) - 30, np.maximum(lo, hi) + 30
    ref = sitk.Image([int(x) for x in np.ceil(hi - lo)], sitk.sitkFloat32)
    ref.SetOrigin(tuple(lo))
    ref.SetSpacing((1, 1, 1))
    P = (
        rt.from_sitk(
            sitk.Resample(
                sitk.Cast(ptv, sitk.sitkFloat32),
                ref,
                sitk.Transform(),
                sitk.sitkLinear,
                0.0,
                sitk.sitkFloat32,
            )
        )
        >= 0.5
    )
    return ref, P, fa, fb


def fit_to_ptv(dose_img, ref, P, rx):
    """Rigid T (CT world -> dose world) maximising Dice(dose >= rx, PTV); coordinate descent from the high-dose centroid."""
    c_ptv = (
        np.array(
            ref.TransformContinuousIndexToPhysicalPoint(
                tuple(float(v) for v in np.argwhere(P).mean(0))
            )
        )
        if False
        else None
    )
    idx = np.argwhere(P).mean(0)
    c_ptv = np.array(ref.GetOrigin()) + idx * np.array(ref.GetSpacing())
    a = sitk.GetArrayViewFromImage(dose_img)
    hk = np.argwhere(a >= rx)[:, ::-1]
    D = np.array(dose_img.GetDirection()).reshape(3, 3)
    c_dose = np.array(dose_img.GetOrigin()) + D @ (
        hk.mean(0) * np.array(dose_img.GetSpacing())
    )

    def T(p):
        t = sitk.Euler3DTransform()
        t.SetCenter(tuple(c_ptv))
        t.SetRotation(*np.deg2rad(p[:3]))
        t.SetTranslation(tuple(c_dose - c_ptv + np.array(p[3:])))
        return t

    def score(p):
        d = rt.from_sitk(
            sitk.Resample(dose_img, ref, T(p), sitk.sitkLinear, 0.0, sitk.sitkFloat32)
        )
        h = d >= rx
        return 2 * (h & P).sum() / max(1, h.sum() + P.sum())

    p = [0.0] * 6
    best = score(p)
    for rot, tr in ((4, 4), (2, 2), (1, 1), (0.5, 0.5), (0.25, 0.25)):
        improved = True
        while improved:
            improved = False
            for i in range(6):
                for s in (1, -1):
                    q = list(p)
                    q[i] += s * (rot if i < 3 else tr)
                    v = score(q)
                    if v > best + 1e-4:
                        p, best, improved = q, v, True
    return T(p), p, best, T([0] * 6)


def validate(pid, ptv_a, rx_a):
    """Run the PTV fit on the plan whose CT IS present: the true transform is the identity (dose already in CT coordinates)."""
    ref, P, fa, fb = ptv_setup(pid, ptv_a)
    da = read_dose(fa)
    t, p, dice, _ = fit_to_ptv(da, ref, P, rx_a)
    pts = np.argwhere(P)[::50] * 1.0 + np.array(ref.GetOrigin())
    err = np.linalg.norm(
        np.array([t.TransformPoint(tuple(x)) for x in pts]) - pts, axis=1
    )
    d_true = rt.from_sitk(
        sitk.Resample(da, ref, sitk.Transform(), sitk.sitkLinear, 0.0, sitk.sitkFloat32)
    )
    h = d_true >= rx_a
    return dict(
        dice_true_position=round(float(2 * (h & P).sum() / (h.sum() + P.sum())), 3),
        dice_fitted=round(float(dice), 3),
        error_mm_over_ptv_mean=round(float(err.mean()), 2),
        error_mm_max=round(float(err.max()), 2),
    )


def propose(pid):
    cfg = CFG[pid]
    ref, P, fa, fb = ptv_setup(pid, cfg["ptv"])
    db = read_dose(fb)
    t2, p2, dice, _ = fit_to_ptv(db, ref, P, cfg["rx"])
    sitk.WriteTransform(
        t2, str(paths.MANUAL / f"dose_{pid}_planB_ptvfit_transform.tfm")
    )
    tct = sitk.ReadTransform(str(paths.MANUAL / f"dose_{pid}_ct2mr_transform.tfm"))
    x = (10.0, -200.0, -700.0)
    comp = sitk.CompositeTransform([t2, tct])
    if not np.allclose(
        comp.TransformPoint(x), t2.TransformPoint(tct.TransformPoint(x)), atol=1e-6
    ):
        comp = sitk.CompositeTransform([tct, t2])
    assert np.allclose(
        comp.TransformPoint(x), t2.TransformPoint(tct.TransformPoint(x)), atol=1e-6
    )
    return (
        dict(
            pid=pid,
            ptv=cfg["ptv"],
            dice=round(float(dice), 3),
            params=[round(v, 2) for v in p2],
        ),
        comp,
        fa,
        fb,
    )
