"""Manual rigid registration helper: resample a raw DICOM series onto the reference grid with a user-given rigid transform
and render red/green overlays (red = reference, green = moving) in three planes.
Usage: python manual.py <patient> <raw series folder name> <reference file in registered_raw_data> <out.png>
       rx ry rz (deg, about the reference head centre)  tx ty tz (mm, LPS)  [--at i,j,k (voxel of the 4x downsampled ref)]
"""

import sys

import matplotlib
import nibabel as nib
import numpy as np
import paths
import SimpleITK as sitk


matplotlib.use("Agg")
import matplotlib.pyplot as plt
import rt
from geom import read_series, to_sitk


DST = paths.DATASET
STEP = 4


def load_ref(patient, ref_name):
    img = nib.load(DST / patient / ref_name)
    d = np.asarray(img.dataobj[::STEP, ::STEP, ::STEP], np.float32)
    A = img.affine.copy()
    A[:3, :3] *= STEP
    return d, A


def head_center(d, A):
    idx = np.argwhere(d > np.percentile(d[d > 0], 50) * 0.3).mean(0)
    ras = A[:3, :3] @ idx + A[:3, 3]
    return np.array([-ras[0], -ras[1], ras[2]])  # LPS


def transform(params, center):
    rx, ry, rz, tx, ty, tz = params
    t = sitk.Euler3DTransform()
    t.SetCenter(tuple(center))
    t.SetRotation(*np.deg2rad([rx, ry, rz]))
    t.SetTranslation((tx, ty, tz))
    return t


def resample(moving, d, A, t, interp=sitk.sitkLinear):
    return rt.from_sitk(
        sitk.Resample(moving, to_sitk(d, A), t, interp, 0.0, sitk.sitkFloat32)
    )


def norm(x):
    nz = x[x > 0]
    return np.clip(x / (np.percentile(nz, 99) if nz.size else 1), 0, 1)


def render(d, m, out, at=None, title="", contour=None, tile=12):
    at = at or [s // 2 for s in d.shape]
    F, M = norm(d), norm(m)
    nzi = np.argwhere(d > np.percentile(d[d > 0], 50) * 0.3)
    lo, hi = nzi.min(0), nzi.max(0) + 1
    fig, ax = plt.subplots(2, 3, figsize=(21, 14))
    planes = [
        ("sagittal", lambda X: X[at[0], lo[1] : hi[1], lo[2] : hi[2]]),
        ("coronal", lambda X: X[lo[0] : hi[0], at[1], lo[2] : hi[2]]),
        ("axial", lambda X: X[lo[0] : hi[0], lo[1] : hi[1], at[2]]),
    ]
    for k, (name, cut) in enumerate(planes):
        f, mm = np.rot90(cut(F)), np.rot90(cut(M))
        ax[0, k].imshow(np.stack([f, mm, np.zeros_like(f)], -1))
        ax[0, k].set_title(
            f"{name} @ {at}: red = reference, green = moving, yellow = agreement",
            fontsize=11,
        )
        yy, xx = np.indices(f.shape)
        cb = ((yy // tile + xx // tile) % 2).astype(bool)
        ax[1, k].imshow(np.where(cb, f, mm), cmap="gray")
        ax[1, k].set_title(f"{name}: checkerboard reference / moving", fontsize=11)
        if contour is not None:
            for a in ax[:, k]:
                a.contour(
                    np.rot90(cut(contour.astype(float))),
                    levels=[0.5],
                    colors="cyan",
                    linewidths=1.5,
                )
        for a in ax[:, k]:
            a.axis("off")
    fig.suptitle(title, fontsize=13)
    plt.tight_layout()
    plt.savefig(out, dpi=45)
    plt.close()


if __name__ == "__main__":
    patient, raw_series, ref_name, out = sys.argv[1:5]
    params = [float(x) for x in sys.argv[5:11]]
    at = (
        [int(v) for v in sys.argv[sys.argv.index("--at") + 1].split(",")]
        if "--at" in sys.argv
        else None
    )
    d, A = load_ref(patient, ref_name)
    moving = read_series(rt.series_dir(patient, raw_series))
    c = head_center(d, A)
    t = transform(params, c)
    m = resample(moving, d, A, t)
    both = (d > 0) & (m > 0)
    nmi = np.corrcoef(d[both], m[both])[0, 1] if both.sum() > 100 else float("nan")
    render(
        d,
        m,
        out,
        at,
        f"{patient} {raw_series}  params rx,ry,rz,tx,ty,tz = {params}  (corr on overlap {nmi:.3f})",
    )
    print(
        "center LPS",
        np.round(c, 1),
        "| moving covers",
        round(both.sum() / max((d > 0).sum(), 1), 3),
        "of reference head | corr",
        round(nmi, 3),
    )
