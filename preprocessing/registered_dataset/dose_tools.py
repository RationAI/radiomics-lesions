"""CT->MR rigid alignment for dose placement: readers, initial alignment, similarity, rendering, coverage checks."""

import json

import matplotlib
import nibabel as nib
import numpy as np
import paths
import pydicom
import SimpleITK as sitk


matplotlib.use("Agg")
import manual
import matplotlib.pyplot as plt
import rt
from geom import to_sitk


INV = json.loads((paths.WORK / "dose_inventory.json").read_text())
DST = manual.DST
STEP = 4


def read_ct(folder):
    r = sitk.ImageSeriesReader()
    ids = r.GetGDCMSeriesIDs(str(folder))
    names = max((r.GetGDCMSeriesFileNames(str(folder), i) for i in ids), key=len)
    names = [
        n for n in names if pydicom.dcmread(n, stop_before_pixels=True).Modality == "CT"
    ]
    r.SetFileNames(names)
    return sitk.Cast(r.Execute(), sitk.sitkFloat32)


def read_dose(f):
    d = pydicom.dcmread(f)
    a = (d.pixel_array * float(d.DoseGridScaling)).astype(np.float32)
    off = np.array(d.GridFrameOffsetVector, float)
    dz = float(np.median(np.diff(off))) if len(off) > 1 else 1.0
    assert np.allclose(np.diff(off), dz, atol=1e-3), "non-uniform dose frames"
    iop = np.array(d.ImageOrientationPatient, float)
    r_, c_ = iop[:3], iop[3:]
    n_ = np.cross(r_, c_)
    if dz < 0:
        a = a[::-1]
        off = off[::-1]
        dz = -dz
    im = sitk.GetImageFromArray(a)  # (frames, rows, cols) -> x=cols, y=rows, z=frames
    im.SetSpacing((float(d.PixelSpacing[1]), float(d.PixelSpacing[0]), dz))
    im.SetOrigin(tuple(np.array(d.ImagePositionPatient, float) + n_ * off[0]))
    im.SetDirection(tuple(np.stack([r_, c_, n_], 1).ravel()))
    return im


def body_mask_ct(ct, rs_file=None):
    """Patient body from HU (> -300), thin fixation mask/couch removed by opening, largest component, holes filled."""
    m = sitk.BinaryThreshold(ct, -300, 5000, 1, 0)
    m = sitk.BinaryMorphologicalOpening(m, [3, 3, 3])
    cc = sitk.RelabelComponent(sitk.ConnectedComponent(m), sortByObjectSize=True)
    m = sitk.BinaryThreshold(cc, 1, 1, 1, 0)
    m = sitk.BinaryFillhole(sitk.BinaryMorphologicalClosing(m, [3, 3, 3]))
    return sitk.Cast(m, sitk.sitkUInt8)


def world_points(mask_img, step=2):
    a = sitk.GetArrayViewFromImage(mask_img)[::step, ::step, ::step]
    k = np.argwhere(a > 0)[:, ::-1] * step
    D = np.array(mask_img.GetDirection()).reshape(3, 3)
    return (
        np.asarray(mask_img.GetOrigin()) + (k * np.asarray(mask_img.GetSpacing())) @ D.T
    )


def anchor(pts, slab=70):
    """Top of head (max LPS z) and LR/AP centre of the slab within `slab` mm below it."""
    top = pts[:, 2].max()
    s = pts[pts[:, 2] > top - slab]
    return np.array([s[:, 0].mean(), s[:, 1].mean(), top])


def head_mask_np(x):
    """Largest connected component of the thresholded head, holes filled (robust to background noise)."""
    from scipy import ndimage as ndi
    from skimage.filters import threshold_otsu

    v = x[x > 0]
    m = x > threshold_otsu(v[:: max(1, v.size // 2_000_000)]) * 0.5
    m = ndi.binary_opening(m, iterations=2)
    lab, n = ndi.label(m)
    if n > 1:
        m = lab == (np.bincount(lab.ravel())[1:].argmax() + 1)
    m = ndi.binary_closing(m, iterations=3)
    return np.stack([ndi.binary_fill_holes(sl) for sl in m], 0) | ndi.binary_fill_holes(
        m
    )


class Case:
    def __init__(self, pid, mr_name=None):
        self.pid = pid
        e = INV[pid]
        self.e = e
        self.patient = e["patient"]
        self.mr_name = mr_name or e["plan_mr"]
        img = nib.load(DST / self.patient / self.mr_name)
        self.step = step = max(
            1, int(round(1.2 / float(np.linalg.norm(img.affine[:3, 0]))))
        )
        self.mr = np.asarray(img.dataobj[::step, ::step, ::step], np.float32)
        self.A = img.affine.copy()
        self.A[:3, :3] *= step
        self.ref = to_sitk(self.mr, self.A)
        self.ct = read_ct(e["ct_dir"])
        self.body = body_mask_ct(self.ct, e["ct_rtstruct"])
        self.ct_body = sitk.Mask(self.ct, self.body, outsideValue=-1000)
        mr_head = head_mask_np(self.mr)
        mr_pts = (self.A[:3, :3] @ np.argwhere(mr_head)[::7].T).T + self.A[:3, 3]
        mr_pts[:, :2] *= -1  # RAS -> LPS
        self.center = mr_pts.mean(0)
        self.mr_head = mr_head
        self.t0 = anchor(world_points(self.body)) - anchor(
            mr_pts
        )  # translation that maps MR anchor onto CT anchor
        self.mr_masks = {
            f.name.split("RTSTRUCT-")[1].replace("_registered.nii", ""): np.asarray(
                nib.load(f).dataobj[::step, ::step, ::step]
            )
            > 0
            for f in (DST / self.patient).glob(
                self.mr_name.replace("_registered.nii", "") + " RTSTRUCT-*"
            )
        }

    def T(self, p):
        rx, ry, rz, tx, ty, tz = p
        t = sitk.Euler3DTransform()
        t.SetCenter(tuple(self.center))
        t.SetRotation(*np.deg2rad([rx, ry, rz]))
        t.SetTranslation(tuple(self.t0 + np.array([tx, ty, tz])))
        return t

    def to_grid(self, img, p, interp=sitk.sitkLinear, default=0.0):
        return rt.from_sitk(
            sitk.Resample(img, self.ref, self.T(p), interp, default, sitk.sitkFloat32)
        )

    def mi(self, p, bins=40):
        c = self.to_grid(self.ct_body, p, default=-1000)
        m = self.mr_head & (c > -500)
        if m.sum() < 1000:
            return -1.0
        h, _, _ = np.histogram2d(np.clip(c[m], -200, 1500), self.mr[m], bins=bins)
        pxy = h / h.sum()
        px, py = pxy.sum(1), pxy.sum(0)
        nz = pxy > 0
        return float(
            (pxy[nz] * np.log(pxy[nz] / (px[:, None] * py[None, :])[nz])).sum()
        )

    def head_dice(self, p):
        b = self.to_grid(sitk.Cast(self.body, sitk.sitkFloat32), p) > 0.5
        cov = self.to_grid(self.ct, p, default=-5000) > -4000
        h = self.mr_head & cov
        return float(2 * (b & h).sum() / max(1, (b & cov).sum() + h.sum()))

    def dose(self, p, files=None):
        files = files or [
            f for f, ok in zip(self.e["doses"], self.e["dose_for_match"]) if ok
        ]
        return sum(self.to_grid(read_dose(f), p) for f in files)

    def ct_roi(self, name, p):
        ds = pydicom.dcmread(self.e["ct_rtstruct"])
        return (
            self.to_grid(
                sitk.Cast(rt.rasterize(ds, name, self.ct), sitk.sitkFloat32), p
            )
            >= 0.5
        )

    def coverage(self, p, dose=None):
        dose = self.dose(p) if dose is None else dose
        out = {}
        for n, k in self.mr_masks.items():
            if k.any():
                v = dose[k]
                out[n] = dict(
                    mean=round(float(v.mean()), 2),
                    d95=round(float(np.percentile(v, 5)), 2),
                    vox=int(k.sum()),
                )
        return out, float(dose.max())

    def render(self, p, out, targets=(), dose=None, at=None, title=""):
        dose = self.dose(p) if dose is None else dose
        ct = self.to_grid(self.ct, p, default=-1000)
        les = (
            np.any(np.stack(list(self.mr_masks.values())), 0)
            if self.mr_masks
            else np.zeros(self.mr.shape, bool)
        )
        tg = {n: self.ct_roi(n, p) for n in targets}
        at = at or (
            [int(v) for v in np.argwhere(les).mean(0).round()]
            if les.any()
            else [int(v) for v in np.unravel_index(dose.argmax(), dose.shape)]
        )
        F = manual.norm(self.mr)
        dm = dose.max()
        nzi = np.argwhere(self.mr_head)
        lo, hi = nzi.min(0), nzi.max(0) + 1
        cuts = [
            ("sagittal", lambda X: X[at[0], lo[1] : hi[1], lo[2] : hi[2]]),
            ("coronal", lambda X: X[lo[0] : hi[0], at[1], lo[2] : hi[2]]),
            ("axial", lambda X: X[lo[0] : hi[0], lo[1] : hi[1], at[2]]),
        ]
        fig, ax = plt.subplots(2, 3, figsize=(21, 14))
        for k, (name, cut) in enumerate(cuts):
            r = lambda X: np.rot90(cut(X).astype(float))
            ax[0, k].imshow(r(F), cmap="gray")
            ax[0, k].contour(r(ct), levels=[300], colors="red", linewidths=0.7)
            ax[0, k].contour(
                r(self.mr_head), levels=[0.5], colors="yellow", linewidths=0.7
            )
            ax[0, k].set_title(
                f"{name}: plan MR + CT bone edge (red) + MR head outline (yellow)",
                fontsize=11,
            )
            ax[1, k].imshow(r(F), cmap="gray")
            if dm > 0:
                ax[1, k].contour(
                    r(dose),
                    levels=[0.5 * dm, 0.8 * dm, 0.95 * dm],
                    colors=["blue", "orange", "red"],
                    linewidths=1,
                )
            ax[1, k].contour(r(les), levels=[0.5], colors="cyan", linewidths=1.5)
            for n, m in tg.items():
                ax[1, k].contour(r(m), levels=[0.5], colors="lime", linewidths=1.2)
            ax[1, k].set_title(
                f"{name}: isodose 50/80/95% Dmax (blue/orange/red), MR lesions (cyan), CT targets {list(targets)} (green)",
                fontsize=10,
            )
            for a in ax[:, k]:
                a.axis("off")
        fig.suptitle(
            title or f"{self.patient} | CT->{self.mr_name} | params {p}", fontsize=13
        )
        plt.tight_layout()
        plt.savefig(out, dpi=45)
        plt.close()
