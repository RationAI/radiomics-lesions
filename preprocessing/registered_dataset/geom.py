"""Recover the true world geometry of the exported grids and verify it against the raw reference DICOM."""

import json
import re
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import paths
import pydicom
import SimpleITK as sitk


RAW = paths.RAW
EXP = paths.EXPORT
CACHE = paths.CACHE


def read_series(folder):
    files = [
        f
        for f in Path(folder).rglob("*.dcm")
        if pydicom.dcmread(f, stop_before_pixels=True).Modality in ("MR", "CT")
    ]
    r = sitk.ImageSeriesReader()
    ids = r.GetGDCMSeriesIDs(str(files[0].parent))
    names = (
        r.GetGDCMSeriesFileNames(str(files[0].parent), ids[0])
        if len(ids) == 1
        else None
    )
    if names is None:  # several series in one folder: take the one with most files
        names = max(
            (r.GetGDCMSeriesFileNames(str(files[0].parent), i) for i in ids), key=len
        )
    r.SetFileNames(names)
    return r.Execute()


def true_affine(img, shift="center"):
    """Directions/origin from the (source-derived) sform, spacing from pixdim."""
    S = img.header.get_sform()
    pix = np.array(img.header["pixdim"][1:4], float)
    src = np.linalg.norm(S[:3, :3], axis=0)
    D = S[:3, :3] / src
    A = np.eye(4)
    A[:3, :3] = D * pix
    A[:3, 3] = S[:3, 3]
    if shift == "corner":  # align voxel corners instead of first voxel centres
        A[:3, 3] = S[:3, 3] + D @ ((pix - src) / 2)
    return A


def to_sitk(arr, A):
    """Numpy (i,j,k) + RAS affine -> SimpleITK image in LPS."""
    im = sitk.GetImageFromArray(np.ascontiguousarray(np.transpose(arr, (2, 1, 0))))
    flip = np.diag([-1, -1, 1])
    M = flip @ A[:3, :3]
    sp = np.linalg.norm(M, axis=0)
    im.SetSpacing(sp.tolist())
    im.SetDirection((M / sp).flatten().tolist())
    im.SetOrigin((flip @ A[:3, 3]).tolist())
    return im


def raw_dir(patient, series_desc):
    key = re.sub(r"^MR \d+ ", "", series_desc)
    return [
        d
        for d in (RAW / patient).rglob("*")
        if d.is_dir()
        and re.sub(r"^MR \d+ ", "", d.name) == key
        and d.name.startswith("MR")
    ][0]


if __name__ == "__main__":
    for patient in sys.argv[1:]:
        e = json.loads((CACHE / f"exp__{patient}.json").read_text())
        fx = [
            p["name"]
            for p in e["pairs"]
            if p.get("frac_diff") == 0
            and p["name"].startswith("MR")
            and "RTSTRUCT" not in p["name"]
        ][0]
        img = nib.load(EXP / patient / "_registered" / fx)
        data = np.asarray(img.dataobj, np.float32)
        rawimg = read_series(raw_dir(patient, fx.replace("_registered.nii", "")))
        for shift in ("center", "corner"):
            ref = to_sitk(data, true_affine(img, shift))
            res = sitk.GetArrayFromImage(
                sitk.Resample(
                    rawimg,
                    ref,
                    sitk.Transform(),
                    sitk.sitkLinear,
                    0.0,
                    sitk.sitkFloat32,
                )
            ).transpose(2, 1, 0)
            m = (res > 0) & (data > 0)
            print(
                patient,
                fx[:26],
                shift,
                "corr %.4f" % np.corrcoef(res[m][::50], data[m][::50])[0, 1],
                "overlap",
                round(m.mean() / max((data > 0).mean(), 1e-9), 3),
            )
        # what the current sform gives
        ref = to_sitk(data, img.affine)
        res = sitk.GetArrayFromImage(
            sitk.Resample(
                rawimg, ref, sitk.Transform(), sitk.sitkLinear, 0.0, sitk.sitkFloat32
            )
        ).transpose(2, 1, 0)
        m = (res > 0) & (data > 0)
        print(
            patient,
            "stored sform corr %.4f"
            % (
                np.corrcoef(res[m][::50], data[m][::50])[0, 1]
                if m.sum() > 100
                else float("nan")
            ),
        )


def candidate_affines(src, shape, pix):
    """All axis permutations/flips of the source scan box that fit the exported grid (corner-aligned), as RAS affines."""
    import itertools

    D = np.array(src.GetDirection()).reshape(3, 3)
    s = np.array(src.GetSpacing())
    N = np.array(src.GetSize())
    o = np.array(src.GetOrigin())
    lo = o - D @ (s / 2)  # LPS position of the outer corner of source voxel (0,0,0)
    ext = N * s
    out = []
    for perm in itertools.permutations(range(3)):
        if not np.allclose(
            np.array(shape) * pix, ext[list(perm)], rtol=0.02, atol=pix.max() * 1.5
        ):
            continue
        for signs in itertools.product([1, -1], repeat=3):
            cols = np.stack([signs[a] * D[:, perm[a]] for a in range(3)], 1)
            corner = lo + sum(
                D[:, perm[a]] * ext[perm[a]] for a in range(3) if signs[a] < 0
            )
            org = corner + cols @ (pix / 2)
            flip = np.diag([-1, -1, 1])
            A = np.eye(4)
            A[:3, :3] = flip @ cols * pix
            A[:3, 3] = flip @ org
            out.append(((perm, signs), A))
    return out


def fit_geometry(patient, fixed_name, step=3):
    img = nib.load(EXP / patient / "_registered" / fixed_name)
    data = np.asarray(img.dataobj[::step, ::step, ::step], np.float32)
    pix = np.array(img.header["pixdim"][1:4], float)
    src = read_series(raw_dir(patient, fixed_name.replace("_registered.nii", "")))
    res = []
    for key, A in candidate_affines(src, img.shape, pix):
        As = A.copy()
        As[:3, :3] = A[:3, :3] * step  # downsampled grid, same voxel-0 centre
        r = sitk.GetArrayFromImage(
            sitk.Resample(
                src,
                to_sitk(data, As),
                sitk.Transform(),
                sitk.sitkLinear,
                0.0,
                sitk.sitkFloat32,
            )
        ).transpose(2, 1, 0)
        m = (r > 0) & (data > 0)
        c = float(np.corrcoef(r[m], data[m])[0, 1]) if m.sum() > 1000 else -1
        res.append((c, key, A))
    res.sort(key=lambda x: -x[0])
    return res
