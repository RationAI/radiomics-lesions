"""Raw DICOM helpers: read series, rasterise RTSTRUCT ROIs on a series grid, move things onto the patient grid."""

import json
from pathlib import Path

import numpy as np
import paths
import pydicom
import SimpleITK as sitk
from geom import RAW, to_sitk
from skimage.draw import polygon as fill_polygon


GEOM = paths.WORK / "geometry"


def grid_affine(patient):
    return np.array(json.loads((GEOM / f"{patient}.json").read_text())["affine"])


def grid_image(patient, arr):
    """Numpy array on the exported grid -> SimpleITK image with the recovered true geometry."""
    return to_sitk(np.asarray(arr, np.float32), grid_affine(patient))


def from_sitk(im):
    return sitk.GetArrayFromImage(im).transpose(2, 1, 0)


def series_dir(patient, raw_series_name):
    return [
        d
        for d in (RAW / patient).rglob("*")
        if d.is_dir() and d.name == raw_series_name
    ][0]


def rtstruct_for(series_folder):
    for f in sorted(Path(series_folder).rglob("*.dcm")):
        ds = pydicom.dcmread(f, stop_before_pixels=True)
        if ds.Modality == "RTSTRUCT":
            return pydicom.dcmread(f)


def rasterize(ds, roi_name, ref):
    """Binary mask of ROI `roi_name` on the grid of SimpleITK image `ref` (XOR of polygons per slice -> holes kept)."""
    num = {r.ROIName: r.ROINumber for r in ds.StructureSetROISequence}[roi_name]
    rc = next(c for c in ds.ROIContourSequence if c.ReferencedROINumber == num)
    size = ref.GetSize()
    out = np.zeros(size, bool)
    for ct in rc.get("ContourSequence", []):
        pts = np.asarray(ct.ContourData, float).reshape(-1, 3)
        idx = np.array(
            [ref.TransformPhysicalPointToContinuousIndex(tuple(p)) for p in pts]
        )
        k = int(round(idx[:, 2].mean()))
        if abs(idx[:, 2] - k).max() > 0.3 or not 0 <= k < size[2]:
            raise ValueError(
                f"contour of {roi_name} is not on a slice of the reference series"
            )
        rr, cc = fill_polygon(idx[:, 0], idx[:, 1], shape=size[:2])
        sl = np.zeros(size[:2], bool)
        sl[rr, cc] = True
        out[:, :, k] ^= sl
    im = sitk.GetImageFromArray(out.transpose(2, 1, 0).astype(np.uint8))
    im.CopyInformation(ref)
    return im


def resample_to_grid(
    img, patient, shape, transform=None, interp=sitk.sitkLinear, dtype=sitk.sitkFloat32
):
    ref = grid_image(patient, np.zeros(shape, np.float32))
    return from_sitk(
        sitk.Resample(img, ref, transform or sitk.Transform(), interp, 0.0, dtype)
    )


def mask_to_grid(mask_img, patient, shape, transform=None):
    """Partial-volume resample + 0.5 threshold (closer to contour geometry than nearest neighbour)."""
    return (
        resample_to_grid(
            sitk.Cast(mask_img, sitk.sitkFloat32), patient, shape, transform
        )
        >= 0.5
    )
