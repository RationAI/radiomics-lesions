"""Resumable inventory of raw DICOM (data/) vs exported NIfTI (preprocessed/). One cache JSON per patient folder."""

import collections
import json
from concurrent.futures import ProcessPoolExecutor, as_completed

import nibabel as nib
import numpy as np
import paths
import pydicom


RAW = paths.RAW
EXP = paths.EXPORT
CACHE = paths.CACHE
REGS = ("_registered", "_registered_using_binarized_MR")


def dicom_dir(d):
    res = {
        "dir": str(d.relative_to(RAW)),
        "modalities": collections.Counter(),
        "series": {},
        "rtstruct": [],
        "rtdose": [],
        "errors": [],
    }
    for f in sorted(d.glob("*.dcm")):
        try:
            ds = pydicom.dcmread(f, stop_before_pixels=True)
        except Exception as e:
            res["errors"].append(f"{f.name}: {e}")
            continue
        m = str(ds.get("Modality", "?"))
        res["modalities"][m] += 1
        if m in ("MR", "CT"):
            s = res["series"].setdefault(
                str(ds.SeriesInstanceUID),
                {
                    "modality": m,
                    "n": 0,
                    "desc": str(ds.get("SeriesDescription", "")),
                    "date": str(ds.get("SeriesDate", "") or ds.get("StudyDate", "")),
                    "rows": int(ds.Rows),
                    "cols": int(ds.Columns),
                    "pixel_spacing": [float(x) for x in ds.get("PixelSpacing", [0, 0])],
                    "slice_thickness": float(ds.get("SliceThickness", 0) or 0),
                    "bits_stored": int(ds.get("BitsStored", 0)),
                    "pixel_rep": int(ds.get("PixelRepresentation", 0)),
                    "slope": set(),
                    "intercept": set(),
                    "frame_uid": str(ds.get("FrameOfReferenceUID", "")),
                    "sop": [],
                    "ipp": [],
                    "iop": set(),
                    "max_px_tag": [],
                },
            )
            s["n"] += 1
            s["sop"].append(str(ds.SOPInstanceUID))
            s["slope"].add(float(ds.get("RescaleSlope", 1) or 1))
            s["intercept"].add(float(ds.get("RescaleIntercept", 0) or 0))
            if "ImagePositionPatient" in ds:
                s["ipp"].append([float(x) for x in ds.ImagePositionPatient])
            if "ImageOrientationPatient" in ds:
                s["iop"].add(
                    tuple(round(float(x), 4) for x in ds.ImageOrientationPatient)
                )
            if "LargestImagePixelValue" in ds:
                s["max_px_tag"].append(int(ds.LargestImagePixelValue))
        elif m == "RTSTRUCT":
            refs = {}
            for c in ds.get("ROIContourSequence", []):
                sops = set()
                npts = 0
                nc = 0
                for ct in c.get("ContourSequence", []):
                    nc += 1
                    npts += int(ct.get("NumberOfContourPoints", 0))
                    for ci in ct.get("ContourImageSequence", []):
                        sops.add(str(ci.ReferencedSOPInstanceUID))
                refs[int(c.ReferencedROINumber)] = {
                    "n_contours": nc,
                    "n_points": npts,
                    "ref_sops": sorted(sops),
                }
            rois = []
            for r in ds.get("StructureSetROISequence", []):
                rr = refs.get(
                    int(r.ROINumber), {"n_contours": 0, "n_points": 0, "ref_sops": []}
                )
                rois.append({"name": str(r.ROIName), "number": int(r.ROINumber), **rr})
            ref_series = [
                str(se.SeriesInstanceUID)
                for fr in ds.get("ReferencedFrameOfReferenceSequence", [])
                for st in fr.get("RTReferencedStudySequence", [])
                for se in st.get("RTReferencedSeriesSequence", [])
            ]
            res["rtstruct"].append(
                {
                    "file": f.name,
                    "label": str(ds.get("StructureSetLabel", "")),
                    "rois": rois,
                    "ref_series": ref_series,
                }
            )
        elif m == "RTDOSE":
            res["rtdose"].append(
                {
                    "file": f.name,
                    "rows": int(ds.Rows),
                    "cols": int(ds.Columns),
                    "frames": int(ds.get("NumberOfFrames", 1)),
                    "spacing": [float(x) for x in ds.PixelSpacing],
                    "grid_scaling": float(ds.get("DoseGridScaling", 1)),
                    "units": str(ds.get("DoseUnits", "")),
                    "type": str(ds.get("DoseType", "")),
                    "summation": str(ds.get("DoseSummationType", "")),
                    "bits": int(ds.BitsStored),
                    "offsets": [float(x) for x in ds.get("GridFrameOffsetVector", [])][
                        :3
                    ],
                }
            )
    res["modalities"] = dict(res["modalities"])
    for s in res["series"].values():
        s["slope"] = sorted(s["slope"])
        s["intercept"] = sorted(s["intercept"])
        s["iop"] = [list(x) for x in s["iop"]]
        s["max_px_tag"] = max(s["max_px_tag"]) if s["max_px_tag"] else None
    return res


def nifti(p):
    try:
        img = nib.load(p)
        hdr = img.header
        d = np.asarray(img.dataobj)
        fin = np.isfinite(d) if d.dtype.kind == "f" else np.ones(d.shape, bool)
        nz = (d != 0) & fin
        info = {
            "name": p.name,
            "shape": list(d.shape),
            "stored_dtype": str(img.get_data_dtype()),
            "array_dtype": str(d.dtype),
            "zooms": [float(z) for z in hdr.get_zooms()],
            "affine": img.affine.round(4).tolist(),
            "qform_code": int(hdr["qform_code"]),
            "sform_code": int(hdr["sform_code"]),
            "scl_slope": float(hdr["scl_slope"]),
            "scl_inter": float(hdr["scl_inter"]),
            "n_nonfinite": int((~fin).sum()),
            "min": float(d[fin].min()),
            "max": float(d[fin].max()),
            "mean": float(d[fin].mean()),
            "nonzero_frac": float(nz.mean()),
            "n_nonzero": int(nz.sum()),
            "n_negative": int((d < 0).sum()),
            "size_bytes": p.stat().st_size,
            "integer_valued": bool(np.all(np.mod(d[fin], 1) == 0))
            if d.dtype.kind == "f"
            else True,
        }
        u = np.unique(d[fin])
        info["n_unique"] = int(u.size)
        info["unique_head"] = u[:8].tolist()
        if nz.any():
            info["nz_pct"] = np.percentile(d[nz], [0.5, 1, 50, 99, 99.5]).tolist()
            idx = np.argwhere(nz)
            info["bbox_nz"] = [idx.min(0).tolist(), idx.max(0).tolist()]
            b = np.zeros(d.shape, bool)
            b[0] = b[-1] = True
            b[:, 0] = b[:, -1] = True
            b[:, :, 0] = b[:, :, -1] = True
            info["border_nonzero"] = int((nz & b).sum())
            # count of zero voxels strictly inside the nonzero bbox (holes / cropped background)
        return info
    except Exception as e:
        return {"name": p.name, "error": repr(e)}


def pair_diff(a, b):
    try:
        ia, ib = nib.load(a), nib.load(b)
        r = {
            "name": a.name,
            "shape_a": list(ia.shape),
            "shape_b": list(ib.shape),
            "affine_maxdiff": float(np.abs(ia.affine - ib.affine).max()),
        }
        if ia.shape == ib.shape:
            da, db = (
                np.asarray(ia.dataobj, np.float32),
                np.asarray(ib.dataobj, np.float32),
            )
            ma, mb = da != 0, db != 0
            r["frac_diff"] = float((da != db).mean())
            r["max_abs_diff"] = float(np.abs(da - db).max())
            r["nz_a"] = int(ma.sum())
            r["nz_b"] = int(mb.sum())
            r["dice_nonzero"] = float(2 * (ma & mb).sum() / max(1, ma.sum() + mb.sum()))
            both = ma & mb
            if both.any():
                r["corr_on_overlap"] = (
                    float(np.corrcoef(da[both], db[both])[0, 1])
                    if both.sum() > 2
                    else None
                )
        return r
    except Exception as e:
        return {"name": a.name, "error": repr(e)}


def raw_patient(name):
    out = CACHE / f"raw__{name}.json"
    if out.exists():
        return name
    dirs = sorted({p.parent for p in (RAW / name).rglob("*.dcm")})
    out.write_text(
        json.dumps(
            {
                "patient": name,
                "dirs": [dicom_dir(d) for d in dirs],
                "other_files": sorted(
                    str(p.relative_to(RAW))
                    for p in (RAW / name).rglob("*")
                    if p.is_file() and p.suffix != ".dcm"
                ),
            }
        )
    )
    return name


def exp_patient(name):
    out = CACHE / f"exp__{name}.json"
    if out.exists():
        return name
    pdir = EXP / name
    res = {
        "patient": name,
        "entries": sorted(str(p.relative_to(pdir)) for p in pdir.rglob("*")),
        "regs": {},
        "pairs": [],
    }
    for reg in REGS:
        if (pdir / reg).is_dir():
            res["regs"][reg] = [
                nifti(p) for p in sorted((pdir / reg).iterdir()) if p.is_file()
            ]
    a, b = pdir / REGS[0], pdir / REGS[1]
    if a.is_dir() and b.is_dir():
        res["pairs"] = [
            pair_diff(fa, b / fa.name)
            for fa in sorted(a.iterdir())
            if (b / fa.name).exists()
        ]
    out.write_text(json.dumps(res))
    return name


if __name__ == "__main__":
    CACHE.mkdir(parents=True, exist_ok=True)
    raw_names = sorted(p.name for p in RAW.iterdir() if p.is_dir())
    exp_names = sorted(p.name for p in EXP.iterdir() if p.is_dir() and p.name != "info")
    with ProcessPoolExecutor(8) as ex:
        futs = [ex.submit(raw_patient, n) for n in raw_names] + [
            ex.submit(exp_patient, n) for n in exp_names
        ]
        for i, f in enumerate(as_completed(futs), 1):
            try:
                f.result()
            except Exception as e:
                print("ERROR", repr(e), flush=True)
            if i % 20 == 0:
                print(f"{i}/{len(futs)}", flush=True)
    print("ALL DONE", flush=True)
