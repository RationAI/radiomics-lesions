"""Save whole MRI and dose volumes as 1 mm isotropic NIfTI files."""

import itertools
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import ray
from scipy.ndimage import affine_transform
from tqdm import tqdm


MANIFEST_PATH = Path("manifest.json")
DATASET_ROOT: Path | None = None  # None uses dataset_root from the manifest.
OUTPUT_DIRECTORY = Path("/mnt/projects/radiomics/isotropic_scans_1mm")
SPACING_MM = 1.0
CLIP_PERCENTILES = (0.5, 99.5)


def resample_volume(
    image: nib.Nifti1Image, statistics: dict | None = None
) -> nib.Nifti1Image:
    """Resample the entire physical field of view onto a 1 mm RAS grid."""
    if len(image.shape) != 3:
        raise ValueError(f"Expected a 3D volume, got {image.shape}")
    units = image.header.get_xyzt_units()[0]
    if units not in ("unknown", "mm"):
        raise ValueError(f"Expected NIfTI spatial units in mm, got {units!r}")
    # Bound voxel edges, including oblique/flipped inputs, without cutting off anatomy.
    corners = np.array(list(itertools.product(*[(-0.5, n - 0.5) for n in image.shape])))
    world = nib.affines.apply_affine(image.affine, corners)
    lower, upper = world.min(0), world.max(0)
    shape = tuple(np.ceil((upper - lower) / SPACING_MM).astype(int))
    affine = np.diag([SPACING_MM, SPACING_MM, SPACING_MM, 1.0])
    affine[:3, 3] = lower + SPACING_MM / 2
    transform = np.linalg.solve(image.affine, affine)
    data = np.asarray(image.dataobj, dtype=np.float32)
    if not np.isfinite(data).all():
        raise ValueError("Source scan contains NaN or infinite intensities")
    if statistics is not None:
        data = zscore(data, statistics)
    output = affine_transform(
        data,
        transform[:3, :3],
        transform[:3, 3],
        output_shape=shape,
        order=1,
        mode="constant",
        cval=0.0,
        prefilter=False,
    )
    result = nib.Nifti1Image(output, affine)
    result.header.set_xyzt_units("mm")
    result.set_qform(affine, code=1)
    result.set_sform(affine, code=1)
    return result


def scan_statistics(image: nib.Nifti1Image) -> dict:
    """Compute clipping bounds and clipped whole-scan statistics, including zeros."""
    if len(image.shape) != 3:
        raise ValueError(f"Expected a 3D volume, got {image.shape}")
    # Own this buffer: percentile partitioning may reorder it, which is harmless
    # for statistics but must never modify the source image or its cached data.
    data = np.array(image.dataobj, dtype=np.float32, copy=True)
    if not np.isfinite(data).all():
        raise ValueError("MRI scan contains NaN or infinite intensities")
    lower, upper = np.percentile(data, CLIP_PERCENTILES, overwrite_input=True)
    np.clip(data, lower, upper, out=data)
    mean = float(data.mean(dtype=np.float64))
    # Accumulate variance in planes to avoid another full-volume float64 buffer.
    variance = (
        sum(np.square(plane.astype(np.float64) - mean).sum() for plane in data)
        / data.size
    )
    return {
        "clip_lower": float(lower),
        "clip_upper": float(upper),
        "mean": mean,
        "std": float(np.sqrt(variance)),
    }


def zscore(data: np.ndarray, statistics: dict) -> np.ndarray:
    """Clip and normalize source voxels using shared whole-scan statistics."""
    if statistics["std"] == 0:
        return np.zeros_like(data)
    clipped = np.clip(data, statistics["clip_lower"], statistics["clip_upper"])
    return (
        (clipped.astype(np.float64) - statistics["mean"]) / statistics["std"]
    ).astype(np.float32)


@ray.remote(num_cpus=1, memory=4.5 * 1024**3)
def preprocess_patient(
    patient: dict, root: Path, registration: str, output: Path
) -> dict:
    """Save each distinct MRI once and one full dose volume per patient."""
    source_dir = root / patient["patient_id"] / registration
    prefix = Path(patient["patient_id"])
    (output / prefix).mkdir(parents=True, exist_ok=True)
    volumes = {}

    def save_volume(filename: str, relative: Path, normalize: bool) -> dict:
        image = nib.load(source_dir / filename)
        statistics = scan_statistics(image) if normalize else None
        resampled = resample_volume(image, statistics)
        nib.save(resampled, output / relative)
        return {
            "image": relative.as_posix(),
            "dimensions_px": list(resampled.shape),
            "affine_xyz": resampled.affine.tolist(),
            "normalization": statistics,
        }

    radiation = save_volume(patient["radiation"], prefix / "dose.nii", False)
    result = {
        "patient_id": patient["patient_id"],
        "radiation": radiation["image"],
        "radiation_affine_xyz": radiation["affine_xyz"],
        "radiation_dimensions_px": radiation["dimensions_px"],
        "source_radiation": patient["radiation"],
        "lesions": [],
    }
    for lesion in patient["lesions"]:
        prepared = {
            "lesion_id": lesion["lesion_id"],
            "radiation": radiation["image"],
            "scans": [],
        }
        for scan in sorted(lesion["scans"], key=lambda scan: scan["scan_number"]):
            if scan["image"] not in volumes:
                volumes[scan["image"]] = save_volume(
                    scan["image"], prefix / f"scan_{len(volumes):03d}.nii", True
                )
            # Source voxel bboxes and masks belong to the original grid only.
            prepared["scans"].append(
                {
                    **{
                        k: v
                        for k, v in scan.items()
                        if k
                        not in ("image", "mask", "bbox_voxel", "foreground_voxel_count")
                    },
                    **volumes[scan["image"]],
                    "source": scan,
                }
            )
        result["lesions"].append(prepared)
    return result


def main(manifest_path: Path, output: Path, root: Path | None) -> Path:
    """Write a new dataset directory; publish its manifest only after all volumes succeed."""
    manifest = json.loads(manifest_path.read_text())
    root = (root or Path(manifest["dataset_root"])).expanduser().resolve()
    output = output.expanduser().resolve()
    if not root.is_dir():
        raise ValueError(f"Input directory does not exist: {root}")
    patients = manifest["patients"]
    if len({p["patient_id"] for p in patients}) != len(patients):
        raise ValueError("Duplicate patient IDs")
    for patient in patients:
        if len({l["lesion_id"] for l in patient["lesions"]}) != len(patient["lesions"]):
            raise ValueError(f"Duplicate lesion IDs: {patient['patient_id']}")
        for part in [
            patient["patient_id"],
            *(str(l["lesion_id"]) for l in patient["lesions"]),
        ]:
            if part in ("", ".", "..") or "/" in part or "\\" in part:
                raise ValueError(f"Invalid patient or lesion ID: {part!r}")
    # Refuse existing destinations to prevent replacing raw scans or mixing runs.
    output.mkdir(parents=True, exist_ok=False)
    pending = {
        preprocess_patient.remote(
            patient, root, manifest["registration_directory"], output
        ): index
        for index, patient in enumerate(patients)
    }
    records = [None] * len(patients)
    with tqdm(total=len(patients), desc="Preprocessing", unit="patient") as progress:
        while pending:
            ready, _ = ray.wait(list(pending), num_returns=1)
            reference = ready[0]
            records[pending.pop(reference)] = ray.get(reference)
            progress.update(1)
    result = {
        "schema_version": "preprocessed-volumes-1.0",
        "dataset_root": str(output),
        "path_resolution": "dataset_root / image_or_radiation_path",
        "source_manifest": str(manifest_path.resolve()),
        "source_dataset_root": str(root),
        "source_registration_directory": manifest["registration_directory"],
        "preprocessing": {
            "format": "NIfTI (.nii), full volume, XYZ array order",
            "spacing_mm": [SPACING_MM] * 3,
            "orientation": "RAS",
            "dtype": "float32",
            "interpolation": "linear",
            "padding_value": 0,
            "mri_normalization": "clipped whole-scan z-score over all voxels, population std",
            "clip_percentiles": list(CLIP_PERCENTILES),
            "normalization_order": "clip and normalize source voxels before resampling",
            "constant_scan": "zeros",
            "dose_normalization": "none; original units preserved",
            "affine_convention": "affine_xyz maps XYZ voxel indices to RAS millimeters",
        },
        "patients": records,
    }
    path = output / "manifest.json"
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    return path


if __name__ == "__main__":
    main(MANIFEST_PATH, OUTPUT_DIRECTORY, DATASET_ROOT)
