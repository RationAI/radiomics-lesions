# Offline whole-volume preprocessing

Edit the constants at the top of `scripts/preprocess_scans.py`:

```python
MANIFEST_PATH = Path("manifest.json")
DATASET_ROOT: Path | None = None
OUTPUT_DIRECTORY = Path("/mnt/projects/radiomics/isotropic_scans_1mm")
SPACING_MM = 1.0
CLIP_PERCENTILES = (0.5, 99.5)
```

Run from the repository root:

```bash
uv run python scripts/preprocess_scans.py
```

`DATASET_ROOT = None` uses the input manifest's dataset root. The destination must
not already exist. Source files are never overwritten. A failed run leaves partial
output; the output manifest is written only after all patient tasks succeed.

Each distinct MRI referenced by a patient's lesions is saved once as an
uncompressed float32 `.nii` file. The entire scan is resampled with linear
interpolation onto a RAS-aligned grid with 1 mm spacing in each axis. The grid
covers the original voxel-edge bounds in physical space, including flipped and
oblique inputs. Dimensions vary by scan; no lesion cropping or resizing to a
fixed voxel count is performed. Oblique inputs can introduce empty surrounding
space in the axis-aligned output. NIfTI affines, qform, sform and millimeter units
are written for the output geometry.

MRI intensities are clipped at the whole-scan 0.5th/99.5th percentiles. Mean and
population standard deviation are calculated after clipping, including background
zeros. Z-score normalization happens before resampling. Constant scans become
zeros, and out-of-volume padding is zero in normalized space. Because interpolation
and padding follow normalization, saved scans need not have exactly zero mean or
unit variance. Nonfinite intensities cause a failure. Input spatial units must be
millimeters or unspecified (assumed millimeters).

The full radiation volume is saved once per patient on its own 1 mm RAS grid.
Dose values retain their original units and are not clipped or normalized. Its
affine preserves physical alignment with MRI, but its array dimensions and origin
can differ. Masks are not exported.

The output manifest uses `preprocessed-volumes-1.0`. Image and radiation paths
resolve directly relative to `dataset_root`. It preserves patient/lesion IDs,
scan labels, output dimensions and affines, and MRI normalization statistics.
Lesions sharing an MRI reference the same saved file. Original scan records,
including masks and bounding boxes, remain under `source`; these coordinates
refer to the raw grid, not the resampled grid. No output voxel bbox is claimed.

The training loader consumes the whole-volume manifest directly. It reads the
already-normalized MRI files as CZYX tensors and keeps variable sizes in a list.
The encoder processes scans separately, padding each axis to a multiple of 32
voxels for MARS (the default), or 16 for DINOv3D. MARS pools its final spatial
feature map; DINOv3D returns its CLS token. The model does not normalize again.
Training augmentation applies to MRI only; radiation fields and files are ignored.
Use `data.manifest=/path/to/manifest.json` and optionally `data.root=/new/location`.
Full-volume training needs more encoder memory than training on small crops.
The MRI-only model cannot restore old checkpoints containing radiation modules.

Ray uses one task per patient and initializes automatically. Each task processes
volumes sequentially and returns metadata only. Full-volume processing uses more
memory than ROI resampling; only metadata is retained between scans.
