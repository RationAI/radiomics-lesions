# Building the corrected dataset

Turns the registered export (`paths.EXPORT`, read-only) and the raw DICOM (`data/`) into
`/mnt/projects/radiomics/registered_raw_data`: 92 patients, 375 MR scans, 586 lesion masks, 92 dose volumes. All
files of a patient share one grid. The dataset folder has a `REPORT.md` with every correction and open question,
and a `provenance.json` per patient.

What is corrected:

- **Geometry.** Exported files carried the affine of their own source scan although they had been resampled to a
  common grid. The true grid is recovered by matching each reference scan to its raw DICOM (`run_geom.py`).
- **Registration.** One of the two exported variants is kept per scan. Two scans that failed or were missing are
  registered by hand.
- **Dose.** Misplaced in 11 patients and re-placed through a planning CT to MR alignment; 8 patients use a 1 mm
  recalculation; 2 get their second plan added.
- **Intensities and names.** Scanner offsets and negative interpolation voxels are removed; inconsistent lesion and
  scan names are fixed.

## Run

All locations are in `paths.py`. Planning CTs and recalculated doses are unzipped by hand into `outputs/raw_extra`.
Every command below continues where it stopped.

```bash
uv venv .venv-preprocessing
uv pip install --python .venv-preprocessing/bin/python -r preprocessing/registered_dataset/requirements.txt
source .venv-preprocessing/bin/activate && cd preprocessing/registered_dataset

python inventory.py              # headers and statistics of raw and exported files
python regquality.py             # compares the two registration variants
python dosecheck.py              # finds doses that miss every lesion
python run_geom.py               # recovers the true grids
python build.py --dry-run        # lists planned changes; without the flag, writes the dataset
python run_verify.py             # compares the result with the export and the raw DICOM

python apply_manual.py           # two hand-registered scans
python dose_inventory.py
python apply_dose.py 1           # doses placed through the planning CT
python apply_dose.py 2           # recalculated doses
python apply_group3.py           # second plans
python sweep_sequences.py        # acquisition parameters, used by lesion_prognosis/acquisition.py
```

`run_verify.py` checks the plain build, so run it before the manual steps: they change files on purpose.

## Local settings

Decisions about individual patients are not in git. The scripts read them from `outputs/fix/`:

- `corrections.json`: which export variant to use, scans to exclude, renamed scans and lesions, and which patients
  need which dose correction. Its structure is described by the code that reads it in `build.py` and `group3.py`.
- `manual/`: approved registration parameters and transforms. These cannot be recomputed without a visual review, so
  **keep a backup**. They were made with `manual.py` (scans), `dose_refine.py` and `dose_check.py` (CT to MR),
  `dose_recalc.py` (recalculated doses) and `group3.py` (second plans). Rerunning those overwrites them.
