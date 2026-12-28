# Radiomics of brain metastases after radiotherapy

Can the next MRI outcome of an individual treated brain metastasis be predicted from its planning scan and the
follow-ups so far? This repository prepares the longitudinal MRI and dose data, tests frozen pretrained image
encoders with small classifiers, and contains an end-to-end training pipeline.

**Main result: no.** With the data available, no tested model predicts progressive disease (PD) or
pseudoprogression (PSP) reliably enough to use. The limit is the number of events: 46 PD or PSP outcomes
in 31 patients, and only 26 usable PD outcomes in 16 patients.

## Data

92 patients, 172 lesions and 375 contrast-enhanced T1 scans with 586 lesion masks and the planned radiation dose.
Each lesion has a label at every scan: stable (`MTS`, `KAVITA` for a resection cavity, `SD`, `PR`), `PD` or `PSP`.

Patient data, outcomes and per-patient settings are not part of the repository. The scripts expect:

| Path | Content |
|---|---|
| `data/` | Raw DICOM, one folder per patient |
| `/mnt/projects/radiomics/raw_data/preprocessed` | Registered NIfTI export, read-only |
| `/mnt/projects/radiomics/registered_raw_data` | Corrected dataset, built by step 1 |
| `outputs/` | Generated tables and reviewed per-patient settings (ignored by git) |
| `artifacts/` | Crops, embeddings and scores (ignored by git) |

## Repository

| Folder | Purpose |
|---|---|
| [`preprocessing/registered_dataset/`](preprocessing/registered_dataset/README.md) | Builds the corrected dataset: geometry, registration, dose, names |
| [`scripts/`](scripts/PREPROCESSING.md) | Scan dates, training manifest, whole scans at 1 mm |
| [`lesion_prognosis/`](lesion_prognosis/README.md) | Per-lesion prediction from frozen encoders, with all controls |
| [`ml/`](ml/README.md), `configs/` | End-to-end training that classifies each scan in a lesion's timeline |
| `docs/` | Earlier proposal and manifest audit |

## Preprocessing

1. **Corrected dataset.** Follow [its README](preprocessing/registered_dataset/README.md). The export has wrong
   affines, some failed registrations and misplaced doses, so start from the corrected dataset.
2. **Scan dates**, needed for the time between scans:

   ```bash
   uv run python scripts/extract_scan_dates.py data    # writes outputs/scan_dates.csv
   ```

3. **For per-lesion prediction**, cut a crop around every lesion:

   ```bash
   uv venv .venv-prognosis
   uv pip install --python .venv-prognosis/bin/python -r lesion_prognosis/requirements.txt
   .venv-prognosis/bin/python lesion_prognosis/extract_crops.py
   ```

4. **For end-to-end training**, resample whole scans to 1 mm:

   ```bash
   uv run python scripts/build_training_manifest.py /mnt/projects/radiomics/registered_raw_data \
     --registration-directory . --output manifest.json
   uv run python scripts/preprocess_scans.py
   ```

   `manifest.json` lists every patient, lesion and label, so it is generated locally and ignored by git.

## Per-lesion prediction

One sample is one lesion at one scan, from planning until its first PD; the target is the label at its next scan
(343 samples, 89 patients). An encoder pretrained elsewhere stays frozen and describes the lesion now and its change
since planning. A linear classifier or a tabular foundation model (TabPFN, TabICL) makes the prediction. Patients
never appear in both training and test folds, and settings were fixed in advance.

```bash
.venv-prognosis/bin/python lesion_prognosis/embed.py                          # AURORA, Dinov3d, FMCIB
.venv-prognosis/bin/python lesion_prognosis/evaluate.py --task next_event --heads linear
```

AUC with a 95% interval; 0.5 is chance:

| Features | Classifier | PD or PSP at next scan | PD at next scan |
|---|---|---|---|
| Handcrafted (size, growth, contrast, dose) | Linear | 0.52 [0.43, 0.63] | 0.57 [0.46, 0.67] |
| Handcrafted | TabICL | 0.53 [0.45, 0.63] | 0.67 [0.55, 0.79] |
| AURORA, crop resized to the lesion | Linear | 0.67 [0.60, 0.74] | 0.59 [0.49, 0.70] |
| AURORA, fixed 48 mm crop | Linear | 0.54 [0.45, 0.63] | 0.42 [0.32, 0.53] |
| Brain-Mets-Seg, fixed 128 mm crop | Linear | 0.59 [0.49, 0.71] | 0.49 [0.35, 0.65] |
| Brain-Mets-Seg | TabPFN | 0.58 [0.50, 0.68] | 0.63 [0.54, 0.77] |
| Brain-Mets-Seg | TabICL | 0.57 [0.47, 0.68] | 0.58 [0.44, 0.72] |

How to read this:

- The best PD-or-PSP score, AURORA at 0.67, disappears when crops are not resized by lesion size.
- Brain-Mets-Seg segments these lesions well (median Dice 0.84 on planning scans), and its features recover lesion
  size and resection cavities well (AUC 0.93 and 0.94). They do not carry a reliable prognosis: with the linear classifier
  neither target differs from chance (p = 0.13 and 0.60).
- Single results above 0.6 for PD are not confirmed. Many combinations were tried on 26 events, and the healthy
  opposite side of the brain scores as high with the linear classifier (0.59).

The [detailed report](lesion_prognosis/README.md) has every encoder, target and control, the implementation checks
and the excluded scans.

## End-to-end training

```bash
uv sync
uv run python -m ml trainer.accelerator=cuda trainer.precision=bf16-mixed
```

See [`ml/README.md`](ml/README.md). This model classifies each scan from that scan and earlier ones. It does not
forecast the next scan, so its scores are not comparable with the table above.

## Limits

- Few events from few patients: differences below about 0.1 AUC cannot be resolved.
- One dataset and no external validation.
- Outcome labels are the annotators' assessments, taken as given.
- Not a medical device; not for clinical use.

## Licences

Code: see [`LICENSE`](LICENSE). Pretrained weights are not included and keep their own licences; Dinov3d-Neuro is
non-commercial (CC-BY-NC-SA 4.0), Brain-Mets-Seg is Apache 2.0.
