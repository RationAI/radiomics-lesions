# Per-lesion prognosis from frozen encoders

**Conclusion (2026-12-27): no usable or lesion-specific predictor of PD or PSP was found in this dataset.** The
best score (PD or PSP at next scan, 0.67) falls to 0.54 [0.45, 0.63] when crops are not resized by lesion size.
A stronger metastasis network (Brain-Mets-Seg) with linear, TabPFN and TabICL heads does not change this.

Question: given a lesion's planning scan and the follow-ups so far, will it progress next?
Independent of the older `ml/` training code (only its Dinov3d architecture file is reused).

## Run

Needs the corrected dataset, `outputs/scan_dates.csv` and `outputs/wrong_masks.json`; see the [main README](../README.md). `acquisition.py` also needs
`sweep_sequences.py` from the dataset preprocessing. Run everything from the repository root.

```bash
uv venv .venv-prognosis && uv pip install --python .venv-prognosis/bin/python -r lesion_prognosis/requirements.txt
.venv-prognosis/bin/python lesion_prognosis/extract_crops.py   # about 10 min, 8 CPUs
.venv-prognosis/bin/python lesion_prognosis/embed.py           # about 1 min, GPU
.venv-prognosis/bin/python lesion_prognosis/evaluate.py --task next_scan --heads linear
.venv-prognosis/bin/python lesion_prognosis/robustness.py next_scan
.venv-prognosis/bin/python lesion_prognosis/extract_opposite.py   # healthy-side control
.venv-prognosis/bin/python lesion_prognosis/controls.py embed      # lesion erased / lesion only
```

The `tabpfn` and `tabicl` heads need `tabpfn-v2-classifier.ckpt` (HF Prior-Labs/TabPFN-v2-clf) and
`tabicl-classifier-v2-20260212.ckpt` (HF jingang/TabICL) in `~/.cache/torch/hub/checkpoints`.
Tasks: `next_scan`, `six_months`, `from_plan`, `next_event`.

## Method

- One sample = one lesion at one scan from planning onward, before its first PD. Only that scan and
  earlier ones are used. The time to the next scan is not a feature.
- MTS, KAVITA, SD, PR = stable. Samples: 343 from 89 patients.
- 80 mm crops at 0.5 mm, centred on the lesion mask of the same scan.
- Encoders (frozen): AURORA (metastasis segmentation U-Net, T1c), Dinov3d-Neuro (brain MRI SSL),
  FMCIB (CT lesion SSL). Embedding now + change since planning, 16 PCA components each.
- 19 handcrafted features: volume, growth, contrast, shape, dose, history.
- 5-fold CV grouped by patient, 10 repeats (5 for tabular models). PCA and scaling fitted in training
  folds. Settings fixed in advance, not tuned. Intervals resample patients.

## Results (AUC, linear head, 95% interval)

**Read these with the section "Orientation" below: the AURORA numbers in this table come from one crop
orientation that turned out to be a lucky one. For PD or PSP use 0.67 [0.60, 0.74], not 0.71.**

| Target | Events | Handcrafted | AURORA | AURORA + handcrafted | Dinov3d | FMCIB |
|---|---|---|---|---|---|---|
| PD at next scan (primary) | 26 | 0.57 | 0.62 [0.47, 0.74] | 0.65 [0.52, 0.76] | 0.58 | 0.52 |
| PD or PSP at next scan | 46 | 0.52 | 0.71 [0.64, 0.79] | 0.67 [0.60, 0.76] | 0.48 | 0.54 |
| PD within 6 months | 31 | 0.60 | 0.62 [0.49, 0.74] | 0.64 [0.53, 0.75] | 0.55 | 0.64 |
| Any later PD, planning scan only | 26 | 0.61 | 0.52 [0.40, 0.62] | 0.61 [0.50, 0.73] | 0.54 | 0.54 |

Tabular models on the primary target: best TabPFN v2 0.66, best TabICL v2 0.67; no better than linear.

Checks (`robustness_*.txt`): label shuffling that keeps patient clusters, corrected for picking the best
of 7 feature sets, gives p=0.02 (primary), p=0.002 (PD or PSP), p=0.09 (6 months). There is no further
correction for the four targets. Scanner/year alone: 0.40, 0.52, 0.44.

## Orientation: how stable is the AURORA result? (`sensitivity.py`)

Mirroring a crop keeps the lesion and AURORA's overlap with the masks (mean Dice 0.47-0.49 in all six
orientations tried), so the AUC should not change. It does:

| Target | As reported | Left-right | Front-back | Both | Up-down | Mean | Embeddings averaged |
|---|---|---|---|---|---|---|---|
| PD or PSP at next scan | 0.71 | 0.60 | 0.66 | 0.48 | 0.62 | 0.61 | **0.67 [0.60, 0.74]** |
| PD at next scan | 0.63 | 0.59 | 0.52 | 0.45 | 0.57 | 0.55 | 0.59 [0.49, 0.70] |

Label shuffling, mean over the five orientations: p=0.007 for PD or PSP, p=0.16 for PD (`chance_flips.py`).
Zooming in or out: 0.62 / 0.61. PCA 4-32 components: 0.65-0.70. Three untrained copies: 0.48-0.53.

## Where the PD-or-PSP signal is

Flip-averaged embeddings (`sensitivity.py flips next_event`):

| Input | AUC | Intact minus this |
|---|---|---|
| Intact crop | 0.67 [0.60, 0.74] | |
| Lesion + 2 mm erased | 0.62 [0.53, 0.71] | [-0.03, +0.14] |
| Only the lesion + 2 mm visible | 0.48 [0.40, 0.55] | [+0.10, +0.29] |
| Healthy opposite side, same scan and zoom | 0.52 [0.41, 0.62] | [+0.03, +0.29] |
| Lesion site, fixed 48 mm field of view (no resizing by lesion size) | 0.54 [0.45, 0.63] | [+0.04, +0.22] |

- The signal is local to the lesion site, mostly in the tissue around it. In one orientation it survives
  erasing 5 mm around the lesion (0.68) and disappears at 10 mm (0.50).
- It depends on resizing each crop by lesion size. Either AURORA needs that zoom to see small lesions (it does
  for segmentation), or the zoom itself creates the signal. These data cannot separate the two.
- Not explained by acquisition (slice thickness, vendor, sequence: 0.52), scanner/year (0.52), location and
  size (0.48), or brightness and spread in shells around the lesion (`shells.py`, 0.54).
- By subgroup (one orientation): follow-up scans 0.76, planning scans 0.65 [0.49, 0.77]; cavities 0.74,
  intact lesions 0.70. Dropping any one patient changes the AUC by at most 0.02.

## Brain-Mets-Seg encoder (`qtim.py`, `embed_qtim.py`, `evaluate_qtim.py`)

[QTIM Brain-Mets-Seg](https://github.com/QTIM-Lab/Brain-Mets-Seg): five 3D U-Nets trained on 1,546 contrast T1 scans to
segment brain metastases. **It segments our lesions well but does not predict their outcome.**

Preprocessing follows the authors: 1 mm, SynthStrip skull strip, N4, z-score inside the brain. Input is a
fixed 128 mm patch, so nothing is resized to the lesion. Embeddings are averaged over five orientations.
Two recipes were fixed before scoring: *lesion* (primary, mean inside the mask at strides 4, 8, 16) and
*deep* (two deepest levels, mask and whole patch, as for AURORA).

Checks: the PyTorch port matches TensorFlow within 0.0003 on logits. Median Dice against our masks is
0.84 on planning scans (96% of lesions found) and 0.52 on follow-ups (71%). From the same embeddings the
same linear pipeline recovers lesion size (AUC 0.93) and resection cavity (0.94).

AUC, mean over CV repeats, with the 95% interval of the repeat-averaged score:

| Features | Head | PD or PSP at next scan | PD at next scan |
|---|---|---|---|
| No image (bookkeeping) | linear | 0.47 [0.33, 0.53] | 0.61 [0.41, 0.72] |
| Handcrafted | linear | 0.52 [0.43, 0.63] | 0.57 [0.46, 0.67] |
| Handcrafted | TabPFN | 0.53 [0.44, 0.61] | 0.58 [0.43, 0.70] |
| Handcrafted | TabICL | 0.53 [0.45, 0.63] | 0.67 [0.55, 0.79] |
| Lesion | linear | 0.59 [0.49, 0.71] | 0.49 [0.35, 0.65] |
| Lesion | TabPFN | 0.58 [0.50, 0.68] | 0.63 [0.54, 0.77] |
| Lesion | TabICL | 0.57 [0.47, 0.68] | 0.58 [0.44, 0.72] |
| Lesion + handcrafted | linear | 0.57 [0.47, 0.69] | 0.52 [0.39, 0.65] |
| Lesion + handcrafted | TabPFN | 0.59 [0.52, 0.72] | 0.61 [0.53, 0.73] |
| Lesion + handcrafted | TabICL | 0.56 [0.47, 0.68] | 0.64 [0.53, 0.76] |
| Deep | linear / TabPFN / TabICL | 0.50 / 0.45 / 0.51 | 0.44 / 0.47 / 0.50 |

Controls, linear head, lesion recipe (PD or PSP / PD): opposite side 0.47 / 0.59, lesion erased 0.45 / 0.51,
lesion only 0.53 / 0.60, untrained network 0.50 / 0.49.

Chance test, patient clusters kept: linear p=0.13 for PD or PSP and 0.60 for PD; best of four feature sets,
corrected, p=0.28 and 0.50. TabPFN on the lesion recipe p=0.18 and 0.02. The 0.02 is not corrected for
the number of heads, recipes and targets tried, and the linear head sees nothing on the same features.

```bash
python lesion_prognosis/brain_resample.py && python lesion_prognosis/brain_prepare.py strip
python lesion_prognosis/brain_prepare.py n4 && python lesion_prognosis/brain_patches.py  # needs opposite.csv
python lesion_prognosis/check_qtim.py
python lesion_prognosis/embed_qtim.py intact opposite erased lesion_only untrained       # about 12 min
python lesion_prognosis/evaluate_qtim.py next_event tabpfn   # or linear, tabicl, controls
python lesion_prognosis/chance_qtim.py next_event; python lesion_prognosis/chance_tabular.py next_event
```

Weights: `convert_qtim.py` output and `synthstrip.1.pt` go in `~/.cache/torch/hub/checkpoints`. The whole-scan files in
`artifacts/lesion_prognosis/brain_1mm` were deleted to save space; the patches cut from them are kept.

## Implementation audit

Labels and samples re-derived from file names (0 mismatches); 23 crops re-sampled from the original volumes
(correlation >= 0.999, left-right correct, masks and dose agree); 24 embeddings recomputed; cross-validation
identical to plain scikit-learn; leave-one-patient-out 0.71 vs 0.71; random features about 0.5.
Fixed: in the opposite-side control the lesion mask was mirrored twice (no effect on the conclusion).

## Limits

- The 26 PD events come from 16 patients. Without the patients with more than 2 events, AURORA drops to
  0.56 [0.38, 0.75] on the primary target; PD or PSP holds at 0.67 [0.57, 0.77] (one orientation).
- A model trained on PSP alone gets 0.50 with 15 events. No 3-class model is supported.
- AURORA segments the lesion with Dice > 0.5 in only 38% of scans (skull not stripped, cavities, tiny
  lesions). Its field of view was adapted to lesion size using masks, not outcomes.
- No external validation. Dinov3d-Neuro weights are non-commercial (CC-BY-NC-SA).

## Excluded scans (7 of 586)

- 4 with a mask below 10 mm3, 2 with the lesion mostly outside the MR signal, and 1 whose mask also contains a
  neighbouring lesion (listed in the local file `outputs/wrong_masks.json`).
- From the primary target only: 1 lesion whose PD came more than a year after the previous scan.
