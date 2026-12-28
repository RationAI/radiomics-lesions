# Longitudinal scan classification (end-to-end training)

PyTorch Lightning pipeline for one prediction per MRI scan: **healthy, PD**.
Each dataset item is a complete lesion timeline from the offline-preprocessed manifest.
MRI scans use the pretrained **MARS Swin-B v2** backbone by default;
**huggingbrain/Dinov3d-Neuro** remains selectable. Radiation is currently
excluded from loading and modeling. A custom transformer packs all lesions in a
batch into one sequence with a block-diagonal causal attention mask.

## Run

```bash
uv sync

# Train and select the best validation checkpoint.
uv run python -m ml \
  data.manifest=/mnt/projects/radiomics/isotropic_scans_1mm/manifest.json \
  trainer.accelerator=cuda trainer.precision=bf16-mixed \
  metadata.run_name=experiment-01

# Train using the validation cohort for evaluation.
uv run python -m ml mode=fit checkpoint=null

# Resume training.
uv run python -m ml checkpoint=/path/to/last.ckpt

# Standalone evaluation with the same model and preprocessing configuration.
uv run python -m ml mode=validate checkpoint=/path/to/checkpoint.ckpt

# Fine-tune the MRI encoder from the first epoch with a lower learning rate.
uv run python -m ml trainer.callbacks.finetune.unfreeze_backbone_at_epoch=0 \
  trainer.callbacks.finetune.backbone_initial_ratio_lr=0.05 \
  trainer.accelerator=cuda trainer.precision=bf16-mixed

# Use the previous DINOv3D backbone for a comparison run.
uv run python -m ml model.backbone_name=dinov3d
```

All settings are in [`configs/default.yaml`](../configs/default.yaml). The entry point follows
[RationAI/lsp-detr's bump branch](https://github.com/RationAI/lsp-detr/tree/bump):
`@autolog` creates the MLKit logger, Hydra instantiates the data/model/trainer,
and each configured mode calls the corresponding Trainer method. The default
`mode: fit` uses `checkpoint: null`; validation runs during training.
For one mode, supply a single checkpoint path or `null` instead of a mapping.

`data.root` defaults to the manifest's `dataset_root`. Paths resolve as
`root / image_path`, using paths in the preprocessed manifest. Run from the repository
root. Use `trainer.accelerator=cpu data.num_workers=0` on a CPU and `32-true`
precision where BF16 is unavailable. Offline training accepts
`model.encoder_checkpoint=/path/to/MARS.pt` (or a DINO teacher checkpoint when
`model.backbone_name=dinov3d`). Fresh training loads
pretrained MRI weights in `on_fit_start`; checkpoint restoration is handled by
Lightning and does not download the MRI weights again.

The logger uses `MLFLOW_TRACKING_URI` when set and otherwise a local
`sqlite:///mlflow.db` store. Override `logger.tracking_uri` or
`metadata.experiment_name` as needed. MLKit logs configs, console output, metrics
and checkpoints automatically. Callbacks are declared under `trainer.callbacks`.

Resume and evaluation use the supplied experiment configuration; there is no
custom checkpoint inspection, configuration merging or override filtering.
For a run with nondefault settings, reuse its experiment configuration or the
logged `configs/config-resolved.yaml` artifact, for example:

```bash
uv run python -m ml --config-path /path/to/downloaded/configs \
  --config-name config-resolved mode=validate checkpoint=/path/to/checkpoint.ckpt
```

Patient splits are recreated from the configured seed. Reuse the same seed, manifest, class map,
model architecture and physical preprocessing when resuming or evaluating.

## Data and chronology

Patient IDs are shuffled at runtime using `seed` (default 0). The first
`floor(0.8 * N)` patients train and all remaining patients validate. There is no
test split. All lesions and scans from one patient stay together. The 80/20
proportions apply to **patients**, with integer rounding; lesion and scan counts
vary. This prevents shared anatomy and dose volumes leaking across sets.

The current manifest has 92 patients, 172 lesions, and 584 MRI scans, giving
73 training patients and 19 validation patients. Dataset length is the number of
lesions in that split; DataLoader length is the usual number of lesion batches.
No scans are dropped, no timelines are truncated, and the final short batch is kept.

Training uses stratified lesion batches targeting the **training split's labeled
scan proportions**. Each batch starts with a random lesion, then greedily adds
remaining lesions whose combined scan counts come closest to that ratio. Every
lesion is used once per epoch, including the final short batch. Whole timelines
can contain mixed classes, so batch ratios are approximate, especially for small
batches and rare classes; this does not oversample PD or impose a 50/50 balance.
Validation retains sequential batching. Under distributed training,
grouping uses each rank's assigned lesions and the full training split's target
ratio; the distributed sampler may pad with duplicates as usual.

The user-specified label mapping is:

| Manifest label | Class ID | Output class |
| --- | --- | --- |
| MTS, KAVITA, SD, PR, healthy | 0 | healthy |
| PD | 1 | PD |
| PSP | 2 | PSP |

Here `healthy` is the requested combined class name. Custom mappings may use
`-100` for context-only scans; those remain visible in the timeline but are excluded
from loss/metrics.

MRI scans are sorted by `scan_number`. A timeline contains MRI events only:

```text
[predop, if available] -> plan -> FU -> FU2 -> ...
```

Each scan receives a prediction and loss. Temporal attention permits only the
same lesion's current and earlier MRI scans. Positions restart for each lesion.
Radiation files and manifest fields are ignored during training.

## Physical preprocessing

`scripts/preprocess_scans.py` now writes whole-volume float32 NIfTI files on
RAS-aligned 1 mm isotropic grids. It clips MRI intensities at whole-scan
0.5th/99.5th percentiles and applies whole-scan z-score normalization before
resampling. Each distinct MRI is written once per patient; full dose volumes
retain their original intensity units. No lesion crops are produced.

Configure the script using its top-level constants. The default output directory
is `/mnt/projects/radiomics/isotropic_scans_1mm`. See
[scripts/PREPROCESSING.md](../scripts/PREPROCESSING.md) for geometry and manifest details.

The loader reads whole normalized NIfTI volumes directly, retaining each scan's
shape and values. It converts XYZ arrays to CZYX tensors without resampling or
normalizing again. Augmentation applies only to training scans. Batches retain a
list of differently sized images and concatenate scan labels and timeline metadata.

## Training augmentation

Augmentation uses **AlbumentationsX 2.4.11 or later**, imported as `albumentations`.
The headless OpenCV extra is included in the project dependencies. Version 2.4.11
avoids the optional libvips import problem encountered with 2.4.10; these MRI
transforms do not require libvips.

| Transform | Default | Sampling |
| --- | --- | --- |
| `RandomRotate90_3D` | 50% probability | Uniform axis pair, then 0°, 90°, 180° or 270°; same choice for every MRI in a lesion timeline |
| `GaussianBlur`, with `volume_mode="3d"` | 15%; sigma 0.3–0.7 mm | Independently per scan, along all three spatial axes |
| `MultiplicativeNoise` MRI adapter | 30%; gain 0.9–1.1 | Independently per scan, one gain for the entire volume |
| `GaussNoise` MRI adapter | 30%; standard deviation 0–0.03 normalized units | Independently per scan, full-volume Gaussian noise |

Rotations rearrange existing voxels exactly, without interpolation, padding,
cropping or reflections. Non-cubic scans may exchange axis lengths. A sampled
zero-degree rotation is an identity, so some selected spatial augmentations leave
the scan unchanged. This transform samples a single quarter-turn axis pair; it
does not uniformly sample all 24 cube orientations. Arbitrary-angle rotations
and translations have been removed to preserve the voxel grid. The augmentations
require positive isotropic spacing, as provided by the preprocessing script;
blur sigma is converted from millimeters to voxel units using that spacing.

MRI intensities are already z-score normalized and may be negative or exceed 1.
The two small AlbumentationsX subclasses keep its gain/noise parameter sampling
and omit the standard float-image clipping to [0, 1]. No additional intensity
normalization is performed. Noise is a mild approximation in normalized space,
not a raw magnitude-MRI/Rician acquisition simulation, and can affect background.

Each retrieval draws explicit AlbumentationsX invocation seeds from the PyTorch
DataLoader worker's random stream. Geometry shares one seed across the timeline,
while appearance uses a separate seed per scan. Validation loads the saved scans
unchanged. Radiation is excluded from the current loader and model.

The MRI noise/blur transform families are informed by
[Pérez-García et al., TorchIO, 2021](https://doi.org/10.1016/j.cmpb.2021.106236).
AlbumentationsX documents its
[3D transforms](https://albumentations.ai/docs/api-reference/albumentations/augmentations/transforms3d/transforms/)
and [volumetric augmentation](https://albumentations.ai/docs/3-basic-usage/volumetric-augmentation/).
Probabilities and strengths are starting settings, not cohort-validated choices;
compare with `data.augmentation=null` on the same patient split. Existing saved
configurations must remove `rotation_degrees` and `translation_mm` when using
the updated augmentation class.

```bash
uv run python -m ml data.augmentation=null
uv run python -m unittest discover -s tests -v
```

## Training and outputs

The MRI encoder processes one scan at a time. Each axis is zero-padded at its far
edge to a multiple of 32 voxels for MARS, or 16 voxels for DINOv3D; no voxels are
cropped or stretched. MARS uses 2³-voxel patches and four hierarchical stages,
then globally averages the final 768-channel feature map to obtain one scan
embedding. DINOv3D uses its 792-dimensional CLS token. MRI embeddings then form
the packed causal temporal sequence. MARS gradient checkpointing is enabled by
default (`model.encoder_use_checkpoint=true`). The configured fine-tuning callback
freezes the backbone initially and unfreezes it at epoch 30.
Whole scans can use considerably more memory than 192³ crops, especially when
fine-tuning long timelines. Radiation encoders and modality embeddings are removed
from the active model, so previous radiation-model checkpoints are incompatible.

Optimization uses AdamW and cosine scheduling with warmup, gradient clipping and
gradient accumulation. Training and evaluation use unweighted cross-entropy with
integer class labels. Best-checkpoint selection monitors `validation/macro_f1`.
Use `mode=validate checkpoint=/path/to/checkpoint.ckpt` for standalone validation.

The MLflow run contains:

- `configs/`: Hydra configuration, source config and resolved config, saved by
  MLKit's `autolog` decorator.
- `console.log`, training/validation metrics and learning rates.
  Per-class precision and recall are logged each validation epoch as
  `validation/precision/healthy`, `validation/recall/healthy`,
  `validation/precision/PD`, and `validation/recall/PD`.
  These use the full epoch's unique labeled scans;
  precision or recall with a zero denominator is logged as zero.
- `checkpoints/`: best and last Lightning checkpoints, uploaded by MLKit's logger.
  Model/optimizer/scheduler state follows the standard Lightning checkpoint
  lifecycle; patient splits are recreated from the configured seed.
- `evaluation/val_metrics.json`: accuracy,
  macro-F1, balanced accuracy, unweighted loss, confusion matrix, class support,
  precision, recall, F1, one-vs-rest AUROC and average precision.
- `evaluation/val_predictions.csv`: patient,
  lesion, scan identity, original label, target ID, prediction and probabilities.

Validation reports are overwritten each epoch. Undefined AUROC/AP (missing positive or negative examples) are JSON
`null`. Macro-F1 includes all three classes with zero for absent classes; balanced
accuracy averages recall over supported classes. Evaluation uses a custom
`torchmetrics.Metric` with registered tensor states and a `MetricCollection` of
standard classification metrics. TorchMetrics synchronizes logits, targets and
stable scan IDs across ranks; duplicate sampler padding is removed before
computation. Report metadata is gathered separately by an export callback. Lightning
DDP can be configured through `+trainer.strategy=ddp trainer.devices=2`; CPU and
multi-worker execution were exercised locally, but CUDA/DDP were not available
for verification. Deterministic execution is requested, but bitwise equivalence
across hardware, precision modes, or interrupted runs is not promised.

## Encoder provenance and verification limits

### MARS (default)

The [official repository](https://github.com/zqiuak/MARS) links an 82 MB
[pretrained Swin-B checkpoint](https://drive.google.com/file/d/1__lWJfBaCSQqkyPvxpQqK-MWH_d__bWz/view).
Fresh runs download it into the PyTorch Hub `checkpoints/mars-swin-b.pt` cache.
The download is pinned by SHA-256
`88388a59d92935a15d30bd41c0e9dbece99ba78db73cb374d44290fd6566ccc3`.
Offline runs can supply `model.encoder_checkpoint`. Every encoder tensor must
load strictly, including relative-position buffers and v2 convolution blocks;
missing or mismatched weights fail instead of falling back to random parameters.
Experiment checkpoints already contain the full encoder and skip this download
when restored for training or evaluation.

The architecture follows the authors' `SwinVitWrapper`: feature width 48,
depths `(2,2,2,2)`, heads `(3,6,12,24)`, window size 7, original `merging`
downsampling, and `use_v2=True`. The implementation uses MONAI 1.5.2 because
the authors' MONAI 1.4.0 requires NumPy <2, while this project uses NumPy 2.
`MARSPatchMerging` preserves MONAI 1.4's voxel concatenation, including repeated
offsets. MONAI 1.5 corrected those offsets; using its default merging changes
MARS outputs even though checkpoint tensors still load strictly.
`MARS.forward_features()` exposes all five normalized spatial feature maps for
future spatial pooling. The current temporal classifier pools the last map.
Verification with the official checkpoint found all five feature maps exactly
equal to the authors' MONAI 1.4 encoder on a synthetic 96³ input. CPU training
with backbone gradients, validation and experiment-checkpoint restoration were
also exercised. Clinical-volume performance and CUDA execution remain untested.
The MONAI license is retained in `licenses/MONAI.txt`.

MARS pretraining sampled 96³ patches. Feeding whole volumes with global pooling
is this project's adaptation; it does not reproduce the original pretraining
input distribution. MRI normalization remains the existing offline clipping and
whole-scan z-score described above. The authors' public pretraining loader reads
cached NumPy volumes, while the dataset-specific cache preparation modules are
absent; its original intensity normalization and spacing remain unverified.
The released ACDC example's nonzero-voxel z-score is not evidence of the
pretraining normalization. MARS repository code is Apache-2.0.

### DINOv3D (optional)

The [model card](https://huggingface.co/huggingbrain/Dinov3d-Neuro) supplies raw
teacher checkpoints, not a Transformers `AutoModel`. This pipeline pins revision
`8f1355d6ba4159c1d6fdc2e1452212c0ab029481` and
`eval/training_137499/teacher_checkpoint.pth`. It strictly loads **every backbone
tensor**, dropping only the self-supervised DINO/iBOT projection heads. There is
no random-weight fallback. Weights are CC-BY-NC-SA-4.0, separately from this
repository's license.

The linked `nrdg/dinov3d` / `asagilmore/dinov3d` repositories returned 404 during
implementation. The native backbone here implements the published 792-wide,
12-layer, 12-head, single-channel 3D ViT with three-axis axial RoPE, using the
published tensor schema and DINOv3 attention formulation. **Strict tensor loading
and successful inference do not establish numerical equivalence with the original
unavailable 3D implementation.** That parity check, including orientation and RoPE
conventions, remains necessary when its source/reference outputs become available.

Runtime verification used `uv`, temporary synthetic NIfTI files with non-isotropic
and flipped affines, and the actual downloaded pretrained weights. Training,
validation, best-checkpoint testing, standalone evaluation, resumed training,
multiple loader workers and deterministic crop caching were exercised. The
TorchMetrics refactor was additionally exercised with two local Gloo processes,
including duplicate scan IDs, ignored labels, missing classes and metric reset. No test
suite was added for those earlier checks. Augmentation tests now use temporary
synthetic crops (see above). Real-image registration,
actual dose units, CUDA behavior and predictive performance remain unverified
because the clinical volumes are not available locally.

Manifest-building utilities are in `scripts/`. The training entry point uses
MLKit autolog and Trainer. The local MLflow backend works without a remote service.


## Code organization and checks

The training structure follows the separation used in
[RationAI/lsp-detr](https://github.com/RationAI/lsp-detr/tree/bump): metric objects
with `update` / `compute` / `reset`, and small Lightning hooks. Parameter and return
annotations document inputs and outputs; batches and configuration use ordinary
dictionaries and Lightning hyperparameters. The pipeline assumes valid inputs
and uses no custom validation or exception handling.

- `ml/data/`: preprocessed array loading, packed batches and patient splits.
- `ml/metrics/scan_classification.py`: TorchMetrics state, distributed scan
  deduplication, built-in classification metrics and mean cross-entropy.
- `ml/callbacks/evaluation_writer.py`: prediction/report export. Numerical metrics
  are computed independently of CSV records and Python metadata.
- `ml/evaluation.py`: report formatting and serialization.
- `ml/meta_arch.py`: forward/training orchestration, metric lifecycle and optimizer.

Validation TorchMetrics state is reset after every epoch,
and excluded from saved model weights. Previously generated model checkpoints
remain compatible when instantiated with their original configuration. Report
fields and class semantics are unchanged; reports are stored as MLflow artifacts.

```bash
uv run ruff check ml
uv run ruff format --check ml
```
