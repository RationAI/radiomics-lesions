# Proposal for predicting progression of treated brain metastases

Research date: **30 September 2026**. Scope: the supplied `manifest.json`, annotation glossary, current training code, and primary literature/model documentation available by this date. The default interpretation is **forecasting future progression of an identified, treated lesion**. Current-scan assessment and planning-only prognosis are distinguished below.

## Recommendation

Use **one prediction per identified lesion**, based on the MRI and treatment history available at a specified prediction time. Keep the target lesion's mask or localization explicit, retain local image detail, and use a frozen pretrained imaging encoder with a strongly regularized prediction head. Start with measured lesion changes and dosimetry as a baseline, then test whether pretrained image features improve it.

My proposed first comparison is:

1. A small longitudinal morphology/dose model.
2. The same model plus frozen **BrainIAC** features, using its official implementation.
3. The same model plus frozen features from a pretrained dense 3D encoder, preferably **MARS** or a **FOMO/OpenMind residual encoder**, with target-mask pooling.
4. A small temporal head only after the frozen-feature comparison.

Keep **Dinov3D-Neuro** as a provisional comparator after verifying its implementation and preprocessing. The existing repository explicitly states that numerical parity with the original encoder is unverified. A matching checkpoint tensor schema does not establish correct inference.

The limiting resource is the number of independent progression events and patients. A larger encoder does not resolve uncertain labels, missing dates, target ambiguity, or absent outcome ascertainment.

## 1. What the supplied data actually support

The companion [manifest audit](lesion_progression_manifest_audit.json) records counts, assumptions, calculation definitions, and the manifest SHA-256.

| Property | Manifest result | Consequence |
| --- | ---: | --- |
| Patients | 92 | Split and estimate uncertainty at the patient level. |
| Lesion identities | 172 | More samples than patients, but correlated within patients. |
| Lesion-scan annotations | 584 | These are not 584 independent MRI examinations. |
| Distinct patient/image-file pairs | 371 | Several lesions reuse the same image. |
| Patients with more than one annotated lesion | 36/92 | Multiple targets per scan are common. |
| Maximum lesions per patient | 10 | The representation must support variable lesion counts. |
| PD annotations | 36 | Repeated PD annotations are not independent first failures. |
| Lesions ever annotated PD | 30 | This is the approximate event budget before clinical adjudication. |
| Patients with a PD annotation | 19 | A single small validation cohort can give unstable results. |
| PSP annotations | 18, in 14 lesions / 13 patients | Too little evidence to start with a complex three-class temporal model. |
| Lesions with only one annotation | 13 | They cannot provide observed longitudinal pairs. |
| Lesions without a planning annotation | 17 | Define an eligibility/fallback policy rather than silently inventing baseline. |
| Scan acquisition dates | None in scan records | A calibrated 90-day or 6-month prediction is not currently identifiable. |

The labels are **MTS 290, KAVITA 208, PD 36, PSP 18, SD 24, PR 8**. There are 368 follow-up annotation records, including 34 PD records. Two PD annotations are on planning scans and require separate treatment-episode review.

A mechanical construction gives **344 candidate pairs** from a lesion's current annotation to its next observed follow-up annotation while no earlier PD has been recorded; **28** end at the first recorded follow-up PD. These are provisional dataset counts, not adjudicated incidence. The next annotation may skip an actual intervening MRI; some lesions may have undocumented earlier treatment or progression.

The registered grid spacing recorded per patient ranges from approximately **0.234 to 1.0 mm**, with median **0.444 mm**. This describes the stored registered grid. It does **not** establish the original scanner resolution or slice thickness.

Assuming that scalar spacing is isotropic and valid for the masks:

- Median maximum bounding-box extent is about **20.4 mm**; maximum is **94.7 mm**.
- **Four** annotation bounding boxes exceed **64 mm** along an axis.
- **70/584** masks have an equivalent-sphere diameter below **5 mm**; **188/584** below **10 mm**.
- Those are annotation-mask measurements, including cavities. They are not RANO longest diameters or a tumor-only size distribution.

The raw dataset directory specified in the manifest is unavailable locally. I have not inspected NIfTI affines, actual image/mask voxels, original acquisition geometry, registration quality, dose units, or lesion-mask overlap. All physical calculations here are manifest-derived estimates.

### Labels need a clinical audit

The local glossary defines **PD as progression, PSP as apparent progression later determined not to be progression, and N as necrosis**. It describes MTS as a metastasis structure and KAVITA as a cavity structure. There are no N labels in the supplied lesion records.

Therefore, **MTS and KAVITA describe the annotated structure, not necessarily a confirmed non-progressive outcome**. Their lack of a PD suffix can serve as a negative label only if the annotation policy guarantees a clinical review and explicitly records non-progression. This policy cannot be established from filenames alone.

Separate these fields in the next manifest:

- `structure_type`: metastasis, postoperative cavity, other.
- `response_status`: confirmed PD, confirmed non-PD, PSP, RN, indeterminate, not assessed.
- `status_at_visit`: what was known at that visit.
- `final_adjudicated_status`: retrospective outcome, with confirmation date and method.
- `treatment_episode_id`: the surgery/SRS course to which the target belongs.

A lesion can have tumor and radiation injury together. PSP and RN should remain distinct when the reference standard distinguishes them. Do not manufacture an RN class from PSP labels.

## 2. Define the prediction before choosing the network

| Task | Information allowed | Target | Current readiness |
| --- | --- | --- | --- |
| Current-scan assessment | Current MRI plus earlier history | Does this lesion currently represent true progression? | Feasible after label adjudication; some final labels require later confirmation. |
| Next observed follow-up forecast | MRI/history through visit t | First PD at the next observed annotated follow-up | Provisional research endpoint without dates; irregular observation and missing annotations limit interpretation. |
| Fixed-horizon forecast | History through date t | Confirmed local progression within, for example, 90 days | Preferred clinically interpretable endpoint after dates and follow-up ascertainment are recovered. |
| Planning-only prognosis | Planning MRI and information available when the plan is finalized | Local failure within 6 or 12 months after treatment | Requires treatment dates, outcome dates, censoring and treatment episodes. |
| Patient-level intracranial progression | All observed lesions and whole-brain assessment | Local failure, new metastases, or another specified intracranial event | Requires complete lesion ascertainment and separate event definitions. |

The current causal model predicts the label **at the same MRI token** it consumes. Causal attention prevents access to later tokens, but does not turn this into future forecasting. For forecasting, the input must stop at the landmark and the outcome must occur strictly afterward.

My preferred primary endpoint after metadata recovery is:

> For a treated lesion without confirmed local failure at the current visit, predict the probability of confirmed local progression within the next 90 days, using only information available at that visit.

Ninety days is a proposed engineering/clinical planning choice, not a validated optimal horizon. Choose the final horizon with clinicians and the observed follow-up schedule. If event numbers are insufficient, use a single broader horizon instead of many sparse outputs.

### RANO-BM is a reference framework, not an automatic lesion label

RANO-BM provides standardized response assessment for brain metastases. Its target-lesion progression assessment uses increases in the sum of longest diameters from nadir; new lesions, non-target disease and clinical status also matter. A single treated-lesion classifier does not reproduce this full patient-level assessment. [Lin et al., 2015](https://pubmed.ncbi.nlm.nih.gov/26065612/), [RANO-BM imaging/interpretation presentation](https://www.fda.gov/media/125064/download).

Have a clinician approve a **lesion-level local-failure definition**, its confirmation requirements, and how surgery, SRS, systemic treatment, salvage therapy and mixed tumor/RN cases are handled. Measure enhancing tumor separately from postoperative cavity when possible.

Volumetric change is a useful predictor, but an increase alone is not proof of true tumor progression. The often-used 72.8% volume increase is the geometric counterpart of a 20% diameter increase under an isotropic size-change assumption; it is not a universally valid replacement for adjudication in irregular postoperative lesions.

The 2025 progression-definition study found AUC ranges up to **0.08** simply from changing how treatment-related size changes were labeled. This is a strong reason to settle the endpoint before comparing models. [Progression-definition sensitivity study, 2025](https://pubmed.ncbi.nlm.nih.gov/40206813/).

### Dates, censoring and competing events

Recover acquisition dates, SRS dates, surgery dates, last known assessment, death and retreatment dates. The manifest builder already attempts to extract acquisition dates from sidecars/NIfTI metadata, but none are present in this supplied manifest.

For a fixed-horizon label:

- A patient lost to follow-up before the horizon is not automatically a negative.
- If death prevents observing local progression, specify whether the estimand is a progression-or-death composite or progression in the presence of competing death.
- If clinical PD is confirmed later, record both the first suspected/visible progression and confirmation dates. Define which date anchors the outcome.
- Progression often occurs between a last non-PD scan and a first PD scan; its biological onset is interval-censored.
- Retreatment can change the subsequent trajectory. Define a new episode, an outcome, or a competing event consistently.

A penalized landmark survival model is a reasonable later extension. It uses covariates available at each landmark and updates risk over time; competing-risk landmark methods are established, but their exact suitability depends on the outcome definition. [dynamicLM, 2023](https://academic.oup.com/ije/article/52/6/1984/7260912).

With the present manifest, report “next observed annotated follow-up” results explicitly as such. Do not relabel them as a 90-day risk estimate.

## 3. Most relevant recent evidence

This is a focused research review, not a formal systematic review or meta-analysis. Searches covered longitudinal brain-metastasis prediction, post-SRS progression/RN, tracking, MRI foundation encoders, resolution, public datasets, and prediction-model methodology. Priority goes to direct task evidence and independently tested methods. Preprints and model cards are identified separately. Full texts were reviewed where accessible; some candidates, including MARS, were assessed from accessible abstracts, documentation and checkpoint-release pages rather than a complete full-text methods review.

| Study | Evidence relevant to this project | Interpretation and limits |
| --- | --- | --- |
| **Cho et al., Scientific Reports, 2024** | 194 development patients/369 targets; 43 patients/62 targets in a temporal test cohort. Longitudinal 2D Conv-GRU outperformed their 3D version. Temporal-test AUC rose from 0.595 with pretreatment imaging to 0.834 with three follow-ups. | Supports longitudinal information and a 2D comparator. The later model has much more observed history. The temporal cohort is not an independent-center validation. Surgery and sub-5-mm targets were excluded, limiting transfer to this cohort. [Paper](https://www.nature.com/articles/s41598-024-60781-5) |
| **Kuhn et al., 2025 preprint** | 896 lesions/177 patients; gradient boosting using baseline and first follow-up reached AUC 0.90 for one-year CR versus non-CR, and 0.82 for responding versus non-responding. | These are different endpoints from true PD. Their shallow graph model did not consistently beat classical features. Long-follow-up selection and trajectory processing limit direct generalization; the reported protocol does not clearly establish patient-grouped folds in the text reviewed. [Paper](https://arxiv.org/html/2509.06396v1) |
| **Ressa et al., Neuro-Oncology, 2025** | 124 histologically assessed lesions; external 3D CNN AUROC reported as 0.893 for RN discrimination. | Valuable evidence about pathology-based labels. It studies a selected surgical diagnostic cohort, not prospective future progression among all surveilled lesions. [Paper](https://pubmed.ncbi.nlm.nih.gov/40172476/) |
| **Gomaa et al., November 2025 preprint** | SSL pretraining on 10,167 T1CE subvolumes, then MRI-plus-mask adaptation on 109 cases; 28-case second-center cohort. AUC 0.916 internally and 0.764 externally, reaching 0.821 externally with clinical integration. | Direct support for pretrained features and target masks; the external drop is more informative than the internal headline. This is RN/progression diagnosis, not a fixed-horizon forecast. [Paper](https://arxiv.org/abs/2511.18208) |
| **Bhatti et al., Medical Physics, January 2026** | A locator plus detailed local segmenter, evaluated on 212 external patients/508 lesions; reported strong sub-centimeter segmentation and longitudinal outcome assessment. | Supports coarse localization followed by high-detail lesion processing. It uses T1CE and FLAIR and assesses observed trajectories; its assessment accuracy is not a future-progression AUROC. [Paper](https://pubmed.ncbi.nlm.nih.gov/41527513/) |
| **Weiss et al., Neuro-Oncology Advances, February 2026** | 40 patients/158 MRIs; automated registration and segmentation-assisted tracking. Readers disagreed on 74 lesions, including 12 that later developed PD. | Shows why complete lesion detection, correspondence and reader review matter, particularly for small lesions. [Paper](https://pubmed.ncbi.nlm.nih.gov/41994001/) |
| **Salome et al., RN-D3, August 2026** | Pretrained CNN/dense features plus shape features and logistic regression; external RN-versus-BM sensitivity about 0.90 and specificity 0.88. CNNs generalized better than tested transformers in this setting. | Supports a dense encoder/small-head comparator and explicit instance handling. RN and BM coexisted in 15 patients. Crucially, the authors say the comparator BM lesions are not necessarily recurrent/progressive tumor at a treated site; these metrics do not establish RN-versus-recurrence accuracy. Imaging-based labels and small-lesion detection remain limitations. [Paper](https://www.frontiersin.org/journals/artificial-intelligence/articles/10.3389/frai.2026.1891883/full) |
| **Reyes et al., THINKERS-Breast, September 2026** | 3,098 tumors/504 patients; clinical/tumor/dose inputs, discrete-time local-failure prediction and patient-grouped validation. | Supports lesion-specific treatment metadata and event-time modeling. It is breast-specific, single-center and internally validated. Its complexity is not justified by this project's approximately 28 incident follow-up events, and predictive dose associations do not establish effects of changing dose. [Paper](https://www.frontiersin.org/journals/oncology/articles/10.3389/fonc.2026.1884891/full) |

The consistent conclusion is to combine **lesion-specific information, observed temporal changes, and treatment context**, while evaluating each claim at the time and endpoint for which it was made. Cross-paper AUCs are not an architecture ranking: endpoints, input history, lesion sizes, outcome standards and test cohorts differ.

## 4. Which pretrained encoder to test

Compare encoders with the same patient folds and prediction head. First verify loading, preprocessing, dense-feature access and actual checkpoint availability; a paper's code link does not guarantee released weights or runnable inference.

| Encoder | Verified evidence/access | Proposed role |
| --- | --- | --- |
| **BrainIAC, Nature Neuroscience, February 2026** | 3D ViT with SimCLR pretraining on 32,015 multiparametric MRIs; seven downstream tasks and low-data evaluations. Official repository links checkpoints and a preprocessing/inference notebook. | First brain-specific general-representation comparator. Start frozen. Do not assume whole-brain feature success transfers to tiny lesion crops. Research-only license is documented. [Paper](https://www.nature.com/articles/s41593-026-02202-6), [code/checkpoints](https://github.com/AIM-KannLab/BrainIAC) |
| **MARS, Nature Biomedical Engineering, July 2026** | 3D Swin encoder pretrained on 336,476 multi-sequence volumes; broad downstream evaluation. Official repository links weights and loading code. | Dense multiscale comparator, especially for pooling a specific lesion at early spatial stages. Repository code is Apache-2.0; inspect the actual downloaded weight terms separately. [Paper](https://www.nature.com/articles/s41551-026-01740-5), [code/weights](https://github.com/zqiuak/MARS) |
| **FOMO25/OpenMind-derived residual encoders, 2026 releases** | Challenge findings favor task-dependent objectives and show that size alone does not reliably improve transfer. BrainFM4Challenges provides residual-encoder inference/fine-tuning workflows and embedded checkpoints. | Strong practical alternative to a coarse-patch ViT; can supply fine spatial feature maps. Use the released recipe and record checkpoint/pretraining provenance. [Challenge study, preprint](https://arxiv.org/abs/2604.11679), [released models](https://github.com/jbanusco/BrainFM4Challenges) |
| **Dinov3D-Neuro, current project backbone** | Single-channel brain-MRI SSL checkpoint; 16³-voxel patches, 792-dimensional CLS/patch tokens, nominal 1-mm inputs. Model card reports downstream evaluation still in progress. | Keep for continuity, but validate inference first. It is a community MRI model trained from scratch with a DINOv3-style objective, not Meta's pretrained DINOv3 weights. CC BY-NC-SA weights. [Model card](https://huggingface.co/huggingbrain/Dinov3d-Neuro) |
| **BrainSegFounder, 2024** | SwinUNETR with large brain-MRI pretraining and segmentation adaptation; official weights include UKB-pretrained and BraTS-adapted variants. | Older, reproducible dense-feature comparator or segmentation initialization. Match channel/contrast requirements; a glioma segmentation encoder is not already a metastasis progression predictor. [Paper](https://arxiv.org/abs/2406.10395), [model card](https://huggingface.co/smilelab/BrainSegFounder) |
| **3DINO, npj Digital Medicine, 2025** | General 3D SSL model trained on about 100,000 scans; official code and Hugging Face weights are linked. | Scientific comparator if resource and usage terms permit. Official repository lists noncommercial/no-derivatives restrictions, including restrictions relevant to adaptation; do not assume fine-tuning permission from the research narrative. [Paper](https://doi.org/10.1038/s41746-025-02035-w), [repository](https://github.com/AICONSlab/3DINO) |
| **BrainDINO, April–June 2026 preprint** | Brain-slice SSL on approximately 6.6 million slices; promising frozen-encoder transfer. Its current repository explicitly says pretrained weights are not released. | Watchlist/request-only candidate, not the default implementation choice. Keep a 2D/2.5D comparator with an available checkpoint instead. [Paper](https://arxiv.org/abs/2604.27277), [availability statement](https://github.com/mclwu22/BrainDINO) |

Pretraining is a hypothesis to test, not a guarantee. An August 2026 controlled MRI-artifact study found model-dependent robustness, while a September 2026 external neuroimaging preprint reported poor transfer for several foundation models. Neither is metastasis-specific evidence, but both support testing the actual acquisition distribution. [Artifact study, preprint](https://arxiv.org/abs/2608.06613), [external generalization study, preprint](https://arxiv.org/abs/2609.23983).

For the first experiment, use **one brain-specific encoder and one dense spatial encoder**, rather than searching every newly released model. Encoder licenses are implementation-selection facts here; checkpoint downloads and permitted project use have not been operationally verified.

### Specific checks for the current Dinov3D implementation

The repository's custom encoder exposes patch tokens, but `forward()` returns only CLS, and the current training model consumes that CLS output. Its header explicitly flags unverified numerical parity.

Before using its embeddings as evidence of pretrained transfer:

1. Obtain the authoritative inference implementation for the exact checkpoint, if available.
2. Match axis order, RoPE coordinates, precision behavior, LayerNorm, input shape and token ordering.
3. Compare CLS **and patch-token** outputs on identical inputs. If upstream inference remains unavailable, label this as an experimental reimplementation.
4. Pin checkpoint revision and record the implementation revision.

The model card specifies nonzero per-volume z-scoring and particular empty-signal/padding handling. The project instead clips whole-scan intensities and computes normalization over all voxels including zeros, with zero padding in normalized space. This is a preprocessing mismatch that should be measured and corrected or ablated; it is not proof the current embeddings are unusable. [Model preprocessing](https://huggingface.co/huggingbrain/Dinov3d-Neuro).

Do not assume feeding this encoder at 0.5 mm preserves its learned physical scale. At 1 mm, a 16³ patch spans **16 mm**; at 2 mm it spans **32 mm**. A 5-mm lesion occupies only about **1.6%** of a 16-mm cubic patch under a sphere approximation, or **0.2%** of a 32-mm patch. A target mask can identify that patch, but cannot restore detail lost during patchification.

## 5. Resolution and crops: use physical scale, preserve target identity

### Why simply lowering resolution is insufficient

Physical field of view equals voxel count times spacing. Keeping a 192³ array but moving from 1 to 2 mm expands its coverage from 192 to 384 mm. Keeping a 192-mm field of view and reducing array dimensions preserves coverage but loses local detail. These are different changes and must not be conflated.

Use a common orientation and physical coordinate system. Read each NIfTI affine and original acquisition spacing rather than reconstructing geometry from voxel counts. Registration to a fine grid does not create new acquired detail. Upsampling thick slices similarly does not recover missing anatomy.

For downsampling MRI, use an appropriate anti-aliasing strategy and a single well-defined interpolation path. Resample instance masks with nearest-neighbor for discrete labels; for fractional occupancy pooling, derive occupancy explicitly by aggregating a higher-resolution mask. Use continuous interpolation for dose only after checking its geometry and units.

Keep original spacing, slice thickness, scanner/protocol information and resampling provenance. Evaluate robustness stratified by these variables. Match normalization to each encoder's validated recipe; harmonization and learned normalization across patients must be fitted inside training folds.

Radiomics needs a documented interpolation, intensity/discretization and mask protocol. IBSI standardizes feature computation but does not eliminate acquisition or segmentation variability. [IBSI, 2020](https://pmc.ncbi.nlm.nih.gov/articles/PMC7193906/).

### Manifest-derived estimate of neighboring lesions in crops

The table counts lesion-scan records where at least one *other annotated lesion in the same image* intersects an axis-aligned crop centered on the target bounding box.

| Cubic physical field of view | Other bbox intersects | Other lesion center inside |
| --- | ---: | ---: |
| 32 mm | 48/584 = 8.2% | 24/584 = 4.1% |
| 48 mm | 76/584 = 13.0% | 42/584 = 7.2% |
| 64 mm | 126/584 = 21.6% | 82/584 = 14.0% |
| 96 mm | 208/584 = 35.6% | 174/584 = 29.8% |
| 128 mm | 276/584 = 47.3% | 229/584 = 39.2% |
| 192 mm | 314/584 = 53.8% | 310/584 = 53.1% |

This is a bounding-box proxy under the shared-grid/scalar-spacing assumption. Bbox intersection can overestimate actual mask intersection, and missing lesion annotations can underestimate true multi-lesion content. It establishes that the issue is common enough to design for explicitly.

### Proposed local and context representation

Use two spatial representations:

- **Local target view:** begin with a 64-mm physical crop at 1-mm spacing, retaining a target instance mask and surrounding tissue. This covers most supplied bounding boxes, but enlarge to a recorded 96/128-mm field or use overlapping local views when the target plus margin does not fit.
- **Context view:** a 128–192-mm field at the encoder's expected physical scale, or a separate coarse whole-brain representation. Its purpose is anatomy and burden, while the output remains attached to the target instance.

These are initial settings to compare, not literature-validated optimum dimensions. A local 0.5–0.8-mm branch is a later ablation only if original acquisition detail and the chosen encoder support it. Do not use a coarse pretrained model at an arbitrary new spacing without validating transfer.

Use an encoder-specific input adapter. For example, BrainIAC's paper specifies 96³ inputs at 1-mm spacing, with N4 bias correction, rigid atlas registration and skull stripping in its preprocessing. Use a 96-mm local view for that comparator and verify the released inference recipe; silently resizing a 64-mm crop to 96³ changes physical scale. When isolating encoder effects, match physical coverage between comparators. [BrainIAC methods](https://www.nature.com/articles/s41593-026-02202-6).

Preserve absolute physical size as explicit volume/diameter features. If using lesion-adaptive resize to a fixed array, record the resize scale; otherwise a small lesion and a large lesion can look identical after resizing.

For memory efficiency, process context once per distinct patient scan and reuse spatial features for all its targets. Encode detailed local crops per target in small batches, and cache frozen embeddings. If memory is limited, first reduce context coverage, feature-extraction batch size or redundant computation while retaining local target detail.

### Masks specify which lesion the prediction concerns

For each target, retain:

- A binary target mask.
- A separate other-lesions mask or instance map, when annotations exist.
- A physical-distance perilesional ring excluding target and known other lesions.
- A valid-image/padding mask.
- Baseline/planning localization and a flag for resolved or uncertain targets.

Do not append a mask as a new input channel to a frozen single-channel pretrained encoder and assume unchanged pretrained behavior. Start with image-only inference and use masks to select/pool spatial features afterward. A learned mask/distance-map branch or channel adapter is an optional later experiment.

For dense feature map F, define an occupancy-weighted target feature:

```text
z_target = sum_j occupancy(target, j) * F_j / sum_j occupancy(target, j)
```

Concatenate target, boundary/ring and local-context summaries, plus volume/shape and treatment features. Occupancy pooling preserves small objects better than thresholding a downsampled mask that may disappear.

A mask-pooled transformer token still contains contextual information from neighboring lesions. If two lesions fall in the same coarse token, pooling cannot separate their appearances. Use earlier/finer spatial features, a detailed local encoder, or a small learned refinement stage. Smaller crops alone do not guarantee isolation.

Test target identity explicitly: for a scan with different lesion outcomes, keep the image fixed and change the target mask. Predictions should correspond to the selected lesion. Evaluate failures separately when another lesion is close, when outcomes disagree, and when lesions merge.

Avoid removing all non-target tissue from the image as the primary strategy. Sharp masking changes the encoder's image distribution and removes potentially useful boundary/perilesional information. Masked-image inference can be an ablation.

## 6. Multiple lesions, new metastases and longitudinal tracking

Maintain a stable lesion identity across visits. Match registered objects using physical distance, overlap and appearance, with review for small nearby lesions, mergers/splits, surgery and disappearance. Define a missing annotation separately from explicit absence. After disappearance, retain the former lesion site so that local recurrence can still be detected.

Automatic tracking is feasible but imperfect. METRO uses longitudinal rigid registration and reported millimeter-scale registration error, material for small lesions. [METRO, 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10500025/).

For **local lesion progression**, train on instance-level outcomes. Two lesions in the same image may have different outcomes; do not assign one scan label to both crops merely because they share image content.

For **patient context**, start with known-at-visit lesion count, total enhancing burden and a few pooled descriptors. A set model with permutation-invariant pooling can be a later ablation. With only 19 PD-positive patients, a large spatial-temporal graph is difficult to justify as the initial approach.

If only patient-level labels were available, multiple-instance learning could aggregate lesion instances into a patient prediction. It does not supply verified lesion labels or solve target identity automatically. [Attention-based MIL, 2018](https://proceedings.mlr.press/v80/ilse18a.html).

**New metastases are a separate event type.** A crop around an existing target cannot establish absence of a distant new lesion. A lesion first annotated at FU may be newly formed, previously missed, or simply newly contoured. To model distant intracranial failure:

1. Enumerate whole-brain studies and all observed lesions at each visit.
2. Record whether a candidate is new, pre-existing, uncertain, or newly annotated.
3. Review disappearance and missing examinations.
4. Define local failure and new-lesion outcomes separately before building any patient-level combined prediction.

Complete baseline whole-brain burden may predict later new metastases, but that prognostic endpoint needs its own ascertainment. Detecting a new lesion already visible on today's MRI is current assessment.

## 7. Longitudinal prediction with a small event budget

### First model: explicit temporal features plus frozen embeddings

At each eligible landmark, compute a compact feature vector from information already available:

- Current lesion volume, enhancing volume if separable, diameter/shape and lesion/cavity phenotype.
- Changes from planning, the previous scan and the **past-only** nadir.
- Growth slope per elapsed day when dates are known.
- Current pretrained local/target and context embeddings.
- Differences between current and previous/baseline embeddings.
- Time since surgery/SRS; prescribed dose, fractions and lesion-specific coverage.
- Known clinical variables such as primary cancer and systemic therapy, if recovered.
- Observed lesion burden and data-quality/missingness indicators.

Fit PCA or another low-dimensional projection only on training-patient features, initially compare a small dimension such as 8–16, and use ridge/elastic-net logistic regression. Include a restrained boosting comparator if desired. Frozen features need substantial compression: 792 raw dimensions per scan plus differences are excessive relative to this event count.

Treat the listed dimensions and regularization settings as initial experiment choices. They should be tuned within grouped training folds, with few prespecified options.

### Second model: small temporal head

If image features add value, compare one GRU layer of about 32–64 hidden units against a shallow causal attention head. Use actual elapsed times and missingness, with all inputs truncated at the prediction landmark. Keep the image encoder frozen.

Train future labels from prefix histories; exclude visits after first confirmed failure from the first-failure forecast, or establish new treatment episodes. Normalize sampling/loss so that patients with many lesions and long follow-up do not dominate. Multiple prefixes increase training rows but not independent event evidence.

Do not feed retrospective PSP/PD labels as historical covariates unless the model is intended to receive diagnoses that were genuinely known at that time. A later adjudication can define the training target without becoming an earlier input.

After dates are recovered, a low-capacity landmark survival or discrete-time hazard head may handle several horizons more coherently than independently trained classifiers. With this cohort, compare it against a penalized tabular survival baseline before training a large survival transformer.

### Radiation: start with measured dosimetry

The current model learns a dose-volume CNN from scratch. With 92 patients, first test compact features computed on the relevant planning target: mean dose, near-minimum coverage such as D95/D98, near-maximum dose, prescription, fractions and selected normal-tissue dose-volume measures when clinically defined.

Verify units and DICOM dose scaling before calling stored values Gy. Use the appropriate treatment course. A patient-level dose map may cover several lesions; it is not evidence that every later lesion received that plan. Repeat SRS requires separate episode metadata.

Pair dose and planning MRI in a common physical frame. Independently recentered follow-up crops do not align voxel-by-voxel with the planning crop merely because their array shapes agree. Feature-level fusion is the simplest initial approach.

Predictive relationships between chosen dose and failure can reflect tumor size, anatomical constraints and clinician selection. This research should not infer the effect of changing dose from observational prediction alone.

## 8. Evaluation that reflects the intended use

### Patient-grouped validation

Use a fixed **outer 5-fold patient-grouped evaluation**, with a small inner grouped validation procedure for model selection. Balance folds by patient event status and lesion/event counts where feasible. There are only 19 patients with any PD label, so uncertainty will remain substantial and subgroup conclusions exploratory.

If clinically adjudicated events become too sparse for five folds, reduce the fold count. Do not choose folds or seeds according to which produces the highest score.

All scans, lesions, treatment episodes, augmentations and learned representations from a patient stay within one fold. Feature selection, PCA, imputation, harmonization, class weighting, head tuning and calibration are fitted using training data only.

An externally pretrained frozen encoder can process held-out images for inference. Any in-domain SSL adaptation must use training-fold patients; using held-out patients for adaptation would define a different, transductive experiment.

The existing 80/20 patient split is a useful smoke test, but it has no separate test set and is weak evidence for final model selection. Use an independent later-time or external-center cohort for confirmation, once available.

### Metrics and uncertainty

For next-observed-follow-up classification, report:

- AUPRC and its corresponding event prevalence, with AUROC as a secondary discrimination summary.
- Sensitivity at a prespecified specificity, or specificity at a clinically selected sensitivity.
- Brier score/log loss and calibration plots.
- Patient-cluster bootstrap confidence intervals for out-of-fold predictions.
- Event detection lead time, if dated and adjudicated.

For fixed-horizon survival prediction, use horizon-specific discrimination/calibration and censoring/competing-risk handling consistent with the chosen estimand. Avoid treating early loss to follow-up as event-free.

Thresholds and any calibration are selected within training/inner validation. Prefer simple calibration over flexible isotonic fits with so few events. Report results by prediction landmark; a planning-only model should not be compared to a late-follow-up model as though they make the same decision.

Evaluate target size, original acquisition spacing, postoperative cavity versus intact lesion, number/proximity of other lesions, mask source, treatment episode and PSP-like cases. Use these strata to find failures rather than claim reliable subgroup estimates from tiny samples.

### Essential ablations

| Comparison | What it establishes |
| --- | --- |
| Morphology/dose versus image-only versus combined | Whether images add information beyond measured size and treatment. |
| CLS versus target-mask pooling | Whether explicit target selection improves attribution. |
| Local versus context versus both | Whether local detail and broader context are complementary. |
| Current image versus baseline/current differences versus temporal head | Whether learned sequence modeling adds value over simple change features. |
| 1-mm local detail versus a validated finer branch; reduced-context alternative | Effect of resolution and field of view separately. |
| Manual masks versus automatic/propagated/blinded masks | Dependence on segmentation quality and annotation hindsight. |
| Single-lesion versus nearby/mixed-outcome multi-lesion scans | Robustness to the user's target-ambiguity concern. |
| Correct encoder preprocessing versus existing preprocessing | Whether normalization/padding mismatch changes transfer performance. |

Select a small number of these before testing, rather than optimizing all combinations on the same 19 positive patients.

Also run label-permutation and metadata-only controls, check for patient/study duplication, and verify that removing future inputs or changing future annotations cannot alter an earlier forecast. Keep preprocessing, localization and registration references within the available history.

Report the eventual study using TRIPOD+AI, and assess design/analysis bias with PROBAST+AI. These are reporting/appraisal tools, not substitutes for a sound endpoint and test cohort. [TRIPOD+AI, 2024](https://doi.org/10.1136/bmj-2023-078378), [PROBAST+AI, 2025](https://doi.org/10.1136/bmj-2024-082505).

## 9. Public data worth evaluating

| Resource | Potential use | What to verify |
| --- | --- | --- |
| **Yale-Brain-Mets-Longitudinal, TCIA, 2025** | External longitudinal imaging, representation adaptation on training data, tracking/segmentation development. Includes pre/post-treatment sequence data and clinical information. | Available masks, visit dates, lesion identities, treatment details and clinically compatible progression outcomes. A longitudinal archive is not automatically a labeled progression benchmark. [Collection](https://www.cancerimagingarchive.net/collection/yale-brain-mets-longitudinal/) |
| **Flouri et al., Scientific Data, November 2025** | 40 patients, 744 MRI sequence volumes, 65 segmented metastases, RT plans/CT and clinical/radiomic information. Particularly relevant to dose and longitudinal representation work. | 744 volumes do not mean 744 patients or independent visits. Review label definition and source/access conditions. [Dataset paper](https://www.nature.com/articles/s41597-025-06131-0) |
| **MOLAB / annotated brain-metastasis data** | Segmentation and diagnostic RN/tumor experiments; a potential external diagnostic comparator. | A RN diagnosis cohort does not directly provide future local-failure labels. Check overlap with encoder pretraining and related published evaluation cohorts. [Collection](https://doi.org/10.6084/m9.figshare.c.6194104.v1) |
| **BraTS-METS resources** | Learn or validate metastasis localization/segmentation using pretrained models and public annotations. | Pre/post-treatment scope, modality requirements and releases. Segmentation performance alone does not validate a forecast. The 2026 tracking study describes use of BraTS-METS 2023 training data. [Primary application](https://pubmed.ncbi.nlm.nih.gov/41994001/) |

Keep external-test patients out of all domain adaptation. A dataset used to adapt or select the encoder is not a pristine external evaluation afterward. Match inclusion criteria to this cohort, including cavities, small targets and available MRI sequences.

## 10. Concrete implementation sequence for this repository

### Phase A: repair the study definition and data inventory

Deliver an episode/visit table containing independent study IDs, acquisition/treatment dates, original spacing, available sequences, target identity, mask type/source, outcome certainty and follow-up status.

Review all 30 PD-positive lesions, all 14 PSP-positive lesions, planning PD cases, missing-planning cases and uncertain MTS/KAVITA negatives. Review apparently new or disappearing lesions separately. Determine whether each structure annotation is current, retrospective, or propagated.

**Completion condition:** eligible events/negatives are counted under a written endpoint, and all prediction inputs have an availability date.

### Phase B: export target-aware physical crops

Extend offline preprocessing to retain target masks, neighbor instance information, valid-image masks and physical crop metadata. Add local crops and preserve/reuse larger context. Derive physical morphology and lesion-specific planning dosimetry.

Verify affines and alignment on representative small lesions, cavities, multiple adjacent targets, large targets and varying original spacing. Use rigid alignment as the initial longitudinal reference; avoid registration that warps lesion growth away.

**Completion condition:** the target is identifiable in every eligible example, context is not mislabeled as the target, and no future mask/localization is needed for an earlier input.

### Phase C: run the smallest informative model comparison

Use the same grouped folds for:

1. Temporal morphology/dose baseline.
2. Baseline plus frozen BrainIAC features.
3. Baseline plus frozen dense-encoder features with mask pooling.

Initially use a regularized tabular head. Cache embeddings and document preprocessing. Add a 2D/2.5D checkpoint comparator if anisotropic acquisitions or small lesions suggest benefit. Include Dinov3D only with its implementation uncertainty resolved or clearly labeled.

**Completion condition:** out-of-fold predictions, uncertainty and errors show whether image features add usable information.

### Phase D: add temporal capacity only if warranted

Compare current/baseline/delta features with a small GRU or shallow causal head. Test dose fusion and contextual lesion pooling separately. Consider limited encoder fine-tuning only if it produces a repeatable improvement across grouped folds; unfreezing by a fixed epoch alone is not evidence of benefit.

**Completion condition:** added capacity improves the chosen endpoint without relying on leakage, one favorable split, or one unusually influential patient.

### Phase E: external or temporal confirmation

Evaluate the frozen chosen pipeline on compatible unseen patients. Report small-target misses, mask failures, mixed-lesion errors, postoperative performance and calibration. A useful result can be that a simple morphology model remains strongest; pretrained transfer should earn its place.

## 11. Current code changes implicated by the proposal

These are research findings; training code has not been changed.

| Current location | Observed behavior | Proposed change |
| --- | --- | --- |
| `ml/data/dataset.py` | Binary classes called healthy/PD; PSP and MTS/KAVITA map to healthy. Each MRI receives its current label. | Rename negative class to non-PD only after adjudication; preserve structure/status separately; construct explicit landmark/outcome examples. |
| `scripts/preprocess_scans.py` | Fixed 192³/1-mm crops, independently centered on each visit's bbox; masks are retained only as source metadata, not exported arrays. | Export target/neighbor masks, local/context views, physical measurements and availability-aware localization. |
| `ml/modeling/dinov3d.py` | Custom checkpoint-compatible encoder; unverified inference parity. Patch tokens exist, but forward returns CLS. | Verify authoritative inference; expose target-conditioned spatial features. |
| `ml/meta_arch.py` | CLS image feature, trainable dose CNN and per-MRI current-label loss. | Begin with frozen features plus measured dose; add forecast targets and a small head. |
| `ml/modeling/temporal.py` | Same-lesion causal attention, ordered positional indices, no elapsed-day information. | Keep temporal causality; add dates and explicit future horizon. Patient context should use observed-at-landmark information only. |
| `ml/data/data_module.py` | Random 80/20 patient split, no independent test cohort. | Save patient-grouped fold assignments and use nested selection plus external confirmation. |
| `scripts/build_training_manifest.py` | Attempts acquisition-date recovery, but the supplied manifest has no dates. | Recover metadata from actual source files and retain a scan-level inventory, including visits without target annotations. |

The README describes a three-class configuration in places, while the inspected dataset implementation is binary. Study documentation should reflect the actual code and endpoint before experiment results are interpreted.

## Final proposed study

**Primary model:** explicit target instance masks and physical local/context MRI features, frozen official pretrained encoder, morphology/dose/elapsed-time covariates, and a regularized landmark head.

**Primary endpoint:** confirmed future local progression at one agreed horizon after dates and adjudication are recovered. Before that, use an explicitly provisional next-observed-annotation endpoint.

**Primary evaluation:** patient-grouped out-of-fold prediction with uncertainty, followed by compatible temporal/external validation.

**Primary hypothesis:** pretrained lesion features improve future progression prediction beyond measured size change and treatment information.

This design directly handles multiple lesions inside one crop by identifying the target, handles resolution through physical geometry and a separate detailed local view, and uses the limited outcome data to train a small task-specific model rather than relearn MRI representation from scratch.
