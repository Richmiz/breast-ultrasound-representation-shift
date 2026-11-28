# Frozen Paper 1 protocol snapshot v1

Frozen at UTC: **2026-07-18T09:42:17Z**  
Protocol version: **0.2.1**  
Accepted split SHA-256: `1097f9ec41ee676bb5d563d5c0ebc3205539f1740d24a8c6378f47820b44cd82`  
Phase 1 v2 index SHA-256: `86bdc0f0eb208fe7cf3647c5b0b68d6197b9912c19a3585997a7eb385778df88`

This snapshot was created before diagnostic feature extraction, model training, or performance inspection. The structured SAP and estimand registry are co-authoritative where they make prose choices executable.

---
# Paper 1: execution protocol and phased research plan

## Working title

**Do Stable Features Travel? A Case-Grouped Perturbation and Device-Held-Out
Audit of Radiomics and Frozen Transformers in Breast Ultrasound**

Protocol version: **0.2.1**  
Protocol date: **18 July 2026**  
Primary dataset: **BUS-BRA only**  
Current stage: **Phase 2 complete and frozen; Phase 3 authorized but not started**

---

## 1. Decision and scope

Paper 1 will be an explanatory reproducibility benchmark. It will determine
which handcrafted and frozen-transformer representations remain stable,
discriminative, calibrated, and selectively reliable when lesion contours,
ultrasound appearance, preprocessing, image context, and acquisition device
change.

The organizing claim is:

> Radiomic and frozen-transformer representations have distinct, measurable
> failure signatures, and lesion localization changes robustness and device
> sensitivity in ways that an AUROC-only benchmark does not reveal.

The paper is deliberately narrower than the overall three-paper programme.

### Included

- BUS-BRA benign-versus-malignant breast-lesion classification;
- expert lesion masks as region-of-interest information;
- controlled one-factor-at-a-time perturbations;
- native-grid two-dimensional radiomics;
- frozen DINOv2-S, frozen BiomedCLIP, and a conventional frozen CNN comparator;
- common low-capacity probes;
- case-grouped repeated nested internal testing;
- case-level calibration and selective-prediction analysis;
- held-out BUS-BRA device analysis;
- device-decoding and artifact controls;
- an open, reusable perturbation and split benchmark.

### Excluded

- BrEaST, BUS-UCLM, BUSI, or any other external cohort;
- cross-centre or external-validation claims;
- reliability-weighted fusion as a new method;
- LoRA, adapters, prompt tuning, or full encoder fine-tuning;
- quantization, pruning, ONNX, TensorRT, or edge-deployment experiments;
- a new segmentation model;
- physical-millimetre radiomics or millimetre-wide margins;
- clinical deployment or autonomous diagnostic claims.

BrEaST and BUS-UCLM are reserved for the once-frozen external tests in Paper 2.
They must not be downloaded into this project, inspected, used to select a
representation, or used to tune preprocessing, perturbations, calibration,
thresholds, or hyperparameters during Paper 1.

### Intended use

The eventual programme concerns calibrated decision support for lesion triage.
Paper 1 itself is a methodological reliability audit, not a clinical product.
Its output is a malignancy probability, an uncertainty score, and evidence about
when those outputs become unreliable.

### Realistic publication tier

The minimum defensible target is a solid Q2 paper. Borderline Q1 potential
depends on whether the analysis explains failure mechanisms rather than merely
reporting performance changes. One public cohort and device-held-out testing are
not external clinical validation, and the manuscript must say so.

---

## 2. Why this paper is needed

Hybrid radiomics/deep-feature diagnosis is already crowded. A paper that simply
concatenates PyRadiomics and a deep vector, compares several classifiers, and
reports a small AUROC increase would be incremental. The unresolved question is
mechanistic: whether representations that look predictive in a conventional
split remain reliable when contours, acquisition appearance, preprocessing, and
scanner/device change, and whether lesion-local token pooling alters that
failure pattern.

The closest literature establishes the components but does not close this gap:

| Evidence anchor | What it establishes | What remains unresolved for Paper 1 |
|---|---|---|
| Wang, *Breast Ultrasound AI Under Dataset Shift: A Patient-Leakage-Aware Benchmark* (2026), [DOI 10.3390/diagnostics16101537](https://doi.org/10.3390/diagnostics16101537) | Patient-aware splitting, cross-dataset testing, ROI/whole-image comparison, calibration | No matched feature-level perturbation audit of radiomics and frozen transformer tokens |
| Tian et al., *Benign and malignant classification of breast tumor ultrasound images using conventional radiomics and transfer learning features: A multicenter retrospective study* (2024), [DOI 10.1016/j.medengphy.2024.104117](https://doi.org/10.1016/j.medengphy.2024.104117) | Multicentre radiomics plus transfer-feature classification | No perturbation reliability, frozen-foundation token analysis, or stability-to-calibration link |
| Wang et al., *A feature fusion method based on radiomic features and revised deep features for improving tumor prediction in ultrasound images* (2025), [DOI 10.1016/j.compbiomed.2024.109605](https://doi.org/10.1016/j.compbiomed.2024.109605) | Contemporary radiomic/deep fusion | The indexed report does not describe a reliability mechanism, sealed external evaluation, or uncertainty analysis |
| Bartolotta et al., *Artificial intelligence-based, semi-automated segmentation for the extraction of ultrasound-derived radiomics features in breast cancer: a prospective multicenter study* (2024), [DOI 10.1007/s11547-024-01826-7](https://doi.org/10.1007/s11547-024-01826-7) | Multicentre feasibility of radiomics from semi-automated contours | Does not connect controlled contour/acquisition changes to frozen representations and downstream calibration |
| Nastase et al., *Role of inter- and extra-lesion tissue, transfer learning, and fine-tuning in the robust classification of breast lesions* (2024), [DOI 10.1038/s41598-024-74316-5](https://doi.org/10.1038/s41598-024-74316-5) | Erosion/dilation and contextual tissue can change CNN classification | No feature-reliability estimands, frozen transformer patch tokens, or device-held-out calibration |
| Triantafyllou et al., *The Effect of Ultrasound Image Pre-Processing on Radiomics Feature Quality: A Study on Shoulder Ultrasound* (2025), [DOI 10.1007/s10278-025-01421-w](https://doi.org/10.1007/s10278-025-01421-w) | Ultrasound preprocessing alters radiomic quality in another anatomy | Does not answer the breast-lesion diagnosis question or compare matched frozen embeddings |

The proposed novelty is therefore primarily **analytical, benchmark-oriented,
and reproducibility-oriented**. It is not a claim that DINOv2, BiomedCLIP,
PyRadiomics, logistic regression, or lesion masks are new.

---

## 3. Preliminary BUS-BRA audit and consequences

The raw dataset presently in `BUSBRA/` was inspected before protocol design.
Phase 1 must reproduce these observations in durable manifests and executable
tests.

### Verified cohort structure

- 1,875 PNG images and 1,875 paired PNG masks;
- 1,875 metadata rows and 1,064 unique cases;
- 722 benign and 342 malignant cases;
- 811 cases with two images and 253 cases with one image;
- 607 malignant and 1,268 benign images;
- all images are decodable 8-bit grayscale;
- all masks are nonempty binary masks with one connected component;
- no exact duplicate images or masks were found by SHA-256;
- every metadata ID joins one-to-one to an image and mask.

### Device distribution at case level

| Device | Benign | Malignant | Total | Role in device-held-out analysis |
|---|---:|---:|---:|---|
| GE Logiq 5 | 350 | 140 | 490 | Confirmatory holdout |
| GE Logiq 7 | 327 | 161 | 488 | Confirmatory holdout |
| Toshiba Aplio 300 | 37 | 35 | 72 | Secondary holdout |
| U-Systems | 8 | 6 | 14 | Descriptive only |

Malignancy prevalence differs by device. Device-held-out discrimination,
calibration, and threshold results must therefore be interpreted together; a
single accuracy value would be misleading.

### Confirmed quality anomalies

- `bus_0856-l`, `bus_0857-r`, `bus_0912-l`, and `bus_0990-l` have CSV height
  values that differ from the decoded PNG height.
- `bus_0845-s` has a metadata bounding box that disagrees with the mask-derived
  box.
- Case 856 has view-level BI-RADS disagreement (4 versus 5), while pathology,
  histology, and device are consistent.
- Twelve masks touch an image boundary:
  `bus_0086-l`, `bus_0164-l`, `bus_0272-r`, `bus_0287-l`, `bus_0331-s`,
  `bus_0369-r`, `bus_0436-r`, `bus_0438-l`, `bus_0508-r`, `bus_0535-r`,
  `bus_0878-s`, and `bus_0959-s`.
- Mask area ranges from approximately 0.61% to 57.54% of the image, with a
  median near 6.22%.
- Pixel spacing is absent.

No anomaly will be silently corrected or deleted. The canonical manifest will
retain original metadata, decoded values, a discrepancy flag, and the
prespecified downstream decision.

### Critical split finding

The official `kFold` column in `5-fold-cv.csv` is case-grouped and may be used as
the first outer split. The supplied `valid_*` columns are image-level and leak
paired views of the same case between training and validation:

- 642 of 811 paired cases are separated in at least one five-fold validation
  flag;
- 783 of 811 paired cases are separated in at least one ten-fold validation
  flag.

Accordingly, every supplied `valid_*` field is prohibited. Phase 1 will generate
new case-grouped inner folds and tests that fail if any case occurs in more than
one role within a partition.

---

## 4. Research questions and hypotheses

### Research questions

1. Which radiomic features and frozen representations remain stable under
   clinically plausible contour, acquisition-appearance, preprocessing, and
   context changes?
2. Do radiomics, global transformer summaries, lesion-local patch summaries,
   biomedical embeddings, and conventional CNN features exhibit different
   failure signatures?
3. Does lesion-local patch pooling reduce context and device sensitivity
   relative to CLS or global patch pooling without an unacceptable reduction in
   clean discrimination?
4. Does training-only perturbation stability predict outer-test probability
   drift, calibration degradation, selective risk, and held-out-device failure?
5. Do conclusions change when models are ranked by Brier score, calibration, and
   selective risk rather than AUROC alone?

### Confirmatory hypotheses

**H1 — contour sensitivity.** The single H1 estimand uses signed-distance
boundary jitter at amplitude `0.10 × r_eq`. The three fixed replicates are
averaged within image before view aggregation. Let `d` be the case-level
absolute change between clean and perturbed calibrated malignancy probability.
The contrast is

`Δ_H1 = mean_case(d_radiomics − d_DINO-local)`.

H1 predicts `Δ_H1 > 0` for the Original-image, intratumoral, bin-width-8
radiomics L2-logistic probe versus the block-12 full-frame lesion-local DINOv2-S
L2-logistic probe. Erosion, dilation, the 5% jitter level, Brier change, and
feature-stability measures are prespecified supporting analyses, not alternate
ways to declare H1 successful.

**H2 — context sensitivity.** The single H2 perturbation sets pixels outside the
lesion plus a `0.25 × r_eq` ring to zero. With the same definition of `d`, the
contrast is

`Δ_H2 = mean_case(d_DINO-global-patch − d_DINO-local)`.

H2 predicts `Δ_H2 > 0` for block-12 global patch mean versus block-12
lesion-local patch mean. CLS, lesion-centred crops, and the corner-overlay
negative control are supporting mechanism analyses.

**H3 — clean discrimination retention.** The single H3 estimand is

`Δ_H3 = AUROC_DINO-local − AUROC_DINO-global-patch`

on clean outer-test cases. H3 predicts `Δ_H3 > −0.02`. The 0.02 margin is a
pragmatic benchmark margin, not a regulatory non-inferiority claim; robustness
outcomes are not additional H3 success conditions because they are tested by H1
and H2.

H1 and H2 use directional paired case-bootstrap tests of positive drift
contrasts; H3 tests the one-sided null `Δ_H3 ≤ −0.02`. Their three one-sided
p-values form one Holm-corrected family. Each hypothesis therefore has one
representation contrast, one condition, one primary outcome, and one success
rule. Two-sided 95% confidence intervals and all supporting outcomes are still
reported.

### Supporting hypotheses

**H4 — source robustness predicts device transport.** Across prespecified
representation variants, lower training-only perturbation drift will be
associated with smaller excess Brier score and smaller calibration degradation
when GE Logiq 5 or GE Logiq 7 is held out.

**H5 — reliability fails before ranking.** Acquisition/device shift will produce
material degradation in Brier score, calibration slope, and generalized
risk–coverage before producing an equally clear loss of AUROC.

H4 and H5 are supporting mechanistic analyses because the number of independent
device domains is small. They will be reported with effect sizes and uncertainty
and will not be promoted to confirmatory claims after results are seen.

### Null or mixed results remain publishable

The benchmark is not conditioned on DINOv2 “winning.” A defensible null result
would show that apparently different representations have comparable failure
profiles under a rigorous, public, case-safe protocol. A mixed result—such as
radiomics being more contour-sensitive but better calibrated, or local pooling
being more robust but less discriminative—is scientifically more informative
than a small unqualified AUROC gain.

---

## 5. Inferential unit, labels, and permitted information

### Inferential unit

The **case** is the inferential, splitting, calibration, bootstrap, and reporting
unit. Image-level outputs are intermediate observations only.

Primary multi-image handling:

1. keep all available images for a case in the same split;
2. give each image training weight `1 / number_of_images_for_case`, so every case
   contributes total weight one;
3. generate one logit per image;
4. average logits within case;
5. fit post-hoc calibration to case-level out-of-fold aggregated logits;
6. compute every primary metric from one prediction per case.

Sensitivity analyses will compare:

- early mean feature aggregation followed by one case-level probe; and
- one deterministic representative image chosen by largest mask-area fraction,
  with lexicographic image-ID tie-breaking.

This policy uses all observations without allowing cases with two images to
count twice. It also avoids inventing clinical meaning for filename suffixes.

### Target

- binary pathology: benign versus malignant;
- malignant is the positive class;
- reference labels come from BUS-BRA metadata and its documented diagnostic
  verification.

### Predictor allowlist and prohibited information

The predictor allowlist is deliberately narrow: image pixels, the expert mask or
mask-derived bounding box used only as ROI geometry, fold-contained radiomic
features, and frozen-encoder features. A variable not on this list cannot enter
a malignancy predictor.

The explicit denylist includes case/image ID, paths and filename suffixes,
BI-RADS, histology, device, side, official or inner fold assignments, view count,
image dimensions, lesion area or area fraction, border status, and any
annotation or artifact-QC decision derived after viewing model errors.

BI-RADS, histology, device, view count, dimensions, lesion-area fraction, and
border-touching status may be used only for prespecified subgroup, confounding,
and failure analyses. The same allowlist and denylist are machine-readable in
`configs/study.yaml` and tested before modelling.

---

## 6. Split and leakage-control protocol

### Repeated outer internal testing

The primary repeated outer design contains 15 partitions if the official fold
passes the duplicate-safety gate:

1. repeat 1 reproduces the official, verified, case-grouped five-fold `kFold`
   assignment;
2. repeats 2 and 3 use scikit-learn 1.5.2
   `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)` with seeds
   1703 and 1702 under the deterministic amendment in
   `configs/split_amendment_v1.yaml`;
3. the stratification target is the literal joint string
   `Pathology + "|" + Device`;
4. the grouping key is a confirmed cross-case duplicate connected component,
   or the case ID when no such component exists;
5. all split tables are generated from one row per case and then joined back to
   images.

For regenerated repeats, every fold must be within 2% of the ideal case count,
within 0.03 absolute malignancy prevalence of the cohort, and within 0.05 for
GE Logiq 5 and GE Logiq 7 prevalence; each rare device must appear in every
fold. Failure stops split freezing and requires a label-blinded protocol
amendment—never a search based on model performance.

Leakage safety takes precedence over reproducing the official allocation. If a
confirmed cross-case duplicate component spans official folds, the official
allocation becomes audit-only and the primary three repeats are regenerated
with seeds 1700, 1701, and 1702. That contingency is resolved and recorded in
Phase 1 before any features are extracted.

The official ten-fold allocation is not part of the primary analysis. It may be
used only as a labeled sensitivity analysis if time permits.

### Inner model selection

Each outer-training partition receives a newly generated three-fold inner split
with seed 1711 and case grouping. Inner folds control:

- missing-value handling;
- scaling;
- low-variance filtering;
- radiomic correlation pruning;
- optional stability filtering baseline;
- regularization strength;
- SVM hyperparameters;
- any PCA sensitivity analysis;
- calibration;
- the source-fixed 95%-sensitivity threshold.

The existing `valid_*` columns are never used.

### What the outer test may not influence

- model, layer, pooling, crop, perturbation, or severity choice;
- feature extraction configuration;
- feature removal or stability threshold;
- imputation, scaling, PCA, or harmonization parameters;
- classifier hyperparameters;
- calibration mapping;
- decision threshold;
- abstention threshold;
- post-hoc anomaly removal.

### Device-held-out design

Device-held-out experiments are separate from the repeated outer analysis:

- hold out all GE Logiq 5 cases, train and calibrate on other devices;
- hold out all GE Logiq 7 cases, train and calibrate on other devices;
- repeat with Toshiba as a secondary, explicitly lower-powered analysis;
- report U-Systems descriptively without confirmatory testing.

Inner selection and cross-fitted calibration use only the training devices.
Device prevalence is reported alongside every result. No target-aware ComBat is
allowed. A training-only harmonization sensitivity analysis may be added only if
its inputs and parameters are fully fold-contained, but it is not part of the
primary paper.

### Leakage tests that must be executable

- zero case overlap among train, validation, and test;
- zero feature-selection fit on outer-test rows;
- zero global normalization statistics from outer-test images;
- no output cache keyed by label;
- no calibration or threshold fit on outer-test predictions;
- all views of a case share one role;
- duplicate/near-duplicate groups, if any are later found, share one role;
- external dataset directory guard remains active.

---

## 7. Complete technical pipeline

```text
BUS-BRA image + expert mask
→ immutable image/case manifest and anomaly registry
→ case-grouped outer/inner split registry
→ clean reference plus deterministic one-factor perturbations
→ branch A: native grayscale and native mask
    → PyRadiomics 2D intratumoral features
    → optional lesion-relative ring descriptors
→ branch B: deterministic full-frame letterbox/crop at 224 × 224
    → frozen DINOv2-S tokens from predeclared blocks
    → CLS / global patch / lesion-local / lesion-plus-ring summaries
→ branch C: frozen BiomedCLIP global embedding
→ branch D: frozen EfficientNet-B0 global feature
→ fold-contained preprocessing and common low-capacity probes
→ inverse-view-count training weights
→ mean image logit per case
→ cross-fitted case-level calibration
→ fixed source threshold and predictive-entropy uncertainty
→ clean, perturbation, and device-held-out evaluation
→ feature-failure maps, calibration/selective-risk analysis, and manuscript
```

### 7.1 Radiomics branch

Primary radiomics are extracted from native grayscale and the native expert
mask—not from the 224-pixel transformer input.

The primary configuration is:

- PyRadiomics 3.1.0 in an isolated Python 3.9 CPU environment;
- two-dimensional extraction with `force2D`;
- no spatial resampling because physical spacing is absent;
- no unverified image normalization;
- fixed bin width 8 on the native 8-bit grayscale scale;
- Original image type only;
- first-order, GLCM, GLRLM, GLSZM, GLDM, and NGTDM families;
- dimensionless shape2D features only in the primary predictor;
- absolute area, perimeter, diameter, and axis-length features extracted through
  the separate `configs/radiomics_shape_sensitivity.yaml` recipe, retained only
  for sensitivity/description, and labeled as pixel-scale and scale-sensitive.

An intratumoral mask is primary. A lesion-relative peritumoral ring may be
evaluated secondarily using a fixed fraction of equivalent lesion radius. It
must never be described in millimetres. Wavelet and LoG expansions are excluded
from the core paper because they multiply the feature space and introduce
filter/preprocessing choices that are unnecessary for the main reliability
question.

Radiomic feature processing inside each inner-training fold:

1. remove extraction failures and features with excessive missingness according
   to a frozen rule;
2. median-impute from training cases only;
3. remove near-zero-variance features;
4. prune one of any pair with absolute training Spearman correlation above 0.90,
   using a deterministic family/name tie-break;
5. robust-scale or z-scale from training cases only;
6. fit the same primary regularized logistic probe used for deep features.

An ICC/CCC stability-filtered radiomics model is a baseline, not the new method.
The filter is estimated entirely inside training data.

### 7.2 Frozen transformer branch

**DINOv2-S** (`facebook/dinov2-small`) is the primary frozen backbone. The
encoder is never updated. The primary project transform replicates grayscale to
three channels, bicubic-resizes with preserved aspect ratio, zero-letterboxes to
224 × 224, and then applies the mean/std normalization recorded by the pinned
Hugging Face processor. This intentionally differs from the processor's native
shortest-edge resize plus centre crop: the letterbox preserves the complete
ultrasound field. The native processor geometry is therefore a prespecified
sensitivity analysis, not silently described as the registered transform. A
lesion-centred crop uses a square side equal to the larger mask bounding-box
dimension plus `2 × margin × r_eq`, with a primary margin of `1.0 × r_eq` per
side and 0.5/2.0 sensitivity margins.

Predeclared DINOv2 blocks are 6, 9, and 12; block 12 is primary. The summaries
are:

- CLS token;
- mean of all patch tokens;
- lesion-local patch mean weighted by fractional patch–mask overlap;
- lesion-plus-relative-ring patch mean.

The mask is mapped through the exact crop, pad, resize, and token-grid
transform. Alignment is validated with synthetic phantoms and contact sheets.
No layer is selected because it performs best on an outer test.

**BiomedCLIP** provides a biomedical global-embedding comparator. Its projected
global image embedding and pinned model-card/OpenCLIP preprocessing are primary.
Local BiomedCLIP tokens are excluded from the core design unless Phase 4 proves
that they can be extracted without brittle hooks and with a fixed, documented
public interface.

**EfficientNet-B0** with ImageNet weights provides an ordinary frozen transfer
baseline using the transform registered by its TorchVision weights. It
separates “foundation-model robustness” from the effect of using any pretrained
visual encoder. Its weight download, hash, batch-16 smoke, and transform
fingerprint are explicitly deferred to the Phase 4 pilot; it is not required to
start the CPU-only Phase 1 audit.

DINOv2 and BiomedCLIP repositories are resolved to immutable Hub commits in
Phase 0, with model-file hashes, preprocessing fingerprints, version-snapshot
hashes, and output schemas stored. EfficientNet receives the same provenance
gate in Phase 4. A representation can be extracted only after its own gate has
passed; subsequent extraction for that representation operates offline.

### 7.3 Diagnostic probes and simple hybrid context

The common primary probe is L2-regularized logistic regression with a small
predeclared regularization grid. It is deliberately low capacity so the paper
tests representations rather than head architecture.

Secondary baselines:

- linear SVM;
- RBF SVM with a very small common grid;
- random forest and XGBoost as sensitivity checks;
- radiomics-only;
- each frozen representation alone;
- simple radiomics plus DINO concatenation;
- unweighted late probability averaging.

Simple concatenation and late averaging provide context only. No
reliability-weighted feature selector, gate, sparse group objective, or learned
fusion contribution is introduced in Paper 1; those belong to Paper 2.

### 7.4 Calibration, thresholding, and abstention

The primary calibration method is Platt scaling fit to case-level,
inner-out-of-fold aggregated logits from the outer-training data. Isotonic
calibration is a secondary sensitivity analysis because the calibration sample
is modest.

For threshold metrics, the decision threshold is chosen within outer-training
data to target 95% sensitivity and is then frozen. It is not reselected for a
perturbation or held-out device.

Primary uncertainty is binary predictive entropy of the calibrated case
probability. This keeps abstention analysis reproducible and avoids introducing
a separately trained uncertainty network. Fold/seed disagreement may be
reported as a secondary uncertainty score.

---

## 8. Perturbation protocol

The primary design is one factor at a time. It does not create a Cartesian
product of contour, appearance, crop, and compression changes. For every
stochastic replicate, the unsigned 32-bit seed is the first eight hexadecimal
digits of SHA-256 over
`1729|image_id|operation|level|replicate`. Severity is frozen after label-blinded
visual and quantitative QC, before diagnostic modelling.

Equivalent lesion radius is

`r_eq = sqrt(mask_area / π)`.

All contour distances are fractions of `r_eq`, not millimetres.

| Family | Perturbation | Prespecified levels | Purpose |
|---|---|---|---|
| Contour | Erosion | 5%, 10%, 20% of `r_eq` | Simulate conservative contouring |
| Contour | Dilation | 5%, 10%, 20% of `r_eq` | Simulate inclusive contouring |
| Contour | Signed-distance boundary jitter | 5%, 10% amplitude; 3 seeds | Simulate irregular observer variation |
| Contour control | Shifted mask | 50% of `r_eq` | Negative control for genuine ROI dependence |
| Appearance | Gamma | 0.80, 1.20 | Gain/display nonlinearity |
| Appearance | Contrast about image median | 0.85, 1.15 | Acquisition/display contrast |
| Appearance | Multiplicative speckle | σ 0.03, 0.07; 3 seeds | Ultrasound speckle variation |
| Appearance | Gaussian blur | σ 0.5, 1.0 pixel | Resolution/focus degradation |
| Compression | JPEG | quality 90, 70 | Export/compression variability |
| Preprocessing | Resize interpolation | bicubic reference, bilinear alternative | Numerical pipeline sensitivity |
| Context | Background masking | retain lesion plus `0.25 × r_eq` ring | Background/style dependence and H2 condition |
| Context | Lesion-centred crop | margin 1.0 × `r_eq`; 0.5/2.0 sensitivity | Context-amount sensitivity |
| Context control | Synthetic corner overlay | fixed 16-pixel checkerboard outside ROI | Shortcut sensitivity |
| Radiomics-only | Bin width | 4, 8 reference, 16 | Discretization sensitivity |
| Radiomics-only | Normalization | off reference, fixed documented alternative | Preprocessing sensitivity |

The signed-distance jitter adds a seeded, zero-mean, unit-standard-deviation
Gaussian random field, smoothed with `σ = 0.25 × r_eq`, to the signed-distance
map at the stated amplitude and thresholds the result at zero. Multiplicative
speckle uses `I' = clip(I × (1 + ε), 0, 255)` with
`ε ~ Normal(0, σ²)`. The shifted-mask control translates by `+0.50 × r_eq` on
the x-axis with nearest-neighbour interpolation. Background masking sets pixels
outside the specified dilated ring to zero.

The corner control is a 16 × 16, 4-pixel-cell black/white checkerboard. Corners
are tried clockwise from top-left; the first corner that does not intersect the
ROI plus ring is used, and the case is marked invalid if none qualifies. These
recipes and the canonical seed material are duplicated in
`configs/perturbations.yaml` and must be unit-tested before feature extraction.

If an erosion empties a small lesion, it is marked invalid at that severity; the
severity is not silently weakened for that case. Validity and missingness are
reported by lesion-size group. Dilation is clipped to the image boundary and
border-touching lesions receive a prespecified sensitivity analysis.

### Severity QC

A label-blinded, device- and lesion-size-spanning sample of approximately 200
images is used to inspect:

- mask Dice and relative area change;
- SSIM and intensity-histogram change;
- whether the ROI remains anatomically plausible;
- whether the synthetic overlay remains outside the lesion;
- whether mild, moderate, and severe levels are monotonically ordered;
- whether crop/token masks align.

Pathology labels and model predictions are not shown during severity QC.
Severity cannot be altered because it improves classification.

### Perturbed evaluation

The clean outer-trained probe, clean calibration mapping, and clean decision
threshold are applied unchanged to the perturbed outer-test images. The primary
question is sensitivity of a fixed deployed pipeline. Retraining on
perturbations is outside the primary analysis and, if added, must be labeled as
a secondary augmentation experiment rather than robustness measurement.

---

## 9. Outcomes and statistical analysis

### 9.1 Feature and representation stability

Radiomic features and fixed embedding dimensions:

- Lin's concordance correlation coefficient between clean and perturbed values;
- Spearman rank correlation;
- absolute-agreement ICC across clean and severity conditions, with the exact
  estimator and confidence-interval method fixed in Phase 2;
- median and worst-decile standardized absolute drift;
- stable-feature fraction at ICC/CCC 0.75 and 0.90, reported as descriptive
  thresholds rather than data-driven cutoffs.

Frozen embedding matrices:

- per-case cosine distance;
- normalized L2 distance;
- linear CKA at cohort level;
- feature-wise CCC/ICC;
- k-nearest-neighbor overlap as a secondary neighborhood-preservation measure.

Radiomic CCC and transformer cosine drift are not treated as numerically
interchangeable. Cross-family claims use common downstream prediction outcomes.

### 9.2 Primary prediction-level outcomes

- mean absolute case-probability change;
- Brier-score change;
- prediction-flip rate at the source-fixed threshold;
- clean and perturbed ROC-AUC;
- clean and perturbed PR-AUC;
- calibration slope and intercept.

H1 and H2 each use mean absolute case-probability drift as their sole primary
outcome; H3 uses the clean AUROC difference as its sole primary outcome. Brier
change, flip rate, perturbed AUROC/PR-AUC, and calibration measures are key
supporting outcomes. This hierarchy prevents outcome switching while retaining
the clinically important reliability analyses that AUROC alone cannot reveal.

### 9.3 Selective prediction

- area under the generalized risk–coverage curve (AUGRC), primary;
- conventional AURC, secondary;
- failure-detection AUROC;
- error at 80%, 90%, and 95% retained coverage;
- coverage achievable at prespecified error limits.

Lower risk–coverage area is better. AUGRC and AURC definitions, integration
convention, and tie handling must be unit-tested against a small hand-calculated
example.

### 9.4 Threshold metrics

- sensitivity and specificity;
- balanced accuracy;
- Matthews correlation coefficient;
- F1 score;
- positive and negative predictive values;
- net benefit at the source-fixed operating point as a secondary description.

Threshold metrics use the source-fixed 95%-sensitivity threshold. They are not
optimized separately for every test condition. A separate decision-curve
analysis evaluates net benefit over probability thresholds 0.05–0.50 in 0.01
steps; it is not tied to the classification threshold. Because BUS-BRA is not a
prevalence-representative screening cohort, decision curves are interpreted as
within-cohort utility sensitivity rather than direct population benefit.

### 9.5 Device shortcut and domain analysis

- balanced accuracy of a multinomial linear probe that predicts device from each
  representation;
- held-out-device discrimination, Brier score, calibration, and selective risk;
- excess held-out-device error relative to grouped internal testing;
- association between device decodability, perturbation drift, and held-out
  degradation.

Device labels are used only in this audit and never in the malignancy predictor.

### 9.6 Confidence intervals and tests

- at least 2,000 case-level bootstrap replicates;
- pathology/device-stratified resampling where estimand-compatible;
- paired case bootstrap for differences in Brier, PR-AUC, probability drift,
  flip rate, AUGRC, and threshold metrics;
- paired bootstrap as the primary AUROC comparison; DeLong only as supporting
  analysis when assumptions are satisfied;
- the mean across repeat-level estimates is recomputed within each bootstrap
  sample;
- the 15 outer folds are not treated as 15 independent experiments;
- one directional paired case-bootstrap p-value for each of H1, H2, and H3,
  followed by Holm correction across exactly those three tests;
- two-sided 95% intervals for all confirmatory effect estimates even though the
  frozen hypotheses are directional;
- Benjamini–Hochberg correction within each prespecified exploratory ablation
  family;
- effect sizes and confidence intervals reported even when a corrected
  p-value is not significant.

### 9.7 Subgroups and failure analysis

Prespecified subgroups:

- device;
- BI-RADS;
- relative lesion-area quartile;
- one-image versus two-image cases;
- image-dimension bands;
- border-touching masks;
- sufficiently populated histology categories.

No subgroup claim will be made from extremely small cells. U-Systems results are
descriptive. Failure-case review will be blinded to representation identity
where possible and will distinguish verified image properties from speculative
clinical interpretation.

---

## 10. Environment and compute contract

### Detected machine

- NVIDIA GeForce RTX 4060 Laptop GPU;
- 8,188 MiB VRAM;
- 12 GB system RAM;
- Windows single-machine environment;
- Python 3.11 available for the main environment;
- Python 3.9 supplied as an isolated project-managed radiomics runtime.

Although the original programme assumed an RTX 4050, the live machine is an RTX
4060 laptop. The study retains a **6 GB peak-VRAM portability ceiling** so the
pipeline remains credible for an 8 GB RTX 4050-class laptop. Performance and
latency claims must name the measured RTX 4060 and must not be presented as RTX
4050 measurements.

### Environment architecture

- `.venv`: Python 3.11, PyTorch 2.7.1/CUDA 12.8 wheel, torchvision 0.22.1,
  Transformers 4.35.2, OpenCLIP 2.23.0, classical ML, statistics, notebooks,
  and tests;
- `.venv-radiomics`: managed Python 3.9, PyRadiomics 3.1.0, SimpleITK, and
  CPU-only extraction;
- feature exchange: immutable Parquet plus JSON provenance;
- caches: `.cache/` on the project drive, not the constrained system drive;
- one encoder loaded at a time;
- 0–2 data workers;
- `torch.inference_mode()` and FP16 autocast;
- no persistent cache of every perturbed PNG.

The Python 3.9 runtime is isolated because PyRadiomics 3.1.0 publishes a Windows
CPython 3.9 wheel but not a CPython 3.11 wheel. It is an offline scientific
sidecar, not a network-facing runtime.

### Expected resources

| Resource | Planning estimate |
|---|---:|
| DINOv2-S peak VRAM | 1–2.5 GB |
| BiomedCLIP peak VRAM | 2.5–4.5 GB |
| Enforced portability ceiling | 6 GB |
| Primary input | 224 × 224 |
| DINOv2-S batch | 8 initially; increase only after pilot |
| BiomedCLIP batch | 4 initially |
| Encoder training runs | 0 |
| Main outer partitions | 15 |
| Device holdout fits | 3 inferential/secondary plus 1 descriptive |
| Frozen encoder forwards | approximately 60,000–150,000 |
| GPU extraction time | approximately 1–6 hours; replace with Phase 4 measurement |
| CPU radiomics time | approximately 4–20 hours, perturbation dependent |
| CPU probe/statistical fits | approximately 1,000–3,000 inexpensive fits |
| Project storage | approximately 10–20 GB including models and derived artifacts |
| Downstream CPU share | more than 80% |

The 12 GB system RAM is the tighter constraint. Embeddings are written in
chunks, model families are processed sequentially, and bootstrap calculations
operate on compact case-level prediction tables rather than image tensors.

### Environment acceptance tests

- exact version snapshots, lock-constrained rerun support, and `pip check`;
- CUDA tensor and matrix multiplication;
- a real BUS-BRA DINOv2 batch-8 forward, expected token shape `8 × 257 × 384`;
- deterministic repeated DINOv2 inference and enforced 6 GiB peak ceiling;
- a real BUS-BRA BiomedCLIP batch-4 forward with finite embeddings and the same
  enforced ceiling;
- model commit, weight-file hash, and preprocessing fingerprint capture;
- two identical PyRadiomics extractions on one real image/mask;
- dataset counts and image/mask decode;
- external-dataset quarantine check;
- test suite pass.

### Phase 0 measured completion record

All Phase 0 gates passed on 18 July 2026. The final model smoke was rerun fully
offline after the immutable snapshots had been populated.

| Check | Measured result |
|---|---|
| Main/radiomics dependency graphs | both `pip check` passes |
| CUDA | PyTorch 2.7.1+cu128 on RTX 4060 Laptop GPU |
| DINOv2-S | commit `ed25f3a…`; batch 8; `8 × 257 × 384`; 227,154,944 bytes (216.6 MiB) peak allocated VRAM |
| BiomedCLIP | commit `9f341de…`; batch 4; `4 × 512`; 1,030,048,768 bytes (982.3 MiB) peak allocated VRAM |
| Portability ceiling | 6,442,450,944 bytes (6 GiB); both models pass with wide margin |
| PyRadiomics | 95 features; two repeats; maximum absolute difference 0.0 |
| Project tests | 7 passed; 1 expected skip for the not-yet-created Phase 1 split registry |
| Static validation | PowerShell parser, Python compilation, YAML load, and Ruff pass |

The durable evidence is in
`artifacts/environment/phase0_validation.json`, with detailed reports in
`environment_check.json`, `radiomics_smoke.json`, and `model_smoke.json`. The
EfficientNet provenance and batch gate remain deliberately assigned to Phase 4.

---

## 11. Phased execution programme

Each phase has an explicit exit gate. A later phase cannot compensate for a
failed leakage, provenance, or determinism gate.

### Phase 0 — Environment, repository shell, and scope lock

**Objective:** create a reproducible project that can run frozen-model,
radiomics, statistical, and notebook work without contaminating the external
cohorts.

**Work packages**

1. Establish the project layout, ignored raw/generated paths, package shell,
   configuration files, and artifact directories.
2. Create the Python 3.11 ML environment and Python 3.9 radiomics sidecar.
3. Redirect Hugging Face, Torch, and pip caches to the project drive.
4. Pin direct dependencies, freeze transitive version snapshots, and consume
   existing snapshots as constraints on reruns. These are exact version locks,
   not a claim of `--require-hashes` bitwise package reconstruction.
5. Verify CUDA, DINOv2, BiomedCLIP, PyRadiomics, and sample image/mask handling.
6. Record actual hardware, package versions, model revisions, file hashes,
   preprocessing fingerprints, and peak VRAM.
7. State the Paper 1/Paper 2 boundary and enforce sealed external-directory
   checks.

**Outputs**

- `environment/ml-requirements.txt`;
- `environment/radiomics-requirements.txt`;
- `environment/ml-lock.txt`;
- `environment/radiomics-lock.txt`;
- `scripts/setup.ps1`;
- `scripts/activate.ps1`;
- `scripts/check_environment.py`;
- `scripts/smoke_models.py`;
- `scripts/smoke_radiomics.py`;
- `configs/*.yaml`;
- `artifacts/environment/*.json`;
- baseline `pytest` suite.

**Exit gate**

- environments install without unresolved dependencies;
- main and radiomics smoke tests pass;
- exact version-snapshot files exist and are consumed as rerun constraints;
- DINOv2 and BiomedCLIP stay below 6 GB peak VRAM;
- external dataset guard passes;
- no Phase 0 model weights remain referenced only by a moving branch name.

**Estimated burden:** 1–3 hours once downloads complete.  
**Manuscript contribution:** software/environment paragraph and reproducibility
supplement.

### Phase 1 — BUS-BRA provenance, quality audit, and immutable split registry

**Objective:** turn the raw archive into a case-safe, auditable execution
contract before any performance modelling.

**Work packages**

1. Record dataset source, Zenodo record, archive checksum, extraction date,
   license, dataset-paper citation, and local raw-root policy.
2. Hash every raw image, mask, CSV, and license file with SHA-256.
3. Build one canonical image-level manifest containing:
   - original ID and case ID;
   - image and mask relative paths;
   - suffix/view code without speculative semantics;
   - pathology, histology, BI-RADS, device, and side;
   - original CSV dimensions and decoded dimensions;
   - original BBOX and mask-derived BBOX;
   - mask area, relative area, component count, hole count, and border contact;
   - official outer fold;
   - exact/near-duplicate group;
   - anomaly flags and downstream decision.
4. Build a separate one-row-per-case table with pathology consistency, device,
   view count, BI-RADS/histology descriptors, lesion-size summaries, and outer
   fold.
5. Audit exact duplicates with raw-file SHA-256 and decoded-pixel SHA-256 over
   `(height|width|uint8 grayscale bytes)`. Generate near-duplicate candidates
   with 64-bit pHash (`hash_size=8`, `highfreq_factor=4`) at Hamming distance ≤4,
   then confirm them through label-blinded visual/structural comparison. Uncertain
   candidates are conservatively co-grouped; every adjudication has a reason and
   contact-sheet reference.
6. Create a human-readable anomaly registry and contact sheets for the four
   dimension mismatches, BBOX discrepancy, BI-RADS conflict, 12 border-touching
   masks, lesion-size extremes, and any newly discovered issue.
7. Preserve original metadata. Use decoded dimensions and mask-derived geometry
   downstream only through explicit canonical columns.
8. Revalidate the official `kFold` case grouping.
9. Prove the supplied `valid_*` leakage and mark those columns forbidden.
10. Generate the two additional outer repeats and every grouped inner fold with
    the exact algorithm, seeds, joint stratum, duplicate grouping key, and balance
    gates in `configs/study.yaml`. If the official fold separates a confirmed
    duplicate component, make it audit-only and use seeds 1700/1701/1702.
11. Produce device/fold/pathology balance tables and split hashes, and stop before
    freezing if any regenerated fold fails its prespecified balance gate.
12. Add tests that fail on missing pairs, nonbinary/empty masks, inconsistent
    pathology, duplicate separation, or case overlap.

**Outputs**

- `data/manifests/busbra_manifest_v1.parquet`;
- `data/manifests/busbra_manifest_v1.csv`;
- `data/manifests/busbra_cases_v1.parquet`;
- `data/manifests/file_hashes_sha256_v1.csv`;
- `data/manifests/dataset_audit_v1.json`;
- `data/manifests/data_dictionary_v1.md`;
- `artifacts/qa/anomaly_registry_v1.csv`;
- `artifacts/qa/data_quality_report_v1.md`;
- `artifacts/qa/contact_sheets/`;
- `splits/paper1_outer_inner_v1.parquet`;
- `splits/split_summary_v1.csv`;
- `artifacts/provenance/phase1_artifact_hashes_v1.csv`;
- executable Phase 1 tests.

The initial v1 split package is retained as blocked audit evidence. Under the
registered 0.2.1 amendment, the accepted freeze package additionally contains:

- `configs/split_amendment_v1.yaml`;
- `data/manifests/dataset_audit_v2.json`;
- `data/manifests/data_dictionary_v2.md`;
- `artifacts/qa/anomaly_registry_v2.csv`;
- `artifacts/qa/data_quality_report_v2.md`;
- `splits/paper1_outer_inner_v2.parquet`;
- `splits/split_summary_v2.csv`;
- `artifacts/provenance/phase1_artifact_hashes_v2.csv`.

**Exit gate**

- all 1,875 images and masks and all 1,064 cases are accounted for;
- all exclusions or retentions are explicit and reversible;
- zero unresolved image/mask joins;
- zero conflicting pathology or device within a case;
- zero case overlap within any partition;
- every confirmed cross-case exact/near-duplicate group is co-grouped or explicitly adjudicated before split freezing;
- official outer fold reproduced if duplicate-safe; otherwise its audit-only replacement and precedence decision are documented;
- supplied inner flags never enter the new registry;
- split balance is documented, not assumed;
- every output has a schema/version and content hash.

**Estimated burden:** 1–3 focused days; CPU only.  
**Manuscript contribution:** cohort flow, Table 1, data/split methods, leakage
statement, and quality appendix.

### Phase 2 — Statistical analysis plan and protocol freeze

**Objective:** freeze all choices that could otherwise be tuned after seeing
performance.

**Completion status:** completed and hashed before diagnostic feature extraction,
model training, or performance inspection. The authoritative handoff is
`protocol/phase2_freeze_report_v1.md`.

**Work packages**

1. Finalize H1–H5, confirmatory contrasts, estimands, practical margins, and
   multiplicity families.
2. Freeze case aggregation, classifier grids, calibration, thresholds,
   uncertainty, bootstrap, and subgroup rules.
3. Freeze radiomic families, shape exclusions, DINO blocks, pooling summaries,
   BiomedCLIP scope, and the conventional CNN baseline.
4. Freeze perturbation recipes, canonical seed derivation, candidate severity
   range, QC rules, invalid-mask handling, and the primary H1/H2 condition names.
5. Freeze the 0.05–0.50 decision-curve threshold grid and its prevalence-bounded
   interpretation.
6. Create a structured statistical-analysis YAML and a timestamped protocol
   snapshot.
7. Define all result-table schemas before values exist.
8. Define stop/go rules and the permissible handling of extraction failures.

**Outputs**

- `protocol/paper1_protocol_v1.md`;
- `protocol/statistical_analysis_plan_v1.yaml`;
- `protocol/estimand_registry_v1.csv`;
- frozen configuration bundle and SHA-256 registry;
- empty result-table schemas.

**Exit gate**

- a timestamped, hashed protocol exists before diagnostic results;
- every confirmatory hypothesis maps to one exact contrast and outcome;
- no unresolved choice can be settled by inspecting outer-test performance.

**Estimated burden:** 1–2 days; CPU only.  
**Manuscript contribution:** hypotheses, outcomes, statistical methods, and
supplementary protocol.

### Phase 3 — Perturbation engine and label-blinded QC

**Objective:** implement deterministic, plausible, and measurable perturbations
without selecting them for favorable model behavior.

**Work packages**

1. Implement pure, parameterized image and mask transformations.
2. Use signed-distance or morphology operations in equivalent-radius units.
3. Record seed, parameters, input hash, output recipe hash, and validity.
4. Implement alignment-safe transformer crop/resize/mask mapping.
5. Generate label-hidden contact sheets across device and lesion-size ranges.
6. Quantify mask Dice/area change, SSIM, histogram change, and severity order.
7. Reject only anatomically or numerically invalid settings, documenting why.
8. Unit-test determinism, intensity bounds, mask binary status, ROI intersection,
   and non-intersection of the synthetic corner overlay.

**Outputs**

- perturbation library under `src/`;
- perturbation manifest;
- QC metric tables;
- blinded contact sheets;
- severity-decision log;
- unit tests and benchmarks.

**Exit gate**

- identical input/config/seed produces identical output;
- masks remain binary and valid or are explicitly flagged;
- mild/moderate/severe ordering is demonstrated;
- reviewers can reconstruct every perturbation from a recipe;
- no severity decision uses pathology or performance.

**Estimated burden:** 3–5 days; CPU plus brief GPU alignment checks.  
**Manuscript contribution:** perturbation taxonomy figure and reliability-method
description.

### Phase 4 — Representation and compute pilot

**Objective:** verify correctness and measure resources on approximately 200
audit-approved images before full extraction.

**Work packages**

1. Reconfirm radiomics deterministic repeatability and schema.
2. Validate grayscale and binary-mask conversions.
3. Validate DINO token-to-mask alignment with synthetic and real examples.
4. Confirm output shapes for every predeclared block/pooling summary.
5. Confirm BiomedCLIP and EfficientNet preprocessing.
6. Benchmark batches, wall time, RAM, VRAM, and artifact size.
7. Test Parquet/embedding schema, chunking, restart, and checksum behavior.
8. Verify one encoder at a time and enforce the 6 GB ceiling.
9. Estimate full extraction time from measured throughput.

**Outputs**

- pilot feature/embedding artifacts;
- model and preprocessing provenance;
- alignment contact sheets;
- determinism report;
- compute/memory report;
- revised operational batch sizes only, without scientific hyperparameter
  changes.

**Exit gate**

- repeated extraction is numerically stable;
- all schemas and mappings are correct;
- peak VRAM remains below 6 GB;
- full run fits available storage and realistic wall time;
- no hidden layer or representation search has been introduced.

**Estimated burden:** 1–2 days including model download/cache.  
**Manuscript contribution:** implementation and compute table.

### Phase 5 — Full immutable feature extraction

**Objective:** create complete, reusable clean and perturbed feature artifacts.

**Work packages**

1. Extract radiomics for every valid image, ROI, and applicable perturbation.
2. Extract DINOv2 blocks and summaries.
3. Extract BiomedCLIP global and EfficientNet-B0 features.
4. Write artifacts incrementally with resumable, idempotent jobs.
5. Store float16 embeddings when validated; cast to float32 for statistics and
   model fitting.
6. Validate coverage, missingness, finite values, constants, and schema hashes.
7. Record extraction failures without silent retry changes.
8. Produce one clean/perturbed paired index used by every later analysis.

**Outputs**

- versioned radiomics Parquet files;
- versioned frozen embedding stores;
- extraction coverage and failure report;
- artifact provenance and hash registry;
- measured runtime/storage report.

**Exit gate**

- 100% expected coverage or a documented, prespecified failure disposition;
- every clean row has all applicable perturbed partners;
- no unresolved NaN, infinite, or constant-feature issue;
- every artifact is linked to input manifest, config, environment, and model
  hashes.

**Estimated burden:** 1–2 elapsed days, approximately 1–6 GPU hours and 4–20 CPU
hours.  
**Manuscript contribution:** feature inventory and reproducibility supplement.

### Phase 6 — Clean repeated nested benchmark

**Objective:** establish representation quality under clean grouped internal
testing before applying stress conditions.

**Work packages**

1. Run the common logistic probe on every primary representation.
2. Run prespecified secondary classifier and simple-fusion baselines.
3. Fit every transformation and hyperparameter inside the inner folds.
4. Use inverse-view-count weights and aggregate image logits by case.
5. Generate one clean out-of-fold case prediction per configuration and repeat.
6. Fit cross-fitted calibration and freeze the 95%-sensitivity threshold.
7. Report discrimination, calibration, selective risk, and subgroup results.
8. Separately label the official-fold repeat and regenerated-repeat estimates.
9. Run leakage and prediction-provenance audits before unblinding comparisons.

**Outputs**

- clean case-level OOF prediction registry;
- tuned-parameter and calibration registry;
- clean benchmark tables;
- calibration/risk–coverage plots;
- leakage audit.

**Exit gate**

- every prediction is traceable to one outer model and untouched case;
- identical reruns reproduce predictions within tolerance;
- no model is favored by a larger tuning budget;
- all primary representations have complete case-level outputs.

**Estimated burden:** 2–4 days; mostly CPU.  
**Manuscript contribution:** clean baseline table and representation comparison.

### Phase 7 — Perturbation reliability and mechanism analysis

**Objective:** quantify how fixed clean models fail when input or ROI changes.

**Work packages**

1. Apply clean-trained outer models, calibrators, and thresholds unchanged to
   perturbed outer-test features.
2. Compute feature/dimension stability and representation geometry.
3. Compute probability drift, flips, discrimination, calibration, and
   selective-risk change.
4. Estimate severity-response curves and perturbation-family signatures.
5. Test H1–H3 with paired case bootstrap and Holm correction.
6. Relate training-only stability to outer-test drift without using outer-test
   information for feature selection.
7. Analyze small-lesion, border-touching, and multi-image sensitivities.
8. Distinguish plausible perturbations from negative controls in every figure.

**Outputs**

- feature-stability atlas;
- paired prediction-drift registry;
- confirmatory contrast table;
- severity-response figures;
- stability-versus-prediction-failure analysis;
- failure-case panels.

**Exit gate**

- every confirmatory hypothesis has exactly one prespecified result;
- no claim depends on selecting a favorable layer, severity, or metric;
- results include calibration/selective behavior, not AUROC alone;
- negative controls behave plausibly or their failure is explained.

**Estimated burden:** 3–5 days; CPU/statistical.  
**Manuscript contribution:** primary results and central figures.

### Phase 8 — Device-held-out and shortcut analysis

**Objective:** determine whether source perturbation sensitivity and device
encoding anticipate acquisition-domain failure within BUS-BRA.

**Work packages**

1. Fit and evaluate GE Logiq 5 and GE Logiq 7 holdout pipelines.
2. Run the lower-powered Toshiba holdout and descriptive U-Systems analysis.
3. Fit device-decoding probes with grouped internal testing.
4. Quantify held-out AUROC/PR-AUC, Brier, calibration, thresholds, AUGRC, and
   coverage.
5. Test the H4 stability-to-device-failure association with a hierarchical or
   repeated-measures analysis that respects fold/device dependence.
6. Audit prevalence, lesion size, view count, and BI-RADS composition by device.
7. Avoid causal claims: device is a compound proxy for scanner and case-mix
   differences.

**Outputs**

- device-holdout prediction registry;
- device-decoding table;
- major-device forest plot;
- stability/device-degradation plot;
- confounding and composition appendix.

**Exit gate**

- Logiq 5 and 7 results have case-level confidence intervals;
- Toshiba is labeled secondary and U-Systems descriptive;
- calibration uses training devices only;
- claims do not equate device holdout with independent-centre validation;
- device/class imbalance is explicit.

**Estimated burden:** 2–4 days; mostly CPU after cached features.  
**Manuscript contribution:** domain-shift results and failure-mechanism analysis.

### Phase 9 — Statistical synthesis, manuscript, and reproducibility release

**Objective:** convert frozen evidence into a reviewer-auditable article and
release package.

**Work packages**

1. Freeze case-level prediction and result registries.
2. Run final bootstrap, multiplicity correction, sensitivity, and subgroup
   analyses from one versioned script.
3. Generate all tables and figures from machine-readable artifacts.
4. Draft the article under CLAIM 2024 and TRIPOD+AI reporting expectations.
5. Complete risk-of-bias, limitation, model-card, and data/code availability
   sections.
6. Create a clean reproducibility run on a fresh environment.
7. Release code, configs, split hashes, perturbation recipes, and permitted
   derived artifacts; do not redistribute raw data beyond its license.
8. Conduct an internal reviewer-style audit against the claims and protocol.

**Outputs**

- manuscript and supplement;
- final figures and tables;
- CLAIM 2024 and TRIPOD+AI checklists;
- environment/model/data cards;
- reproducibility instructions;
- claim-to-evidence map;
- archive-ready code release.

**Exit gate**

- every numerical claim traces to a frozen table;
- primary conclusions survive prespecified sensitivities;
- no cross-centre, physical-unit, causal, or deployment overclaim;
- a clean-machine reproduction passes;
- Paper 2's method and external-data contribution remain distinct.

**Estimated burden:** 2–4 weeks including writing and review.  
**Manuscript contribution:** final submission package.

---

## 12. Planned manuscript structure and assets

### Main manuscript

1. **Abstract:** reliability question, case-safe protocol, principal failure
   signature, device-held-out result, and bounded conclusion.
2. **Introduction:** why accuracy-only hybrid studies do not establish
   robustness; exact unresolved question; contribution statement.
3. **Materials and methods:** BUS-BRA, audit, splitting, representations,
   perturbations, probes, calibration, selective metrics, device analysis,
   statistics, compute.
4. **Results:** cohort/audit, clean benchmark, perturbation stability,
   prediction/calibration drift, device holdout, failure cases.
5. **Discussion:** mechanisms, implications for Paper 2, comparison with closest
   studies, limitations, and bounded practical meaning.
6. **Conclusion:** what was demonstrated inside BUS-BRA and what still requires
   sealed external confirmation.

### Main figures

1. cohort, manifest, split, and analysis flow;
2. two-branch radiomics/frozen-token pipeline;
3. perturbation taxonomy and representative severity examples;
4. representation stability heatmap by perturbation family;
5. probability/Brier severity-response curves;
6. calibration and risk–coverage shifts;
7. GE Logiq 5/7 held-out forest plot;
8. stability/device-decodability versus held-out degradation.

If the journal limits figures, Figures 2 and 3 can be combined and failure-case
panels moved to the supplement.

### Main tables

1. case-level cohort, device, view, label, and lesion-size summary;
2. representation, input, layer/pooling, dimensionality, parameters, and
   extraction cost;
3. clean case-level discrimination, calibration, and selective risk;
4. confirmatory perturbation contrasts and corrected inference;
5. held-out-device performance and calibration.

### Supplement

- data dictionary and anomaly registry;
- exact split balance and hashes;
- complete perturbation definitions;
- radiomics feature dictionary;
- all secondary classifiers and layers;
- sensitivity analyses;
- complete calibration and subgroup plots;
- package/model provenance;
- reporting checklists.

---

## 13. Reviewer-style risk register

| Risk | Damage if ignored | Required mitigation |
|---|---|---|
| “Radiomics plus deep features is incremental.” | Potentially fatal | Make failure signatures and stability-to-shift analysis primary; keep simple fusion descriptive and reserve the method for Paper 2 |
| One cohort and no external test | High | Say “grouped internal testing” and “device-held-out analysis”; keep external cohorts sealed; do not imply centre-level generalization |
| Supplied inner-fold leakage | Fatal | Prohibit all `valid_*` flags; publish new case-grouped split registry and executable leakage tests |
| Multi-image cases inflate sample size | Fatal | Total case weight one, case-grouped folds, case-level calibration/metrics/bootstrap, and aggregation sensitivity |
| Device prevalence/confounding | High | Report composition, calibration, PR-AUC, and confidence intervals; avoid causal scanner claims |
| Perturbations look arbitrary | High | Predeclare mechanisms/severities, label-blinded QC, severity metrics, negative controls, and no outcome-driven selection |
| Pixel spacing is missing | High for radiomics credibility | No millimetre claims/resampling; use native/pixel or lesion-relative geometry; exclude absolute shape from primary model |
| Feature spaces receive unequal tuning | Moderate–high | Common primary probe and identical tuning budget; separate sensitivity baselines |
| Multiple layers/metrics enable cherry-picking | High | Block 12 primary, named contrasts, Holm family, exploratory families separated, all registered results released |
| Calibration is unstable in small folds | Moderate | Cross-fitted case-level Platt calibration, bootstrap uncertainty, isotonic secondary only |
| Negative result appears uninteresting | Moderate | Publish benchmark, leakage finding, failure atlas, and equivalence/uncertainty honestly; avoid post-hoc method invention |
| Reproducibility breaks on PyRadiomics/weights | High | Isolated CPython 3.9 wheel, exact locks, model commit and file hashes, deterministic smoke tests |
| System RAM causes unstable extraction | Moderate | One encoder at a time, small batches/workers, chunked writes, resumable jobs, measured pilot |

---

## 14. Paper 1 / Paper 2 boundary

Paper 1 may identify stable/unstable representations and may show simple
concatenation or late averaging as benchmarks. It may not introduce or optimize
a reliability-weighted fusion objective.

Paper 2 will ask a different question: whether a source-only method that jointly
balances utility, perturbation reliability, redundancy, and pseudo-domain
variance improves frozen external diagnosis and selective safety. Paper 2 may
reuse Paper 1's:

- dataset manifest and case-grouped splits;
- preprocessing and perturbation engine;
- radiomics and frozen embeddings;
- evaluation, calibration, and bootstrap code;
- failure taxonomy and configuration infrastructure.

Paper 2 must not duplicate Paper 1's primary stability tables, present the same
benchmark as a new result, or use BrEaST/BUS-UCLM before its model and analysis
plan are frozen.

---

## 15. Schedule and critical path

| Phase | Working duration | Critical dependency |
|---|---:|---|
| 0. Environment and shell | 1–3 hours | Network/package/model access |
| 1. Data provenance and splits | 1–3 days | None after Phase 0 |
| 2. Protocol freeze | 1–2 days | Phase 1 cohort/split facts |
| 3. Perturbation engine/QC | 3–5 days | Phase 2 definitions |
| 4. Representation pilot | 1–2 days | Phase 3 transforms and masks |
| 5. Full extraction | 1–2 elapsed days | Phase 4 compute gate |
| 6. Clean benchmark | 2–4 days | Frozen features/splits |
| 7. Perturbation analysis | 3–5 days | Clean models and paired features |
| 8. Device analysis | 2–4 days | Frozen probes and features |
| 9. Manuscript/release | 2–4 weeks | Frozen results |

The likely elapsed programme is six to ten focused weeks for one researcher.
The technical compute is modest; protocol discipline, audit, statistical
analysis, and writing dominate the schedule.

---

## 16. Paper-level stop/go and definition of done

### Stop or redesign if

- case identities cannot support leakage-free grouping;
- pathology conflicts remain unresolved within cases;
- perturbations cannot be made deterministic or plausible;
- token-to-mask mapping cannot be validated;
- DINOv2 batch 8 or BiomedCLIP batch 4 exceeds the 6 GiB Phase 0 ceiling, or a Phase 4 baseline cannot meet it after a documented batch backoff;
- radiomics cannot be reproduced in the pinned sidecar;
- primary results require unregistered exclusions or severity changes.

### Continue with a bounded null-result paper if

- representation differences are small but equivalence bounds and confidence
  intervals are informative;
- clean AUROC rankings differ from calibration/selective rankings;
- the supplied validation leakage materially changes reported conclusions;
- device-held-out uncertainty is wide but demonstrates why small-domain claims
  must be cautious.

### The paper is complete only when

- all 1,064 cases are accounted for;
- every outer/inner split is case-safe and hashed;
- all primary representation and perturbation artifacts are immutable;
- H1–H3 have complete corrected inference;
- GE Logiq 5 and 7 holdouts have case-level uncertainty;
- calibration and selective risk accompany discrimination;
- code rebuilds both environments and reproduces headline tables;
- all claims remain BUS-BRA-internal;
- the external cohorts remain unopened.

---

## 17. Phase 1 completion record

Phase 1 was completed on 18 July 2026 without extracting radiomics, model
embeddings, classifier outputs, or external datasets. The immutable raw-file
inventory, canonical manifests, anomaly decisions, duplicate audit, supplied
`valid_*` leakage evidence, and case-grouped nested split tests are durable.

The registered seed-1701 candidate failed its malignancy-balance gate and remains
preserved in v1. Protocol amendment 0.2.1 applied a performance-blinded ascending
seed search starting at 1703; seed 1703 was the first evaluated seed and passed.
The official allocation, seed 1702, grouping, stratification, thresholds, and
inner-split policy were unchanged. The v2 registry is frozen and is the only
Phase 1 split package eligible for Phase 2.

The authoritative handoff is `artifacts/qa/data_quality_report_v2.md`, with exact
content hashes in `artifacts/provenance/phase1_artifact_hashes_v2.csv`. The sole
unresolved issue is the nonblocking license-metadata wording difference. Phase 2
was subsequently completed under the accepted v2 binding.

### Phase 2 completion record

Phase 2 was frozen at `2026-07-18T09:42:17Z`, before diagnostic feature
extraction or modelling. The structured SAP fixes all H1-H5 estimands, one Holm
family for H1-H3, 2,000 paired case bootstraps, classifier grids and tie-breaks,
calibration and source-threshold rules, ICC(A,1), selective-risk integration,
decision-curve thresholds, subgroup minimums, perturbation QC boundaries,
coverage gates, and extraction-failure handling. Nine typed result schemas were
created without result values.

The authoritative artifacts are `protocol/statistical_analysis_plan_v1.yaml`,
`protocol/estimand_registry_v1.csv`, `protocol/paper1_protocol_v1.md`, and
`protocol/phase2_artifact_hashes_v1.csv`. No unresolved analysis choice remains.
Phase 3 may implement perturbations and label-blinded QC only; feature extraction
and diagnostic modelling are still outside the authorized boundary.

---

## 18. Reporting and standards anchors

The manuscript and supplement will use:

- BUS-BRA dataset record and license:
  [Zenodo 8231412](https://doi.org/10.5281/zenodo.8231412);
- BUS-BRA dataset paper:
  [DOI 10.1002/mp.16812](https://doi.org/10.1002/mp.16812);
- DINOv2 canonical paper and peer-reviewed version:
  [Oquab et al., 2023 preprint](https://arxiv.org/abs/2304.07193) and
  [TMLR 2024](https://openreview.net/forum?id=a68SUt6zFt);
- BiomedCLIP public model card and scholarly attribution:
  [microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224](https://huggingface.co/microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224) and
  [DOI 10.1056/AIoa2400640](https://doi.org/10.1056/AIoa2400640);
- PyRadiomics 3.1 documentation and software paper:
  [pyradiomics.readthedocs.io](https://pyradiomics.readthedocs.io/en/v3.1.0/) and
  [van Griethuysen et al., DOI 10.1158/0008-5472.CAN-17-0339](https://doi.org/10.1158/0008-5472.CAN-17-0339);
- IBSI radiomics standardization:
  [Zwanenburg et al., Radiology 2020, DOI
  10.1148/radiol.2020191145](https://doi.org/10.1148/radiol.2020191145);
- CLAIM 2024:
  [Tejani et al., DOI 10.1148/ryai.240300](https://doi.org/10.1148/ryai.240300);
- TRIPOD+AI:
  [Collins et al., BMJ 2024, DOI
  10.1136/bmj-2023-078378](https://doi.org/10.1136/bmj-2023-078378).

These standards guide reporting and reproducibility; following a checklist does
not substitute for external clinical validation.


