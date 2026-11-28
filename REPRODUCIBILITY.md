# Reproduction notes

## Portable report workflow

Run `scripts/verify_release.py` before rebuilding or inspecting the outputs. It verifies SHA-256 checksums, 1,064 cases, three outer repetitions of five folds, three inner folds per outer training set, unique outer-test assignment within each repetition, and disjoint split groups within each partition. With `--busbra`, it also compares the public labels, device fields and official fold assignments with the frozen split registry. This check reads CSV metadata and file names.

`scripts/regenerate_outputs.py` formats the frozen aggregates for the four main tables and the supplementary Toshiba/U-Systems table. It replots Figures 2, 4 and 5 from the archived data. The archived manuscript figures remain in `results/figures/`. Rendered image bytes may vary by font and platform. Figure 3 contains case-level plotted points and is distributed as the manuscript image. The accompanying patch-grid group summaries and association estimate are included as CSVs.

The clean table uses the three-repeat mean global DINOv2 AUGRC (`0.1063` to four decimals). The confirmatory hypothesis table uses the frozen bootstrap and Holm adjustments. The separate randomisation sensitivity file includes an equal-AUROC test for H3 and has a different null from the margin test. U-Systems is descriptive. Blank intervals in the smaller-device table denote unavailable intervals.

## Historical modelling workflow

The original phase scripts and source are supplied for methodological inspection. They target the frozen research workspace layout and verify provenance hashes across upstream stages. Running them requires the original intermediate manifests, feature stores, prediction/model registries and artifact receipts, or a separate documented rebuild of those inputs. The release deliberately includes the final `paper1_outer_inner_v2.parquet` rather than the superseded split.

| Historical entry point | Stage and inputs |
| --- | --- |
| `scripts/run_phase3.py` | Perturbation QC. Requires the frozen Phase 2 inputs and BUS-BRA masks/images. |
| `scripts/run_phase5.py` | Feature extraction and freezing. Requires Phase 4 receipts, dataset manifest, perturbation registry, and locally cached pinned weights. |
| `scripts/run_phase6.py` | Repeated nested clean benchmark. Requires the frozen feature stores and split registry. |
| `scripts/run_phase7.py` | Fixed-pipeline perturbation evaluation. Requires the frozen features and clean fitted-model registry. |
| `scripts/run_phase8.py` | Device holdout and transport. Requires upstream frozen feature and prediction artifacts. |
| `scripts/run_phase9.py`, `scripts/run_manuscript_revision_analyses.py` | Synthesis and supporting analyses. Require the original case-level artifacts. |

The main historical environment used Python 3.11 and PyTorch 2.7.1 CUDA 12.8, and the radiomics sidecar used Python 3.9 and PyRadiomics 3.1.0. The two archived environment locks describe those environments. The portable reporting workflow uses only `environment/report-requirements.txt`. It does not start feature extraction or model fitting.
