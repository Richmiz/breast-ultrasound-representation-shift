# Phase 6 pre-fit operational clarification v1

Recorded on 20 July 2026 before any Phase 6 diagnostic model was fit or any
clean benchmark result was inspected.

The Phase 2 statistical analysis plan already freezes the representations,
classifier grids, fold-contained preprocessing, calibration, threshold, and
metric definitions. This document resolves only the finite execution matrix
needed to implement the Phase 6 work package without outcome-driven expansion.

1. The common L2-logistic probe is run with the same five-value `C` grid on all
   15 frozen individual clean representations. The registered radiomics–DINO
   concatenation and unweighted probability average are also run.
2. Linear SVM, RBF SVM, random forest, and XGBoost sensitivities are run
   symmetrically on the three confirmatory representations only: primary
   radiomics, block-12 lesion-local DINOv2-S, and block-12 global DINOv2-S.
   They are not used to select a representation.
3. The supporting PCA analysis is limited to the two confirmatory DINO
   embeddings, because its role is to test whether the unprojected
   high-dimensional embedding axes drive the result. PCA retains the minimum
   number of components reaching 95% variance inside each inner-training fold.
4. Isotonic calibration is a sensitivity analysis for the same three
   confirmatory L2-logistic pipelines and is omitted for a partition if the
   frozen sample-size gate fails.
5. Random forest and XGBoost candidate selection uses the same pooled
   inner-OOF case Brier-after-Platt rule used for the other secondary probes.
   Equal candidate grids are used for every confirmatory representation.
6. Preprocessing statistics are fit on case-mean features from training cases
   only. Diagnostic probes are fit to all training images with
   inverse-view-count weights, so every case contributes total weight one.
7. The primary concatenation pipeline fits its radiomics and DINO
   preprocessing branches independently inside each inner fold before
   concatenation. The late-average pipeline averages the two already calibrated
   component probabilities without learning a fusion weight.
8. Phase 6 reads only rows whose condition and condition-instance identifiers
   are both `clean_reference`. Stability-filtered radiomics requires
   perturbation-derived training information and therefore remains assigned to
   Phase 7; it is not approximated using clean outcomes.
9. Model bundles required to apply fixed clean pipelines in Phase 7 are
   persisted for the primary logistic, PCA, concatenation, and probability
   average configurations. Secondary-classifier sensitivity models remain
   reproducible from the frozen split, selected parameters, and exact source
   hashes but are not retained as large deployment bundles.
10. Subgroup cut points are fixed without model outcomes. Relative lesion area
    uses cohort-wide quartiles. Image dimension uses decoded long-edge bands
    `≤512`, `513–1024`, and `≥1025` pixels. The registered minimum of 40 total
    cases and 10 cases per class is enforced.

This clarification does not alter a confirmatory estimand, hypothesis,
perturbation, classifier grid, calibration rule, threshold rule, or split. The
sealed external datasets remain unopened.
