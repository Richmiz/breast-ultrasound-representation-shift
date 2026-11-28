# Phase 7 pre-analysis operational clarification v1

Recorded on 20 July 2026 after the exact Phase 6 source snapshot was verified
and before any Phase 7 prediction drift, stability estimate, or hypothesis test
was computed.

The Phase 2 statistical analysis plan and estimand registry remain
authoritative. This note resolves implementation details that are required to
execute Phase 7 without inspecting perturbed outcomes.

1. The fixed-pipeline prediction atlas includes the same 15 individual
   representations that received the common L2-logistic probe in Phase 6. Only
   their saved outer-partition preprocessing, estimator, Platt calibrator, and
   source threshold are used. PCA, secondary classifiers, isotonic calibration,
   and fusion are supporting Phase 6 analyses and are not allowed to expand the
   Phase 7 confirmatory family.
2. Every non-clean condition found in the frozen Phase 5 store for a
   representation is evaluated. Plausible perturbations, preprocessing
   sensitivities, and negative controls are tagged before result inspection and
   are never pooled across those roles.
3. For each stochastic condition, individual replicate predictions are kept as
   supporting rows. The analysis row is identified by replicate zero and is
   formed by averaging the three image logits for the same image before
   averaging views by case and applying the frozen calibrator. Deterministic
   conditions use replicate one. Metrics and H1 use only the analysis row.
4. H1, H2, and H3 use exactly the representations, directions, and null
   boundaries in `protocol/estimand_registry_v1.csv`. In particular, H3 is
   lesion-local minus global DINOv2-S AUROC with a noninferiority boundary of
   -0.02; it is not a radiomics comparison.
5. The same stratified case resample is applied to both representations and all
   three repeats. Each bootstrap draw recomputes the repeat-level effect and
   then takes the arithmetic mean. Outer folds are never treated as independent
   replicates. The three one-sided p-values form exactly one Holm family.
6. Feature stability is estimated on outer-training cases only. Clean and
   perturbed image features are first reduced according to the registered
   stochastic rule, then averaged by case. Feature-level CCC, Spearman,
   ICC(A,1), and standardized drift are descriptive point estimates. The
   registered 2,000-draw case bootstrap is applied to representation-level ICC
   summaries and the confirmatory estimands, not to every high-dimensional
   feature row.
7. The training-only stability-filtered radiomics baseline requires both H1 and
   H2 pairwise CCC values to be at least 0.75 and ICC(A,1) across clean, H1, and
   H2 to be at least 0.75. Fewer than five retained features makes the baseline
   non-estimable. Inner-OOF calibration refits both preprocessing and the
   stability filter inside each inner-training fold. The L2 penalty parameter is
   the already selected Phase 6 outer-partition value, so the supporting
   baseline cannot receive a larger outcome-driven search.
8. Small-lesion, border-touching, and multi-image analyses are limited to H1
   and H2 probability drift. Registered minimum counts are enforced. These
   analyses are descriptive and cannot change confirmatory success.
9. Coverage gates are applied before confirmatory inference. A failed gate
   stops only the affected estimand and is reported without relaxing a
   perturbation, threshold, or case rule.
10. BUS-BRA is the only dataset in scope. BrEaST and BUS-UCLM remain sealed.

This clarification changes no hypothesis, representation, perturbation
severity, statistical boundary, multiplicity family, or external-data rule.
