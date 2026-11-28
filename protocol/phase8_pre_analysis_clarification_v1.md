# Phase 8 pre-analysis clarification

Frozen before any Phase 8 device-holdout or device-decoding result was
computed.

1. Phase 8 remains BUS-BRA-internal. BrEaST, BUS-UCLM, and every other
   external cohort remain sealed.
2. The malignancy analysis uses the same 15 individual representations and
   common L2-logistic probe as the Phase 7 fixed-pipeline atlas. No fusion,
   classifier sensitivity, layer selection, or outcome-driven representation
   selection enters H4 or H5.
3. Each of the four exact Phase 1 device strings defines one outer holdout.
   GE Logiq 5 and GE Logiq 7 are primary supporting analyses, Toshiba Aplio
   300 is secondary and low-powered, and U-Systems is descriptive only.
4. For each representation and held-out device, all cases from that device
   are untouched outer-test cases. The remaining devices form the training
   population. Three inner folds are generated once from training cases,
   grouped by `split_group_id` and stratified jointly by pathology and source
   device. Device-specific seeds 8101-8104 are fixed in the Phase 8 config.
5. Fold-contained preprocessing, the five-value L2 penalty grid, inverse-view
   image weights, case-logit aggregation, Platt calibration, and the
   95%-sensitivity source threshold follow the frozen Phase 6 policy.
   Selection, calibration, and threshold fitting use training devices only.
6. H4 source drift is genuinely training-only relative to each device
   holdout. For the selected candidate, inner-OOF clean and perturbed
   predictions are retained on source-device cases. The three registered H1
   image logits are averaged before view aggregation. H1 and H2 absolute
   probability drift are then averaged with equal condition weight.
7. H4 transport failure is mean excess Brier score over the GE Logiq 5 and GE
   Logiq 7 holdouts. The primary supporting association is Spearman
   correlation across all 15 prespecified representations. A 2,000-draw
   representation bootstrap gives a descriptive percentile interval; there is
   no p-value and no binary success declaration.
8. H5 uses the frozen Phase 6 three-repeat grouped-internal mean as reference.
   The degradation vector is reported side by side as held-out minus internal
   Brier, change in absolute calibration-slope deviation from one, held-out
   minus internal AUGRC, and internal minus held-out ROC AUC. H5 is not reduced
   to a favorable single metric and has no binary success declaration.
9. GE Logiq 5, GE Logiq 7, and Toshiba receive 2,000 pathology-stratified
   case-bootstrap draws. U-Systems receives point estimates and counts only
   because 14 cases cannot support stable interval claims.
10. Device decodability uses a class-balanced multinomial L2-logistic probe on
    the frozen three-repeat grouped outer/inner split registry. The L2 penalty
    is selected by inner-OOF balanced accuracy, and image logits are averaged
    by case. Device labels never enter a malignancy predictor.
11. Device composition is audited using prevalence, lesion-area fraction,
    view count, BI-RADS, and border-touching summaries. Device is treated as a
    compound scanner and case-mix proxy; no causal scanner claim is allowed.
12. Phase 8 may authorize Phase 9 synthesis only after all 60
    representation-device jobs are complete, both GE holdouts have case-level
    intervals, device roles are preserved, external quarantine passes, and the
    frozen package verifies.
