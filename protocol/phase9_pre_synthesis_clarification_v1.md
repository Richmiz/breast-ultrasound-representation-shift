# Phase 9 pre-synthesis clarification

This clarification was written before generating Phase 9 synthesis artifacts.
It does not alter the frozen H1-H5 estimands or Phase 6-8 results.

## Frozen inputs

- Phase 7 index: `1a4bed89f552781d966db7282f3d58cae37453345dcaf4821e9a8355da7aac54`.
- Phase 8 index: `754bdf264b50e6c0bcfbeeca7569001fde0e34f41b3821a5032b8a13781ba200`.
- H1-H3 decisions are copied from the frozen Phase 7 confirmatory table.
- H4-H5 remain supporting and cannot receive post hoc p-values or binary success labels.
- No model is refit and no prediction is regenerated in Phase 9.
- BrEaST, BUS-UCLM, and every other external cohort remain sealed.

## Synthesis rules

1. Every numerical manuscript claim must identify one machine-readable source,
   row filter, value, uncertainty field, and interpretation boundary.
2. H1-H3 retain their one Holm family and finite-bootstrap p-value floor.
3. H4 is reported as an uncertain descriptive association, not as supported.
4. H5 is reported as a four-component degradation vector. It is not reduced to
   a favorable endpoint or a new binary test.
5. Sensitivity and subgroup results cannot reverse a confirmatory decision.
6. Device holdouts are called BUS-BRA-internal device-held-out testing, never
   independent-centre or external validation.
7. Pixel spacing is absent; no physical-unit interpretation is allowed.
8. Device is a compound scanner and case-mix proxy; causal scanner language is
   prohibited.
9. The manuscript is a reliability benchmark, not a deployment or clinical
   safety claim.
10. A deterministic isolated-process reproduction is required locally. A true
    fresh-machine reproduction remains a separate release gate and must not be
    claimed until executed on another environment.

## Reporting standards

The reporting matrix follows the topic structure of CLAIM 2024 and TRIPOD+AI.
It records `reported`, `not_applicable`, or `action_required` and points to a
manuscript or supplement section. It is an implementation aid, not a score.

