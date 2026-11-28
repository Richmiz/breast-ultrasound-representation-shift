# Phase 5 pre-extraction operational clarification v1

Recorded on 18 July 2026 before full feature extraction and before any
diagnostic model training, prediction, or performance analysis.

The frozen perturbation registry names the supporting radiomics condition
`radiomics_normalization_fixed_documented_normalization`, but the frozen YAML
does not repeat its PyRadiomics keyword values. Phase 5 implements the condition
through PyRadiomics 3.1.0's documented native normalization with:

- `normalize: true`;
- `normalizeScale: 1`;
- `removeOutliers: null`;
- the otherwise unchanged primary bin width 8, force-2D, Original-image, and
  feature-family settings.

The executable recipe is
`configs/radiomics_normalization_sensitivity.yaml`. This clarification uses no
pathology labels, model outputs, feature values, or diagnostic results. It does
not alter any confirmatory representation or H1-H5 condition. The primary
radiomics configuration remains normalization off with bin width 8.

The clean primary bin-width-8 extraction is preserved as `clean_reference`.
The registered `radiomics_bin_width_8` row is also materialized as an explicit
reference-condition alias so that every frozen registry row has an extraction
record. Radiomics-only conditions do not apply to frozen neural encoders.
