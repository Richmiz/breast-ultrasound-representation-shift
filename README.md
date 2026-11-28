# Breast Ultrasound Representation Robustness

Code and results for **Robustness Evaluation of Radiomics and Frozen Vision Transformer Representations under Acquisition Shift in Breast Ultrasound**. The study compared radiomics, lesion-local frozen DINOv2, and global frozen DINOv2 in 1,064 BUS-BRA cases (1,875 images). It evaluated clean performance, synthetic perturbation sensitivity, and within-cohort device holdout.

## Rebuild the reported outputs

Use Python 3.11. From the release directory, install the report and notebook dependencies in a Python environment and run:

```shell
python -m pip install -r environment/report-requirements.txt
python scripts/verify_release.py
python scripts/regenerate_outputs.py
```

Or open [the walkthrough notebook](notebooks/01_reproduce_paper1.ipynb) using the same environment. This route runs on CPU. It verifies the release checksums and the nested case registry, then rebuilds CSV versions of main Tables 1–4, supplementary device results, and Figures 2, 4 and 5 from the included aggregate estimates. The output goes to `reproduced/`. The original Figure 1 workflow diagram and Figure 3 patch-grid figure are supplied in [results/figures](results/figures/). Figure 3 used case-level diagnostics that are outside this archive. Rebuilding the reports uses saved estimates and intervals.

## Verify your BUS-BRA download

Download and unpack BUS-BRA version 1.0 from [the public Zenodo record](https://doi.org/10.5281/zenodo.8231412). Keep it outside the release directory. The extracted directory should contain `bus_data.csv`, `5-fold-cv.csv`, `Images/`, and `Masks/`. Then check the metadata, official folds, and expected image–mask filenames:

```shell
python scripts/verify_release.py --busbra /path/to/extracted/BUSBRA
```

The official archive is `BUSBRA.zip` (MD5 `1f8b2be6476d58fc97bfb5e5a1ea9bab`). Cite the dataset paper when using it: Gómez-Flores W, Gregorio-Calas MJ, Pereira WCA. *BUS-BRA: A breast ultrasound dataset for assessing computer-aided diagnosis systems*. Medical Physics. 2024;51:3110–3123. [DOI](https://doi.org/10.1002/mp.16812). The dataset is distributed by its owners under CC BY 4.0.

The study used the [pinned facebook/dinov2-small snapshot](https://huggingface.co/facebook/dinov2-small/tree/ed25f3a31f01632728cabb09d1542f84ab7b0056). The weights are obtained from the model provider.

## Archive contents

| Path | Contents |
| --- | --- |
| `configs/`, `protocol/` | Historical study settings, frozen analysis plan, hypotheses and perturbation recipes |
| `splits/` | Frozen outer and inner case registry. It uses public BUS-BRA case IDs and public label and device fields. |
| `src/` | Original Paper 1 data, extraction, probe, calibration and analysis implementation |
| `scripts/` | Runnable report utilities and historical research entry points |
| `environment/` | Report dependencies and historical modelling and radiomics locks |
| `results/` | Aggregate source tables and manuscript figures |

Raw images, masks, feature stores, model weights, and case-level predictions are excluded. See [the reproduction notes](REPRODUCIBILITY.md) for the inputs required by the historical scripts.

Code in this archive is released under the MIT License and derived aggregate tables/figures under CC BY 4.0 (see [LICENSE](LICENSE)). The BUS-BRA and model licences apply to their respective upstream resources.
