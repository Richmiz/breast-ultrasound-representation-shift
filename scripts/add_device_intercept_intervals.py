"""Add post-review calibration-intercept intervals to the expanded device table."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from bus_feature_reliability.phase6_metrics import calibration_intercept_slope


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "artifacts" / "results" / "manuscript_revision" / "tables"


def seed(material: str) -> int:
    return int(hashlib.sha256(material.encode("utf-8")).hexdigest()[:8], 16)


def stratified_sample(
    rng: np.random.Generator, case_ids: np.ndarray, labels: np.ndarray
) -> np.ndarray:
    return np.concatenate(
        [
            rng.choice(case_ids[labels == value], size=int(np.sum(labels == value)), replace=True)
            for value in (0, 1)
        ]
    )


def main() -> int:
    table_path = OUTPUT / "device_transport_expanded_v1.csv"
    table = pd.read_csv(table_path)
    predictions = pd.read_parquet(
        ROOT / "artifacts" / "results" / "phase8" / "device_holdout_predictions_v1.parquet"
    )
    for row_index in table.index[table["metric_id"].eq("calibration_intercept")]:
        row = table.loc[row_index]
        held = predictions.loc[
            predictions["representation_id"].eq(row["representation_id"])
            & predictions["held_out_device"].eq(row["held_out_device"])
            & predictions["valid_case"]
        ].copy()
        case_ids = held["case_id"].to_numpy(dtype=np.int32)
        labels = held["pathology_true"].eq("malignant").to_numpy(dtype=np.int8)
        indexed = held.set_index("case_id")
        rng = np.random.default_rng(
            seed(f"review|device_intercept|{row['representation_id']}|{row['held_out_device']}")
        )
        draws = np.empty(2000, dtype=np.float64)
        degradation = np.empty(2000, dtype=np.float64)
        for bootstrap_id in range(len(draws)):
            sampled = indexed.loc[stratified_sample(rng, case_ids, labels)]
            y = sampled["pathology_true"].eq("malignant").to_numpy(dtype=np.int8)
            p = sampled["calibrated_probability"].to_numpy(dtype=np.float64)
            intercept, _ = calibration_intercept_slope(y, p)
            draws[bootstrap_id] = intercept
            degradation[bootstrap_id] = abs(intercept) - abs(float(row["internal_estimate"]))
        table.at[row_index, "held_out_ci_low"] = float(np.nanpercentile(draws, 2.5))
        table.at[row_index, "held_out_ci_high"] = float(np.nanpercentile(draws, 97.5))
        table.at[row_index, "ci_low"] = float(np.nanpercentile(degradation, 2.5))
        table.at[row_index, "ci_high"] = float(np.nanpercentile(degradation, 97.5))
    table.to_csv(table_path, index=False, lineterminator="\n")
    print(table.loc[table["metric_id"].eq("calibration_intercept")].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
