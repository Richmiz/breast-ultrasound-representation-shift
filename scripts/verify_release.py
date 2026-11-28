"""Check release integrity, nested case splits, and an optional BUS-BRA download."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REPEATS = {"r1_official", "r2_seed1703", "r3_seed1702"}


def check(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def verify_hashes() -> int:
    entries = (ROOT / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    for entry in entries:
        expected, name = entry.split("  ", 1)
        path = (ROOT / name).resolve()
        check(path.is_relative_to(ROOT) and path.is_file(), f"Missing release file: {name}")
        with path.open("rb") as handle:
            observed = hashlib.file_digest(handle, "sha256").hexdigest()
        check(observed == expected, f"Checksum mismatch: {name}")
    return len(entries)


def verify_splits() -> tuple[pd.DataFrame, pd.DataFrame]:
    frame = pd.read_parquet(ROOT / "splits" / "paper1_outer_inner_v2.parquet")
    check(set(frame["repeat_id"]) == REPEATS, "Unexpected repeat IDs.")
    check(set(frame["partition_scope"]) == {"outer", "inner"}, "Unexpected split scope.")
    check(
        frame["phase2_eligible"].all() and not frame["official_audit_only"].any(),
        "The registry contains ineligible split rows.",
    )
    check(not frame.duplicated(["partition_id", "case_id"]).any(), "Duplicate case in a partition.")
    cases = frame[["case_id", "split_group_id", "pathology", "device"]].drop_duplicates()
    check(len(cases) == cases["case_id"].nunique() == 1064, "Inconsistent case metadata.")
    check(
        cases["pathology"].value_counts().to_dict() == {"benign": 722, "malignant": 342},
        "Unexpected case-level pathology counts.",
    )
    outer = frame.loc[frame["partition_scope"].eq("outer")]
    inner = frame.loc[frame["partition_scope"].eq("inner")]
    all_cases = set(cases["case_id"])
    check(outer["partition_id"].nunique() == 15, "Expected 15 outer partitions.")
    check(inner["partition_id"].nunique() == 45, "Expected 45 inner partitions.")
    for partition_id, part in outer.groupby("partition_id"):
        check(set(part["case_id"]) == all_cases, f"Outer case coverage differs: {partition_id}")
        check(set(part["role"]) == {"train", "test"}, f"Unexpected outer roles: {partition_id}")
        check(
            part.groupby("split_group_id")["role"].nunique().max() == 1,
            f"Split group crosses outer roles: {partition_id}",
        )
        outer_train = set(part.loc[part["role"].eq("train"), "case_id"])
        children = inner.loc[inner["parent_partition_id"].eq(partition_id)]
        check(children["partition_id"].nunique() == 3, f"Expected 3 inner folds: {partition_id}")
        for inner_id, fold in children.groupby("partition_id"):
            check(set(fold["case_id"]) == outer_train, f"Inner eligibility differs: {inner_id}")
            check(
                set(fold["role"]) == {"train", "validation"}, f"Unexpected inner roles: {inner_id}"
            )
            check(
                fold.groupby("split_group_id")["role"].nunique().max() == 1,
                f"Split group crosses inner roles: {inner_id}",
            )
        validation = children.loc[children["role"].eq("validation"), "case_id"]
        check(
            len(validation) == len(outer_train) and set(validation) == outer_train,
            f"Expected each case to validate once: {partition_id}",
        )
    outer_tests = outer.loc[outer["role"].eq("test")]
    for repeat_id, repeat in outer_tests.groupby("repeat_id"):
        check(
            repeat["partition_id"].nunique() == 5
            and len(repeat) == len(all_cases)
            and set(repeat["case_id"]) == all_cases,
            f"Test coverage differs: {repeat_id}",
        )
    return cases, outer_tests


def verify_busbra(dataset_root: Path, cases: pd.DataFrame, outer_tests: pd.DataFrame) -> int:
    meta = pd.read_csv(dataset_root / "bus_data.csv", usecols=["ID", "Case", "Pathology", "Device"])
    official = pd.read_csv(dataset_root / "5-fold-cv.csv", usecols=["ID", "Pathology", "kFold"])
    check(
        len(meta) == len(official) == 1875 and set(meta["ID"]) == set(official["ID"]),
        "Unexpected BUS-BRA image IDs.",
    )
    joined = meta.merge(official, on="ID", validate="one_to_one", suffixes=("_meta", "_fold"))
    check(joined["Pathology_meta"].equals(joined["Pathology_fold"]), "Pathology labels differ.")
    public_cases = (
        meta[["Case", "Pathology", "Device"]]
        .drop_duplicates()
        .rename(columns={"Case": "case_id", "Pathology": "pathology", "Device": "device"})
    )
    frozen_cases = cases[["case_id", "pathology", "device"]]
    check(
        len(public_cases.merge(frozen_cases, validate="one_to_one"))
        == len(public_cases)
        == len(cases),
        "Public case metadata do not match the split registry.",
    )
    public_fold = (
        joined[["Case", "kFold"]]
        .drop_duplicates()
        .rename(columns={"Case": "case_id", "kFold": "outer_fold"})
    )
    frozen_fold = outer_tests.loc[
        outer_tests["repeat_id"].eq("r1_official"), ["case_id", "outer_fold"]
    ]
    check(
        len(public_fold.merge(frozen_fold, validate="one_to_one")) == 1064,
        "Official outer case assignments differ from the public release.",
    )
    expected_images = {f"{name}.png" for name in meta["ID"]}
    expected_masks = {f"mask_{name.removeprefix('bus_')}.png" for name in meta["ID"]}
    for folder, expected in (("Images", expected_images), ("Masks", expected_masks)):
        names = {path.name for path in (dataset_root / folder).glob("*.png") if path.is_file()}
        check(names == expected, f"Missing or unexpected PNG names in {folder}.")
    return len(meta)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--busbra", type=Path, help="Extracted BUS-BRA directory containing bus_data.csv."
    )
    args = parser.parse_args()
    print(f"Release integrity: {verify_hashes()} files verified.")
    cases, outer_tests = verify_splits()
    print("Split registry: 1,064 cases; 3 repeats; 15 outer and 45 inner partitions.")
    print("One outer test per case in each repeat; no split-group overlap.")
    if args.busbra is not None:
        print(
            f"BUS-BRA layout: {verify_busbra(args.busbra, cases, outer_tests):,} matched image/mask pairs; official folds verified."
        )


if __name__ == "__main__":
    main()
