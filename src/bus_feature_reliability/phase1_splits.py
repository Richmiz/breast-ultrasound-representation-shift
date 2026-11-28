"""Case-grouped outer and inner split construction for Phase 1."""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from bus_feature_reliability.phase1 import ARTIFACT_VERSION, SCHEMA_VERSION


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def device_family(device: str) -> str:
    """Collapse exact BUS-BRA device strings to registered family names."""

    if device.startswith("GE Logiq 5"):
        return "GE Logiq 5"
    if device.startswith("GE Logiq 7"):
        return "GE Logiq 7"
    if device.startswith("Toshiba Aplio 300"):
        return "Toshiba Aplio 300"
    if device.startswith("U-Systems"):
        return "U-Systems"
    return device


def case_frame_for_splitting(cases: pd.DataFrame) -> pd.DataFrame:
    """Return the exact one-row-per-case split input."""

    if not cases["pathology_consistent"].all():
        raise ValueError("Cannot split cases with inconsistent pathology.")
    if not cases["device_consistent"].all():
        raise ValueError("Cannot split cases with inconsistent device.")
    if not cases["official_outer_fold_consistent"].all():
        raise ValueError("Cannot reproduce an official fold that separates a case.")
    result = cases[
        [
            "case_id",
            "split_group_id",
            "pathology",
            "device",
            "official_outer_fold",
        ]
    ].copy()
    result["case_id"] = result["case_id"].astype(int)
    result["official_outer_fold"] = result["official_outer_fold"].astype(int)
    result["device_family"] = result["device"].map(device_family)
    result["joint_stratum"] = result["pathology"] + "|" + result["device"]
    return result.sort_values("case_id").reset_index(drop=True)


def sgkf_assignments(
    frame: pd.DataFrame,
    *,
    n_splits: int,
    seed: int,
) -> np.ndarray:
    """Apply the exact registered StratifiedGroupKFold constructor."""

    splitter = StratifiedGroupKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=seed,
    )
    assignments = np.zeros(len(frame), dtype=np.int16)
    for fold, (_, held_out) in enumerate(
        splitter.split(
            X=np.zeros((len(frame), 1), dtype=np.uint8),
            y=frame["joint_stratum"],
            groups=frame["split_group_id"],
        ),
        start=1,
    ):
        assignments[held_out] = fold
    if bool((assignments == 0).any()):
        raise AssertionError("StratifiedGroupKFold left cases unassigned.")
    return assignments


def assignment_sha256(frame: pd.DataFrame, assignments: np.ndarray) -> str:
    lines = [
        f"{int(case_id)}|{int(fold)}"
        for case_id, fold in sorted(
            zip(frame["case_id"], assignments, strict=True),
            key=lambda pair: int(pair[0]),
        )
    ]
    return _sha256_bytes(("\n".join(lines) + "\n").encode("ascii"))


def evaluate_outer_balance(
    frame: pd.DataFrame,
    assignments: np.ndarray,
    config: dict[str, Any],
    *,
    gate_applies: bool,
) -> tuple[pd.DataFrame, bool]:
    """Evaluate every registered regenerated-fold balance threshold."""

    policy = config["split_policy"]["regenerated_fold_balance_gate"]
    n_splits = int(config["split_policy"]["regenerated_outer_n_splits"])
    ideal_count = len(frame) / n_splits
    cohort_malignant = float(frame["pathology"].eq("malignant").mean())
    cohort_ge5 = float(frame["device_family"].eq("GE Logiq 5").mean())
    cohort_ge7 = float(frame["device_family"].eq("GE Logiq 7").mean())
    rare_devices = sorted(
        set(frame["device_family"]) - {"GE Logiq 5", "GE Logiq 7"}
    )
    rows: list[dict[str, Any]] = []
    for fold in range(1, n_splits + 1):
        held_out = frame.loc[assignments == fold]
        size_deviation = abs(len(held_out) - ideal_count) / ideal_count
        malignant_prevalence = float(held_out["pathology"].eq("malignant").mean())
        malignant_deviation = abs(malignant_prevalence - cohort_malignant)
        ge5_prevalence = float(held_out["device_family"].eq("GE Logiq 5").mean())
        ge7_prevalence = float(held_out["device_family"].eq("GE Logiq 7").mean())
        ge5_deviation = abs(ge5_prevalence - cohort_ge5)
        ge7_deviation = abs(ge7_prevalence - cohort_ge7)
        rare_counts = {
            device: int(held_out["device_family"].eq(device).sum())
            for device in rare_devices
        }
        checks = {
            "fold_size": size_deviation
            <= float(policy["fold_size_deviation_fraction_max"]),
            "malignant_prevalence": malignant_deviation
            <= float(policy["malignant_prevalence_absolute_deviation_max"]),
            "ge5_prevalence": ge5_deviation
            <= float(policy["ge_device_prevalence_absolute_deviation_max"]),
            "ge7_prevalence": ge7_deviation
            <= float(policy["ge_device_prevalence_absolute_deviation_max"]),
            "rare_device_minimum": all(
                count >= int(policy["rare_device_minimum_cases_per_fold"])
                for count in rare_counts.values()
            ),
        }
        fold_passed = all(checks.values()) if gate_applies else True
        rows.append(
            {
                "fold": fold,
                "test_case_count": int(len(held_out)),
                "ideal_test_case_count": ideal_count,
                "fold_size_deviation_fraction": size_deviation,
                "cohort_malignant_prevalence": cohort_malignant,
                "test_malignant_prevalence": malignant_prevalence,
                "malignant_prevalence_absolute_deviation": malignant_deviation,
                "cohort_ge_logiq5_prevalence": cohort_ge5,
                "test_ge_logiq5_prevalence": ge5_prevalence,
                "ge_logiq5_prevalence_absolute_deviation": ge5_deviation,
                "cohort_ge_logiq7_prevalence": cohort_ge7,
                "test_ge_logiq7_prevalence": ge7_prevalence,
                "ge_logiq7_prevalence_absolute_deviation": ge7_deviation,
                "toshiba_case_count": rare_counts.get("Toshiba Aplio 300", 0),
                "u_systems_case_count": rare_counts.get("U-Systems", 0),
                "fold_size_gate_passed": checks["fold_size"],
                "malignant_prevalence_gate_passed": checks["malignant_prevalence"],
                "ge_logiq5_gate_passed": checks["ge5_prevalence"],
                "ge_logiq7_gate_passed": checks["ge7_prevalence"],
                "rare_device_gate_passed": checks["rare_device_minimum"],
                "gate_applies": gate_applies,
                "fold_balance_gate_passed": fold_passed,
            }
        )
    balance = pd.DataFrame.from_records(rows)
    return balance, bool(balance["fold_balance_gate_passed"].all())


def repeat_specs(
    config: dict[str, Any],
    *,
    official_duplicate_safe: bool,
) -> list[dict[str, Any]]:
    split_policy = config["split_policy"]
    if official_duplicate_safe:
        return [
            {
                "repeat_id": "r1_official",
                "repeat_kind": "official",
                "seed": None,
                "official_audit_only": False,
                "gate_applies": False,
            },
            *[
                {
                    "repeat_id": f"r{offset}_seed{int(seed)}",
                    "repeat_kind": "regenerated",
                    "seed": int(seed),
                    "official_audit_only": False,
                    "gate_applies": True,
                }
                for offset, seed in enumerate(
                    split_policy["outer_repeat_sensitivity_seeds"], start=2
                )
            ],
        ]
    return [
        {
            "repeat_id": "audit_official",
            "repeat_kind": "official_audit_only",
            "seed": None,
            "official_audit_only": True,
            "gate_applies": False,
        },
        *[
            {
                "repeat_id": f"r{offset}_seed{int(seed)}",
                "repeat_kind": "regenerated",
                "seed": int(seed),
                "official_audit_only": False,
                "gate_applies": True,
            }
            for offset, seed in enumerate(
                split_policy["regenerated_outer_seeds_if_official_unsafe"], start=1
            )
        ],
    ]


def build_split_registry(
    cases: pd.DataFrame,
    config: dict[str, Any],
    *,
    official_duplicate_safe: bool,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Generate outer/inner candidate partitions and freeze-gate evidence."""

    split_cases = case_frame_for_splitting(cases)
    split_policy = config["split_policy"]
    outer_folds = int(split_policy["regenerated_outer_n_splits"])
    inner_folds = int(split_policy["inner_folds"])
    inner_seed = int(split_policy["inner_seed"])
    repeat_records: list[dict[str, Any]] = []
    prepared_repeats: list[dict[str, Any]] = []
    any_required_gate_failed = False

    for spec in repeat_specs(config, official_duplicate_safe=official_duplicate_safe):
        if spec["seed"] is None:
            assignments = split_cases["official_outer_fold"].to_numpy(dtype=np.int16)
        else:
            assignments = sgkf_assignments(
                split_cases,
                n_splits=outer_folds,
                seed=int(spec["seed"]),
            )
        balance, repeat_passed = evaluate_outer_balance(
            split_cases,
            assignments,
            config,
            gate_applies=bool(spec["gate_applies"]),
        )
        if bool(spec["gate_applies"]) and not repeat_passed:
            any_required_gate_failed = True
        prepared = {
            **spec,
            "assignments": assignments,
            "balance": balance,
            "repeat_balance_gate_passed": repeat_passed,
            "assignment_sha256": assignment_sha256(split_cases, assignments),
        }
        prepared_repeats.append(prepared)
        for row in balance.to_dict(orient="records"):
            repeat_records.append(
                {
                    "repeat_id": spec["repeat_id"],
                    "repeat_kind": spec["repeat_kind"],
                    "seed": spec["seed"],
                    "official_audit_only": spec["official_audit_only"],
                    "repeat_balance_gate_passed": repeat_passed,
                    "assignment_sha256": prepared["assignment_sha256"],
                    **row,
                }
            )

    freeze_status = (
        "not_frozen_balance_gate_failure"
        if any_required_gate_failed
        else "frozen_phase1_gate_passed"
    )
    registry_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []

    def append_partition(
        *,
        partition: pd.DataFrame,
        partition_id: str,
        partition_scope: str,
        parent_partition_id: str | None,
        repeat: dict[str, Any],
        outer_fold: int,
        inner_fold: int | None,
        roles: np.ndarray,
        eligible_count: int,
        partition_gate_passed: bool,
    ) -> None:
        assignment_lines: list[str] = []
        for row_position, source in partition.iterrows():
            role = str(roles[row_position])
            assignment_lines.append(f"{int(source.case_id)}|{role}")
            registry_rows.append(
                {
                    "schema_version": SCHEMA_VERSION,
                    "registry_version": ARTIFACT_VERSION,
                    "partition_id": partition_id,
                    "partition_scope": partition_scope,
                    "parent_partition_id": parent_partition_id,
                    "repeat_id": repeat["repeat_id"],
                    "repeat_kind": repeat["repeat_kind"],
                    "outer_seed": repeat["seed"],
                    "outer_fold": outer_fold,
                    "inner_seed": inner_seed if partition_scope == "inner" else pd.NA,
                    "inner_fold": inner_fold if inner_fold is not None else pd.NA,
                    "case_id": int(source.case_id),
                    "split_group_id": str(source.split_group_id),
                    "pathology": str(source.pathology),
                    "device": str(source.device),
                    "joint_stratum": str(source.joint_stratum),
                    "role": role,
                    "eligible_case_count": eligible_count,
                    "official_audit_only": bool(repeat["official_audit_only"]),
                    "duplicate_safety_passed": official_duplicate_safe,
                    "partition_balance_gate_passed": partition_gate_passed,
                    "repeat_balance_gate_passed": bool(
                        repeat["repeat_balance_gate_passed"]
                    ),
                    "registry_freeze_status": freeze_status,
                    "phase2_eligible": freeze_status == "frozen_phase1_gate_passed"
                    and not bool(repeat["official_audit_only"]),
                    "algorithm": (
                        "official_BUS-BRA_kFold"
                        if repeat["seed"] is None and partition_scope == "outer"
                        else "sklearn.model_selection.StratifiedGroupKFold"
                    ),
                }
            )
        partition_hash = _sha256_bytes(
            ("\n".join(sorted(assignment_lines)) + "\n").encode("utf-8")
        )
        role_array = np.asarray(roles)
        for role in sorted(set(str(value) for value in role_array)):
            role_frame = partition.loc[role_array == role]
            device_counts = role_frame["device_family"].value_counts()
            summary_rows.append(
                {
                    "schema_version": SCHEMA_VERSION,
                    "registry_version": ARTIFACT_VERSION,
                    "partition_id": partition_id,
                    "partition_scope": partition_scope,
                    "parent_partition_id": parent_partition_id,
                    "repeat_id": repeat["repeat_id"],
                    "repeat_kind": repeat["repeat_kind"],
                    "outer_seed": repeat["seed"],
                    "outer_fold": outer_fold,
                    "inner_seed": inner_seed if partition_scope == "inner" else pd.NA,
                    "inner_fold": inner_fold if inner_fold is not None else pd.NA,
                    "role": role,
                    "case_count": int(len(role_frame)),
                    "eligible_case_count": eligible_count,
                    "benign_case_count": int(role_frame["pathology"].eq("benign").sum()),
                    "malignant_case_count": int(
                        role_frame["pathology"].eq("malignant").sum()
                    ),
                    "malignant_prevalence": float(
                        role_frame["pathology"].eq("malignant").mean()
                    ),
                    "ge_logiq5_case_count": int(device_counts.get("GE Logiq 5", 0)),
                    "ge_logiq5_prevalence": float(
                        role_frame["device_family"].eq("GE Logiq 5").mean()
                    ),
                    "ge_logiq7_case_count": int(device_counts.get("GE Logiq 7", 0)),
                    "ge_logiq7_prevalence": float(
                        role_frame["device_family"].eq("GE Logiq 7").mean()
                    ),
                    "toshiba_case_count": int(
                        device_counts.get("Toshiba Aplio 300", 0)
                    ),
                    "u_systems_case_count": int(device_counts.get("U-Systems", 0)),
                    "unique_split_group_count": int(
                        role_frame["split_group_id"].nunique()
                    ),
                    "partition_assignment_sha256": partition_hash,
                    "partition_balance_gate_passed": partition_gate_passed,
                    "repeat_balance_gate_passed": bool(
                        repeat["repeat_balance_gate_passed"]
                    ),
                    "registry_freeze_status": freeze_status,
                }
            )

    for repeat in prepared_repeats:
        assignments = repeat["assignments"]
        balance = repeat["balance"].set_index("fold")
        for outer_fold in range(1, outer_folds + 1):
            partition_id = f"outer_{repeat['repeat_id']}_f{outer_fold}"
            outer_roles = np.where(assignments == outer_fold, "test", "train")
            outer_gate = bool(balance.loc[outer_fold, "fold_balance_gate_passed"])
            append_partition(
                partition=split_cases,
                partition_id=partition_id,
                partition_scope="outer",
                parent_partition_id=None,
                repeat=repeat,
                outer_fold=outer_fold,
                inner_fold=None,
                roles=outer_roles,
                eligible_count=len(split_cases),
                partition_gate_passed=outer_gate,
            )

            outer_train = split_cases.loc[assignments != outer_fold].reset_index(drop=True)
            inner_assignments = sgkf_assignments(
                outer_train,
                n_splits=inner_folds,
                seed=inner_seed,
            )
            for inner_fold in range(1, inner_folds + 1):
                inner_partition_id = (
                    f"inner_{repeat['repeat_id']}_of{outer_fold}_f{inner_fold}"
                )
                inner_roles = np.where(
                    inner_assignments == inner_fold, "validation", "train"
                )
                append_partition(
                    partition=outer_train,
                    partition_id=inner_partition_id,
                    partition_scope="inner",
                    parent_partition_id=partition_id,
                    repeat=repeat,
                    outer_fold=outer_fold,
                    inner_fold=inner_fold,
                    roles=inner_roles,
                    eligible_count=len(outer_train),
                    partition_gate_passed=outer_gate,
                )

    registry = pd.DataFrame.from_records(registry_rows)
    summary = pd.DataFrame.from_records(summary_rows)
    for frame in (registry, summary):
        for column in ("outer_seed", "inner_seed", "inner_fold"):
            frame[column] = frame[column].astype("Int64")
    decision = {
        "official_duplicate_safe": official_duplicate_safe,
        "official_repeat_status": (
            "primary_repeat_1" if official_duplicate_safe else "audit_only"
        ),
        "primary_repeat_ids": [
            repeat["repeat_id"]
            for repeat in prepared_repeats
            if not repeat["official_audit_only"]
        ],
        "registry_freeze_status": freeze_status,
        "phase1_gate_passed": not any_required_gate_failed,
        "regenerated_balance_gate_passed": not any_required_gate_failed,
        "repeat_balance": repeat_records,
        "repeat_assignment_hashes": {
            repeat["repeat_id"]: repeat["assignment_sha256"]
            for repeat in prepared_repeats
        },
    }
    return registry, summary, decision
