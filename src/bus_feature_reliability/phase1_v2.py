"""Versioned Phase 1 split amendment and v2 evidence-package generation.

This module consumes the immutable Phase 1 v1 manifests and QA evidence. It
replaces only the failed regenerated outer seed under the documented,
performance-blinded amendment rule and never overwrites a v1 artifact.
"""

from __future__ import annotations

import copy
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import yaml

from bus_feature_reliability.phase1 import (
    Phase1Paths,
    load_study_config,
    sha256_file,
)
from bus_feature_reliability.phase1_outputs import (
    write_data_dictionary,
    write_quality_report,
)
from bus_feature_reliability.phase1_splits import (
    build_split_registry,
    case_frame_for_splitting,
    evaluate_outer_balance,
    sgkf_assignments,
)


SCHEMA_VERSION = 1
ARTIFACT_VERSION = "v2"
PROTOCOL_VERSION = "0.2.1"
V1_SPLIT_SHA256 = "a755538de055216c3eb43ef720807fba84465bfb0d766408348255c1d900f9b9"
V1_INDEX_SHA256 = "af1b4bd37f068c7be26a350a7c2848db8cf159e0d0f38c46ac8f6a849ac46bb7"
V1_MANIFEST_SHA256 = "9d3c3bc0f10a0e289747ce6c556962daf0ba6ca48d0beca4fd67a43c4aae1017"


def _relative_posix(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix()


def _write_csv(frame: pd.DataFrame, path: Path) -> None:
    frame.to_csv(path, index=False, lineterminator="\n")


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if value is pd.NA:
        return None
    raise TypeError(f"Cannot serialize {type(value).__name__}")


def _write_json(payload: dict[str, Any], path: Path) -> None:
    path.write_text(
        json.dumps(
            payload,
            indent=2,
            ensure_ascii=False,
            sort_keys=True,
            default=_json_default,
        )
        + "\n",
        encoding="utf-8",
        newline="\n",
    )


def _file_record(path: Path, root: Path) -> dict[str, Any]:
    return {
        "path": _relative_posix(path, root),
        "bytes": int(path.stat().st_size),
        "sha256": sha256_file(path),
    }


def _verify_indexed_file(path: Path, expected_bytes: int, expected_sha256: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Required historical artifact is missing: {path}")
    if path.stat().st_size != expected_bytes:
        raise RuntimeError(f"Historical artifact size changed: {path}")
    if sha256_file(path) != expected_sha256:
        raise RuntimeError(f"Historical artifact hash changed: {path}")


def verify_immutable_v1(paths: Phase1Paths) -> dict[str, Any]:
    """Verify the blocked v1 package and its source snapshot before amendment."""

    split_path = paths.splits / "paper1_outer_inner_v1.parquet"
    index_path = paths.provenance / "phase1_artifact_hashes_v1.csv"
    sidecar_path = paths.provenance / "phase1_artifact_hashes_v1.sha256"
    manifest_path = paths.manifests / "busbra_manifest_v1.parquet"
    snapshot_root = paths.provenance / "phase1_v1_snapshot"

    expected_sidecar_hash = sidecar_path.read_text(encoding="ascii").split()[0]
    observed_index_hash = sha256_file(index_path)
    checks = {
        "blocked_split_sha256": sha256_file(split_path),
        "v1_artifact_index_sha256": observed_index_hash,
        "v1_manifest_sha256": sha256_file(manifest_path),
        "v1_sidecar_matches_index": expected_sidecar_hash == observed_index_hash,
    }
    if checks["blocked_split_sha256"] != V1_SPLIT_SHA256:
        raise RuntimeError("The blocked v1 split registry no longer matches its frozen hash.")
    if observed_index_hash != V1_INDEX_SHA256 or not checks["v1_sidecar_matches_index"]:
        raise RuntimeError("The v1 artifact index or its sidecar no longer matches.")
    if checks["v1_manifest_sha256"] != V1_MANIFEST_SHA256:
        raise RuntimeError("The immutable v1 image manifest no longer matches.")

    index = pd.read_csv(index_path)
    for row in index.loc[index["category"].eq("generated_artifact")].itertuples(index=False):
        _verify_indexed_file(
            paths.root / str(row.path),
            int(row.bytes),
            str(row.sha256),
        )
    for row in index.loc[index["category"].eq("phase1_code_protocol_test")].itertuples(index=False):
        _verify_indexed_file(
            snapshot_root / str(row.path),
            int(row.bytes),
            str(row.sha256),
        )
    checks["generated_artifact_count_verified"] = int(
        index["category"].eq("generated_artifact").sum()
    )
    checks["snapshot_file_count_verified"] = int(
        index["category"].eq("phase1_code_protocol_test").sum()
    )
    return checks


def _seed_balance(
    split_cases: pd.DataFrame,
    config: dict[str, Any],
    seed: int,
) -> tuple[pd.DataFrame, bool]:
    assignments = sgkf_assignments(
        split_cases,
        n_splits=int(config["split_policy"]["regenerated_outer_n_splits"]),
        seed=seed,
    )
    return evaluate_outer_balance(
        split_cases,
        assignments,
        config,
        gate_applies=True,
    )


def verify_amendment_rule(
    cases: pd.DataFrame,
    config: dict[str, Any],
    amendment: dict[str, Any],
) -> dict[str, Any]:
    """Reproduce the failed seed and the first-passing ascending-seed rule."""

    if str(config["study"]["protocol_version"]) != PROTOCOL_VERSION:
        raise RuntimeError("configs/study.yaml must declare protocol version 0.2.1.")
    rule = amendment["amendment"]["replacement_rule"]
    expected_seed = int(rule["selected_seed"])
    configured_seeds = [
        int(value) for value in config["split_policy"]["outer_repeat_sensitivity_seeds"]
    ]
    if configured_seeds != [expected_seed, 1702]:
        raise RuntimeError("The amended outer-repeat seed list is not [1703, 1702].")

    split_cases = case_frame_for_splitting(cases)
    failed_balance, failed_passed = _seed_balance(split_cases, config, 1701)
    if failed_passed:
        raise RuntimeError("Historical seed 1701 unexpectedly passed the registered gate.")

    start_seed = int(rule["start_seed"])
    increment = int(rule["increment"])
    selected_seed: int | None = None
    selected_balance: pd.DataFrame | None = None
    evaluated_seeds: list[int] = []
    for seed in range(start_seed, start_seed + 10_000, increment):
        balance, passed = _seed_balance(split_cases, config, seed)
        evaluated_seeds.append(seed)
        if passed:
            selected_seed = seed
            selected_balance = balance
            break
    if selected_seed != expected_seed or selected_balance is None:
        raise RuntimeError(
            f"Amendment rule selected seed {selected_seed}, expected {expected_seed}."
        )

    rare_counts = selected_balance[["toshiba_case_count", "u_systems_case_count"]]
    return {
        "historical_failed_seed": 1701,
        "historical_failed_seed_passed": bool(failed_passed),
        "historical_failed_fold_ids": failed_balance.loc[
            ~failed_balance["fold_balance_gate_passed"], "fold"
        ]
        .astype(int)
        .tolist(),
        "search_start_seed": start_seed,
        "search_increment": increment,
        "evaluated_seeds": evaluated_seeds,
        "selected_seed": selected_seed,
        "selected_seed_passed": True,
        "fold_size_deviation_fraction_max_observed": float(
            selected_balance["fold_size_deviation_fraction"].max()
        ),
        "malignant_prevalence_absolute_deviation_max_observed": float(
            selected_balance["malignant_prevalence_absolute_deviation"].max()
        ),
        "ge_logiq5_prevalence_absolute_deviation_max_observed": float(
            selected_balance["ge_logiq5_prevalence_absolute_deviation"].max()
        ),
        "ge_logiq7_prevalence_absolute_deviation_max_observed": float(
            selected_balance["ge_logiq7_prevalence_absolute_deviation"].max()
        ),
        "rare_device_minimum_cases_per_fold_observed": int(rare_counts.to_numpy().min()),
    }


def build_v2_anomaly_registry(v1_anomalies: pd.DataFrame) -> pd.DataFrame:
    """Carry v1 decisions forward and record the amendment resolution."""

    anomalies = v1_anomalies.copy()
    anomalies["resolved_for_phase1"] = anomalies["resolved_for_phase1"].map(
        {"True": True, "False": False, True: True, False: False}
    )
    anomalies.insert(3, "source_anomaly_id", anomalies["anomaly_id"])
    anomalies["registry_version"] = ARTIFACT_VERSION

    protocol_row = anomalies["anomaly_type"].eq("protocol_version_metadata_mismatch")
    anomalies.loc[protocol_row, "evidence"] = "paper-1.md=0.2.1; configs/study.yaml=0.2.1"
    anomalies.loc[protocol_row, "decision"] = "resolved_by_metadata_synchronization"
    anomalies.loc[protocol_row, "downstream_action"] = (
        "bind all amended Phase 1 v2 artifacts to protocol version 0.2.1"
    )
    anomalies.loc[protocol_row, "resolved_for_phase1"] = True

    failure_row = anomalies["anomaly_type"].eq("regenerated_outer_balance_gate_failure")
    anomalies.loc[failure_row, "decision"] = "resolved_by_versioned_seed_amendment"
    anomalies.loc[failure_row, "downstream_action"] = (
        "preserve blocked v1; replace seed 1701 with the first-passing seed 1703 "
        "in v2 under configs/split_amendment_v1.yaml"
    )
    anomalies.loc[failure_row, "resolved_for_phase1"] = True

    resolution = {column: "" for column in anomalies.columns}
    resolution.update(
        {
            "schema_version": SCHEMA_VERSION,
            "registry_version": ARTIFACT_VERSION,
            "source_anomaly_id": "",
            "anomaly_type": "regenerated_outer_balance_gate_resolution",
            "scope": "split_registry",
            "severity": "amendment_evidence",
            "evidence": (
                "ascending search started at seed 1703; seed 1703 was first "
                "evaluated and passed all five-fold balance gates"
            ),
            "source_field": ("configs/split_amendment_v1.yaml and configs/study.yaml"),
            "decision": "freeze_versioned_v2_registry",
            "downstream_action": (
                "authorize Phase 2 only with splits/paper1_outer_inner_v2.parquet"
            ),
            "resolved_for_phase1": True,
        }
    )
    anomalies = pd.concat(
        [anomalies, pd.DataFrame.from_records([resolution])],
        ignore_index=True,
    )
    anomalies["anomaly_id"] = [
        f"phase1_v2_{position:04d}" for position in range(1, len(anomalies) + 1)
    ]
    return anomalies


def _write_v2_dictionary(
    *,
    path: Path,
    manifest: pd.DataFrame,
    cases: pd.DataFrame,
    file_hashes: pd.DataFrame,
    anomalies: pd.DataFrame,
    registry: pd.DataFrame,
    summary: pd.DataFrame,
) -> None:
    write_data_dictionary(
        path,
        {
            "busbra_manifest_v1_retained": manifest,
            "busbra_cases_v1_retained": cases,
            "file_hashes_sha256_v1_retained": file_hashes,
            "anomaly_registry_v2": anomalies,
            "paper1_outer_inner_v2": registry,
            "split_summary_v2": summary,
        },
    )
    text = path.read_text(encoding="utf-8")
    text = text.replace(
        "# BUS-BRA Phase 1 data dictionary v1",
        "# BUS-BRA Phase 1 data dictionary v2",
        1,
    ).replace("`dataset_audit_v1.json`", "`dataset_audit_v2.json`")
    note = (
        "\n\nVersion 2 retains the verified v1 image, case, and file-hash "
        "manifests byte-for-byte. Only the amended split, anomaly, audit, report, "
        "dictionary, and provenance artifacts are versioned anew."
    )
    text = text.replace("\n\nAll paths are relative", note + "\n\nAll paths are relative", 1)
    path.write_text(text, encoding="utf-8", newline="\n")


def _write_v2_report(
    *,
    path: Path,
    audit: dict[str, Any],
    manifest: pd.DataFrame,
    cases: pd.DataFrame,
    anomalies: pd.DataFrame,
    contact_sheets: dict[str, str],
) -> None:
    write_quality_report(
        path=path,
        audit=audit,
        manifest=manifest,
        cases=cases,
        anomalies=anomalies,
        contact_sheets=contact_sheets,
    )
    text = path.read_text(encoding="utf-8")
    text = text.replace(
        "# BUS-BRA Phase 1 data quality and split report v1",
        "# BUS-BRA Phase 1 data quality and split report v2",
        1,
    )
    text = text.replace(
        "Phase 2 was not started or authorized.",
        "Phase 2 was not started in Phase 1; it is authorized only with the frozen v2 registry.",
        1,
    )
    text = text.replace("Candidate primary repeats:", "Frozen primary repeats:", 1)
    amendment = audit["split_amendment"]
    appendix = [
        "",
        "## Versioned amendment resolution",
        "",
        "- The blocked v1 registry and its provenance index remain immutable audit evidence.",
        f"- Historical v1 split SHA-256: `{V1_SPLIT_SHA256}`.",
        f"- Historical v1 artifact-index SHA-256: `{V1_INDEX_SHA256}`.",
        "- Seed 1701 was replaced without model outputs by the first passing "
        "ascending integer seed starting at 1703.",
        f"- Evaluated replacement seeds: `{amendment['evaluated_seeds']}`; selected "
        f"seed: `{amendment['selected_seed']}`.",
        "- The algorithm, grouping, joint pathology-device stratum, thresholds, "
        "official repeat, seed 1702, and inner-split policy were unchanged.",
        "- Phase 2 must use `splits/paper1_outer_inner_v2.parquet`; v1 remains " "ineligible.",
        "",
    ]
    path.write_text(text.rstrip() + "\n" + "\n".join(appendix), encoding="utf-8", newline="\n")


def write_v2_artifact_hash_index(
    *,
    paths: Phase1Paths,
    generated_paths: Iterable[Path],
    retained_v1_paths: Iterable[Path],
) -> tuple[Path, Path]:
    """Index v2 artifacts, immutable v1 inputs, current code, and the v1 snapshot."""

    current_sources = [
        paths.root / "src" / "bus_feature_reliability" / "phase1.py",
        paths.root / "src" / "bus_feature_reliability" / "phase1_run.py",
        paths.root / "src" / "bus_feature_reliability" / "phase1_splits.py",
        paths.root / "src" / "bus_feature_reliability" / "phase1_outputs.py",
        paths.root / "src" / "bus_feature_reliability" / "phase1_v2.py",
        paths.root / "scripts" / "run_phase1.py",
        paths.root / "scripts" / "run_phase1_v2.py",
        paths.root / "tests" / "test_phase1_integrity.py",
        paths.root / "tests" / "test_phase1_v2_integrity.py",
        paths.root / "configs" / "study.yaml",
        paths.root / "configs" / "split_amendment_v1.yaml",
        paths.root / "artifacts" / "provenance" / "phase1_split_amendment_v1.md",
        paths.root / "README.md",
        paths.root / "paper-1.md",
        paths.root / "phase-1-task.md",
    ]
    snapshot_paths = sorted(
        path for path in (paths.provenance / "phase1_v1_snapshot").rglob("*") if path.is_file()
    )
    records: list[dict[str, Any]] = []
    seen: set[Path] = set()
    for category, collection in (
        ("generated_v2_artifact", generated_paths),
        ("retained_v1_artifact", retained_v1_paths),
        ("phase1_v2_code_protocol_test", current_sources),
        ("preserved_v1_source_snapshot", snapshot_paths),
    ):
        for path in sorted(set(collection)):
            if path in seen or not path.exists():
                continue
            seen.add(path)
            records.append(
                {
                    "schema_version": SCHEMA_VERSION,
                    "index_version": ARTIFACT_VERSION,
                    "category": category,
                    **_file_record(path, paths.root),
                }
            )
    index_path = paths.provenance / "phase1_artifact_hashes_v2.csv"
    _write_csv(pd.DataFrame.from_records(records), index_path)
    sidecar_path = paths.provenance / "phase1_artifact_hashes_v2.sha256"
    sidecar_path.write_text(
        f"{sha256_file(index_path)}  {index_path.name}\n",
        encoding="ascii",
        newline="\n",
    )
    return index_path, sidecar_path


def run_phase1_v2(project_root: Path) -> dict[str, Any]:
    """Generate and freeze the amended Phase 1 v2 evidence package."""

    paths = Phase1Paths(project_root.resolve())
    paths.create_output_directories()
    immutable_v1 = verify_immutable_v1(paths)
    config = load_study_config(paths.config)
    amendment_path = paths.root / "configs" / "split_amendment_v1.yaml"
    amendment = yaml.safe_load(amendment_path.read_text(encoding="utf-8"))

    manifest_path = paths.manifests / "busbra_manifest_v1.parquet"
    manifest_csv_path = paths.manifests / "busbra_manifest_v1.csv"
    cases_path = paths.manifests / "busbra_cases_v1.parquet"
    file_hashes_path = paths.manifests / "file_hashes_sha256_v1.csv"
    v1_anomaly_path = paths.qa / "anomaly_registry_v1.csv"
    v1_audit_path = paths.manifests / "dataset_audit_v1.json"
    v1_split_path = paths.splits / "paper1_outer_inner_v1.parquet"
    v1_summary_path = paths.splits / "split_summary_v1.csv"
    v1_dictionary_path = paths.manifests / "data_dictionary_v1.md"
    v1_report_path = paths.qa / "data_quality_report_v1.md"
    v1_index_path = paths.provenance / "phase1_artifact_hashes_v1.csv"
    v1_sidecar_path = paths.provenance / "phase1_artifact_hashes_v1.sha256"

    manifest = pd.read_parquet(manifest_path)
    cases = pd.read_parquet(cases_path)
    file_hashes = pd.read_csv(file_hashes_path)
    v1_anomalies = pd.read_csv(v1_anomaly_path, keep_default_na=False)
    v1_audit = json.loads(v1_audit_path.read_text(encoding="utf-8"))

    amendment_evidence = verify_amendment_rule(cases, config, amendment)
    registry, summary, split_decision = build_split_registry(
        cases,
        config,
        official_duplicate_safe=bool(v1_audit["duplicate_audit"]["official_duplicate_safe"]),
    )
    registry["registry_version"] = ARTIFACT_VERSION
    summary["registry_version"] = ARTIFACT_VERSION
    if not split_decision["phase1_gate_passed"]:
        raise RuntimeError("The amended split package did not pass the Phase 1 gate.")

    split_path = paths.splits / "paper1_outer_inner_v2.parquet"
    summary_path = paths.splits / "split_summary_v2.csv"
    anomaly_path = paths.qa / "anomaly_registry_v2.csv"
    dictionary_path = paths.manifests / "data_dictionary_v2.md"
    audit_path = paths.manifests / "dataset_audit_v2.json"
    report_path = paths.qa / "data_quality_report_v2.md"

    registry.to_parquet(split_path, index=False, compression="zstd")
    _write_csv(summary, summary_path)
    anomalies = build_v2_anomaly_registry(v1_anomalies)
    _write_csv(anomalies, anomaly_path)
    _write_v2_dictionary(
        path=dictionary_path,
        manifest=manifest,
        cases=cases,
        file_hashes=file_hashes,
        anomalies=anomalies,
        registry=registry,
        summary=summary,
    )

    amendment_document_path = paths.provenance / "phase1_split_amendment_v1.md"
    core_paths = [
        manifest_path,
        manifest_csv_path,
        cases_path,
        file_hashes_path,
        *[
            paths.root / value
            for value in sorted(
                {str(value) for value in anomalies["contact_sheet_path"] if str(value)}
            )
        ],
        amendment_path,
        amendment_document_path,
        anomaly_path,
        split_path,
        summary_path,
        dictionary_path,
    ]
    audit = copy.deepcopy(v1_audit)
    audit.update(
        {
            "audit_version": ARTIFACT_VERSION,
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "status": "pass",
            "phase1_gate_passed": True,
            "phase2_authorized": True,
            "protocol_metadata": {
                "paper_protocol_version": PROTOCOL_VERSION,
                "config_protocol_version": str(config["study"]["protocol_version"]),
                "metadata_synchronized": True,
            },
            "immutable_v1_verification": immutable_v1,
            "split_amendment": amendment_evidence,
            "split_decision": split_decision,
            "resolved_issues": [
                {
                    "issue": "protocol_version_metadata_mismatch",
                    "resolution": "paper and config synchronized to protocol 0.2.1",
                },
                {
                    "issue": "regenerated_outer_balance_gate_failure",
                    "resolution": (
                        "blocked v1 preserved; seed 1701 replaced by first-passing "
                        "ascending seed 1703 in the versioned v2 registry"
                    ),
                },
            ],
            "core_artifact_hashes": [_file_record(path, paths.root) for path in core_paths],
            "unresolved_issues": [
                item
                for item in v1_audit["unresolved_issues"]
                if item["issue"] == "license_metadata_disagreement"
            ],
        }
    )
    _write_json(audit, audit_path)

    contact_sheets = {
        f"evidence_{position:02d}": value
        for position, value in enumerate(
            sorted({str(value) for value in anomalies["contact_sheet_path"] if str(value)}),
            start=1,
        )
    }
    _write_v2_report(
        path=report_path,
        audit=audit,
        manifest=manifest,
        cases=cases,
        anomalies=anomalies,
        contact_sheets=contact_sheets,
    )

    generated_paths = [
        split_path,
        summary_path,
        anomaly_path,
        dictionary_path,
        audit_path,
        report_path,
        amendment_path,
        amendment_document_path,
    ]
    retained_v1_paths = [
        manifest_path,
        manifest_csv_path,
        cases_path,
        file_hashes_path,
        v1_anomaly_path,
        v1_audit_path,
        v1_split_path,
        v1_summary_path,
        v1_dictionary_path,
        v1_report_path,
        v1_index_path,
        v1_sidecar_path,
        *[paths.root / value for value in sorted(contact_sheets.values())],
    ]
    index_path, sidecar_path = write_v2_artifact_hash_index(
        paths=paths,
        generated_paths=generated_paths,
        retained_v1_paths=retained_v1_paths,
    )
    return {
        "status": "pass",
        "phase1_gate_passed": True,
        "phase2_authorized": True,
        "registry_freeze_status": split_decision["registry_freeze_status"],
        "protocol_version": PROTOCOL_VERSION,
        "selected_replacement_seed": amendment_evidence["selected_seed"],
        "retained_v1_split_sha256": sha256_file(v1_split_path),
        "split_registry_v2_sha256": sha256_file(split_path),
        "artifact_index_v2_sha256": sha256_file(index_path),
        "artifact_index_v2_sidecar": _relative_posix(sidecar_path, paths.root),
        "unresolved_issues": audit["unresolved_issues"],
    }
