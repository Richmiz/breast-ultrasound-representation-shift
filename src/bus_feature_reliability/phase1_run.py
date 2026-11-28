"""Authoritative Phase 1 orchestration.

The hash index is the authority for final file hashes. The audit JSON does not
attempt an impossible self-referential hash; the index itself has a sidecar.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from bus_feature_reliability.phase1 import (
    Phase1Paths,
    build_case_manifest,
    build_image_manifest,
    inventory_raw_files,
    load_study_config,
    sha256_file,
    supplied_validation_leakage,
)
from bus_feature_reliability.phase1_outputs import (
    _relative_posix,
    _write_csv,
    _write_json,
    build_anomaly_registry,
    build_dataset_audit,
    create_phase1_contact_sheets,
    write_artifact_hash_index,
    write_data_dictionary,
    write_quality_report,
)
from bus_feature_reliability.phase1_splits import build_split_registry


def run_phase1(project_root: Path) -> dict[str, Any]:
    """Generate the complete Phase 1 package and return the gate result."""

    paths = Phase1Paths(project_root.resolve())
    paths.create_output_directories()
    config = load_study_config(paths.config)
    generated_at_utc = datetime.now(timezone.utc).isoformat()

    file_hashes, file_lookup = inventory_raw_files(paths)
    manifest, duplicate_audit = build_image_manifest(paths, file_lookup)
    no_cross_case_duplicate_groups = not duplicate_audit["cross_case_split_components"]
    if no_cross_case_duplicate_groups:
        manifest["split_group_id"] = manifest["case_id"].astype(int)
    cases = build_case_manifest(manifest)
    if no_cross_case_duplicate_groups:
        cases["split_group_id"] = cases["case_id"].astype(int)
    metadata = pd.read_csv(paths.raw / "bus_data.csv")
    leakage_5 = supplied_validation_leakage(
        metadata, pd.read_csv(paths.raw / "5-fold-cv.csv")
    )
    leakage_10 = supplied_validation_leakage(
        metadata, pd.read_csv(paths.raw / "10-fold-cv.csv")
    )
    registry, split_summary, split_decision = build_split_registry(
        cases,
        config,
        official_duplicate_safe=bool(duplicate_audit["official_duplicate_safe"]),
    )
    contact_sheets = create_phase1_contact_sheets(paths, manifest, duplicate_audit)
    anomalies = build_anomaly_registry(
        manifest=manifest,
        cases=cases,
        duplicate_audit=duplicate_audit,
        split_decision=split_decision,
        contact_sheets=contact_sheets,
        config=config,
    )

    manifest_parquet = paths.manifests / "busbra_manifest_v1.parquet"
    manifest_csv = paths.manifests / "busbra_manifest_v1.csv"
    cases_parquet = paths.manifests / "busbra_cases_v1.parquet"
    file_hashes_csv = paths.manifests / "file_hashes_sha256_v1.csv"
    anomaly_csv = paths.qa / "anomaly_registry_v1.csv"
    split_parquet = paths.splits / "paper1_outer_inner_v1.parquet"
    split_summary_csv = paths.splits / "split_summary_v1.csv"
    dictionary_path = paths.manifests / "data_dictionary_v1.md"

    manifest.to_parquet(manifest_parquet, index=False, compression="zstd")
    _write_csv(manifest, manifest_csv)
    cases.to_parquet(cases_parquet, index=False, compression="zstd")
    _write_csv(file_hashes, file_hashes_csv)
    _write_csv(anomalies, anomaly_csv)
    registry.to_parquet(split_parquet, index=False, compression="zstd")
    _write_csv(split_summary, split_summary_csv)
    write_data_dictionary(
        dictionary_path,
        {
            "busbra_manifest_v1": manifest,
            "busbra_cases_v1": cases,
            "file_hashes_sha256_v1": file_hashes,
            "anomaly_registry_v1": anomalies,
            "paper1_outer_inner_v1": registry,
            "split_summary_v1": split_summary,
        },
    )

    contact_paths = [
        paths.root / value for value in contact_sheets.values() if value
    ]
    core_artifacts = [
        manifest_parquet,
        manifest_csv,
        cases_parquet,
        file_hashes_csv,
        dictionary_path,
        anomaly_csv,
        split_parquet,
        split_summary_csv,
        *contact_paths,
    ]
    audit = build_dataset_audit(
        paths=paths,
        generated_at_utc=generated_at_utc,
        file_hashes=file_hashes,
        manifest=manifest,
        cases=cases,
        duplicate_audit=duplicate_audit,
        leakage_5=leakage_5,
        leakage_10=leakage_10,
        split_decision=split_decision,
        config=config,
        core_artifacts=core_artifacts,
    )
    audit_path = paths.manifests / "dataset_audit_v1.json"
    _write_json(audit, audit_path)
    report_path = paths.qa / "data_quality_report_v1.md"
    write_quality_report(
        path=report_path,
        audit=audit,
        manifest=manifest,
        cases=cases,
        anomalies=anomalies,
        contact_sheets=contact_sheets,
    )

    generated_paths = [*core_artifacts, audit_path, report_path]
    index_path, sidecar_path = write_artifact_hash_index(
        paths=paths,
        generated_paths=generated_paths,
    )
    return {
        "status": "pass" if audit["phase1_gate_passed"] else "blocked",
        "phase1_gate_passed": audit["phase1_gate_passed"],
        "registry_freeze_status": split_decision["registry_freeze_status"],
        "raw_inventory_sha256": audit["raw_inventory"]["inventory_sha256"],
        "manifest_sha256": sha256_file(manifest_parquet),
        "split_registry_sha256": sha256_file(split_parquet),
        "artifact_index_sha256": sha256_file(index_path),
        "artifact_index_sidecar": _relative_posix(sidecar_path, paths.root),
        "generated_artifact_count": len(set(generated_paths)) + 2,
        "unresolved_issues": audit["unresolved_issues"],
    }
