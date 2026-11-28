"""Phase 5 full immutable feature-extraction orchestration and gates."""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from bus_feature_reliability.phase3 import (
    find_forbidden_diagnostic_artifacts,
    verify_external_seal,
)
from bus_feature_reliability.phase4 import verify_existing_phase4
from bus_feature_reliability.phase5_common import (
    file_record,
    load_condition_instances,
    load_label_blind_manifest,
    load_phase5_config,
    merge_parquet_chunks,
    relative,
    sha256_file,
    sidecar_path,
    utc_now,
    verify_bound_hash,
    verify_file_sidecar,
    write_json,
)
from bus_feature_reliability.phase5_models import (
    extract_biomedclip,
    extract_dinov2,
    extract_efficientnet,
)
from bus_feature_reliability.representation_pilot import decode_embedding


OUTPUT = Path("artifacts") / "features" / "phase5"
INDEX = Path("artifacts") / "provenance" / "phase5_artifact_hashes_v1.csv"
SIDECAR = Path("artifacts") / "provenance" / "phase5_artifact_hashes_v1.sha256"


def validate_phase5_config(root: Path, config: dict[str, Any]) -> dict[str, Any]:
    phase4 = verify_existing_phase4(root)
    expected_phase4 = str(config["bindings"]["phase4_artifact_index_sha256"])
    if phase4["artifact_index_sha256"] != expected_phase4:
        raise RuntimeError("Phase 5 is not bound to the live frozen Phase 4 index.")
    verify_bound_hash(
        root / "protocol" / "phase2_artifact_hashes_v1.csv",
        str(config["bindings"]["phase2_artifact_index_sha256"]),
    )
    verify_bound_hash(
        root / "artifacts" / "provenance" / "phase3_artifact_hashes_v1.csv",
        str(config["bindings"]["phase3_artifact_index_sha256"]),
    )
    verify_bound_hash(
        root / "splits" / "paper1_outer_inner_v2.parquet",
        str(config["bindings"]["phase1_v2_split_sha256"]),
    )
    if any(
        bool(config["protocol"][key])
        for key in (
            "diagnostic_labels_available_to_extractors",
            "diagnostic_model_training_allowed",
            "diagnostic_performance_analysis_allowed",
            "external_datasets_allowed",
        )
    ):
        raise ValueError("Phase 5 extraction boundary is not label/output blind.")
    manifest = load_label_blind_manifest(root, config)
    encoder_conditions = load_condition_instances(root, include_radiomics_only=False)
    radiomics_conditions = load_condition_instances(root, include_radiomics_only=True)
    if len(encoder_conditions) != 34 or len(radiomics_conditions) != 38:
        raise RuntimeError("Phase 5 condition counts differ from the frozen registry.")
    if int(config["runtime"]["vram_ceiling_bytes"]) != 6 * 1024**3:
        raise ValueError("Phase 5 must retain the 6 GiB portability ceiling.")
    forbidden = [
        path
        for path in find_forbidden_diagnostic_artifacts(root)
        if not path.startswith("artifacts/features/phase5/")
        and not path.startswith("artifacts/embeddings/phase5/")
    ]
    external = verify_external_seal(root)
    if forbidden or external:
        raise RuntimeError("Phase 5 pre-extraction quarantine gate failed.")
    return {
        "phase4_binding": phase4,
        "images": int(len(manifest)),
        "cases": int(manifest["case_id"].nunique()),
        "encoder_conditions": len(encoder_conditions),
        "radiomics_conditions": len(radiomics_conditions),
        "diagnostic_artifacts": forbidden,
        "external_directories_opened": external,
    }


def _verify_report_artifact(root: Path, artifact: dict[str, Any]) -> None:
    path = root / str(artifact["path"])
    observed = verify_file_sidecar(path)
    if observed != artifact["sha256"]:
        raise RuntimeError(f"Report artifact hash changed: {path}")


def _verify_model_report(root: Path, path: Path) -> dict[str, Any]:
    report = json.loads(path.read_text(encoding="utf-8"))
    if report["status"] != "pass":
        raise RuntimeError(f"Existing Phase 5 encoder report is not passing: {path}")
    _verify_report_artifact(root, report["artifact"])
    _verify_report_artifact(root, report["status_artifact"])
    report["report_path"] = relative(path, root)
    return report


def _run_or_verify_model(
    *,
    root: Path,
    manifest: pd.DataFrame,
    config: dict[str, Any],
    name: str,
) -> dict[str, Any]:
    report_path = root / OUTPUT / "reports" / f"{name}_report_v1.json"
    if report_path.is_file():
        return _verify_model_report(root, report_path)
    if name == "dinov2":
        return extract_dinov2(root=root, manifest=manifest, config=config)
    if name == "biomedclip":
        return extract_biomedclip(root=root, manifest=manifest, config=config)
    if name == "efficientnet_b0":
        return extract_efficientnet(root=root, manifest=manifest, config=config)
    raise ValueError(f"Unknown Phase 5 encoder: {name}")


def _run_or_verify_radiomics(root: Path, config: dict[str, Any]) -> dict[str, Any]:
    report_path = root / OUTPUT / "reports" / "radiomics_report_v1.json"
    if report_path.is_file():
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if report["status"] != "pass":
            raise RuntimeError("Existing Phase 5 radiomics report is not passing.")
        for key in ("primary_artifact", "shape_artifact", "status_artifact"):
            _verify_report_artifact(root, report[key])
        report["report_path"] = relative(report_path, root)
        return report
    python = root / str(config["radiomics"]["environment_python"])
    command = [
        str(python),
        str(root / "scripts" / "run_phase5_radiomics.py"),
        "--project-root",
        str(root),
    ]
    subprocess.run(command, cwd=root, check=True)
    return _run_or_verify_radiomics(root, config)


def _merge_status_artifacts(
    root: Path,
    reports: list[dict[str, Any]],
    radiomics: dict[str, Any],
) -> dict[str, Any]:
    paths = [
        root / str(radiomics["status_artifact"]["path"]),
        *[root / str(report["status_artifact"]["path"]) for report in reports],
    ]
    output = root / OUTPUT / "paired_extraction_index_v1.parquet"
    record = merge_parquet_chunks(paths, output)
    record["path"] = relative(output, root)
    record["sidecar"] = relative(sidecar_path(output), root)
    return record


def _coverage_tables(
    *,
    root: Path,
    config: dict[str, Any],
    status_path: Path,
) -> dict[str, Any]:
    status = pd.read_parquet(status_path)
    required = {
        "image_id",
        "case_id",
        "representation_id",
        "condition_id",
        "condition_instance_id",
        "status",
    }
    if not required.issubset(status.columns):
        raise RuntimeError("Phase 5 paired extraction index schema is incomplete.")
    if status.duplicated(["image_id", "representation_id", "condition_instance_id"]).any():
        raise RuntimeError("Phase 5 paired extraction index keys are not unique.")
    expected_status_rows = int(config["expected_artifacts"]["paired_status_rows"])
    if len(status) != expected_status_rows:
        raise RuntimeError(
            "Phase 5 paired extraction index is incomplete: "
            f"expected {expected_status_rows} rows, observed {len(status)}."
        )
    status["valid"] = status["status"].eq("success")
    case_status = (
        status.groupby(
            [
                "representation_id",
                "condition_id",
                "condition_instance_id",
                "case_id",
            ],
            observed=True,
            sort=False,
        )["valid"]
        .any()
        .reset_index()
    )
    overall = (
        case_status.groupby(
            ["representation_id", "condition_id", "condition_instance_id"],
            observed=True,
            sort=True,
        )
        .agg(valid_cases=("valid", "sum"), total_cases=("case_id", "nunique"))
        .reset_index()
    )
    overall["valid_case_fraction"] = overall["valid_cases"] / overall["total_cases"]
    overall_path = root / OUTPUT / "coverage_overall_v1.csv"
    overall.to_csv(overall_path, index=False, lineterminator="\n")

    cases = pd.read_parquet(
        root / "data" / "manifests" / "busbra_cases_v1.parquet",
        columns=["case_id", "pathology"],
    )
    by_pathology = case_status.merge(cases, on="case_id", how="left", validate="many_to_one")
    by_pathology = (
        by_pathology.groupby(
            [
                "representation_id",
                "condition_id",
                "condition_instance_id",
                "pathology",
            ],
            observed=True,
            sort=True,
        )
        .agg(valid_cases=("valid", "sum"), total_cases=("case_id", "nunique"))
        .reset_index()
    )
    by_pathology["valid_case_fraction"] = by_pathology["valid_cases"] / by_pathology["total_cases"]
    pathology_path = root / OUTPUT / "coverage_by_pathology_v1.csv"
    by_pathology.to_csv(pathology_path, index=False, lineterminator="\n")

    gate = config["coverage_gates"]
    confirmatory = case_status.loc[
        case_status["representation_id"].isin(gate["confirmatory_representation_ids"])
        & case_status["condition_id"].isin(gate["confirmatory_condition_ids"])
    ]
    outer = pd.read_parquet(
        root / str(config["protocol"]["split_registry"]),
        columns=["partition_id", "partition_scope", "case_id", "role"],
    )
    outer = outer.loc[
        outer["partition_scope"].eq("outer") & outer["role"].eq("test"),
        ["partition_id", "case_id"],
    ]
    by_partition = confirmatory.merge(outer, on="case_id", how="inner")
    by_partition = (
        by_partition.groupby(
            [
                "representation_id",
                "condition_id",
                "condition_instance_id",
                "partition_id",
            ],
            observed=True,
            sort=True,
        )
        .agg(valid_cases=("valid", "sum"), total_cases=("case_id", "nunique"))
        .reset_index()
    )
    by_partition["valid_case_fraction"] = by_partition["valid_cases"] / by_partition["total_cases"]
    partition_path = root / OUTPUT / "coverage_by_outer_test_partition_v1.csv"
    by_partition.to_csv(partition_path, index=False, lineterminator="\n")

    confirm_overall = overall.loc[
        overall["representation_id"].isin(gate["confirmatory_representation_ids"])
        & overall["condition_id"].isin(gate["confirmatory_condition_ids"])
    ]
    confirm_pathology = by_pathology.loc[
        by_pathology["representation_id"].isin(gate["confirmatory_representation_ids"])
        & by_pathology["condition_id"].isin(gate["confirmatory_condition_ids"])
    ]
    confirmatory_gate = bool(
        not confirm_overall.empty
        and not by_partition.empty
        and not confirm_pathology.empty
        and confirm_overall["valid_case_fraction"].min()
        >= float(gate["minimum_overall_valid_case_fraction"])
        and by_partition["valid_case_fraction"].min()
        >= float(gate["minimum_valid_case_fraction_per_outer_test_partition"])
        and confirm_pathology["valid_case_fraction"].min()
        >= float(gate["minimum_valid_fraction_per_pathology_class"])
    )
    supporting_threshold = float(gate["supporting_minimum_overall_valid_case_fraction"])
    supporting_omissions = overall.loc[overall["valid_case_fraction"] < supporting_threshold].copy()
    omissions_path = root / OUTPUT / "supporting_coverage_omissions_v1.csv"
    supporting_omissions.to_csv(omissions_path, index=False, lineterminator="\n")
    return {
        "status_rows": int(len(status)),
        "expected_status_rows": expected_status_rows,
        "status_row_completeness_passed": True,
        "status_counts": {
            str(key): int(value)
            for key, value in status["status"].value_counts().sort_index().items()
        },
        "overall_table": relative(overall_path, root),
        "pathology_table": relative(pathology_path, root),
        "outer_test_partition_table": relative(partition_path, root),
        "supporting_omissions_table": relative(omissions_path, root),
        "confirmatory_gate_passed": confirmatory_gate,
        "minimum_confirmatory_overall_valid_case_fraction": float(
            confirm_overall["valid_case_fraction"].min()
        ),
        "minimum_confirmatory_pathology_valid_case_fraction": float(
            confirm_pathology["valid_case_fraction"].min()
        ),
        "minimum_confirmatory_outer_test_valid_case_fraction": float(
            by_partition["valid_case_fraction"].min()
        ),
        "supporting_omission_count": int(len(supporting_omissions)),
    }


def _feature_integrity(
    *,
    root: Path,
    reports: list[dict[str, Any]],
    radiomics: dict[str, Any],
) -> dict[str, Any]:
    primary = pd.read_parquet(root / str(radiomics["primary_artifact"]["path"]))
    shape = pd.read_parquet(root / str(radiomics["shape_artifact"]["path"]))
    metadata = {
        "schema_version",
        "extraction_version",
        "image_id",
        "case_id",
        "representation_id",
        "condition_id",
        "condition_instance_id",
        "replicate",
        "input_image_sha256",
        "input_mask_sha256",
        "rendered_image_sha256",
        "rendered_mask_sha256",
        "recipe_sha256",
    }
    radiomics_summary = {}
    for name, frame in (("primary", primary), ("shape", shape)):
        feature_columns = sorted(set(frame.columns).difference(metadata))
        finite = bool(np.isfinite(frame[feature_columns].to_numpy(dtype=np.float64)).all())
        clean = frame.loc[frame["condition_id"].eq("clean_reference"), feature_columns]
        constants = [column for column in feature_columns if clean[column].nunique(dropna=True) < 2]
        radiomics_summary[name] = {
            "rows": int(len(frame)),
            "feature_count": len(feature_columns),
            "all_finite": finite,
            "clean_constant_features": constants,
            "constant_disposition": "prespecified_fold_contained_constant_filter",
        }

    embedding_summary = {}
    for report in reports:
        path = root / str(report["artifact"]["path"])
        table = pq.read_table(
            path,
            filters=[("condition_id", "=", "clean_reference")],
            columns=[
                "representation_id",
                "dimension",
                "embedding_bytes",
                "finite",
            ],
        )
        frame = table.to_pandas()
        if not frame["finite"].all():
            raise RuntimeError(f"Nonfinite embedding flag in {path}")
        constant_dimensions = {}
        for representation_id, group in frame.groupby("representation_id", sort=True):
            dimension = int(group["dimension"].iloc[0])
            matrix = np.stack(
                [
                    decode_embedding(payload, dimension).astype(np.float32)
                    for payload in group["embedding_bytes"]
                ]
            )
            constant_dimensions[str(representation_id)] = int(np.sum(np.ptp(matrix, axis=0) == 0))
        embedding_summary[str(report["encoder"])] = {
            "clean_rows": int(len(frame)),
            "all_finite": True,
            "constant_dimensions": constant_dimensions,
            "constant_disposition": "prespecified_fold_contained_scaling_filter_if_any",
        }
    passed = bool(
        all(item["all_finite"] for item in radiomics_summary.values())
        and all(item["all_finite"] for item in embedding_summary.values())
    )
    return {
        "status": "pass" if passed else "fail",
        "radiomics": radiomics_summary,
        "embeddings": embedding_summary,
    }


def generate_phase5_data(root: Path) -> dict[str, Any]:
    started = time.perf_counter()
    config = load_phase5_config(root)
    validation = validate_phase5_config(root, config)
    manifest = load_label_blind_manifest(root, config)
    radiomics = _run_or_verify_radiomics(root, config)
    reports = [
        _run_or_verify_model(
            root=root,
            manifest=manifest,
            config=config,
            name=name,
        )
        for name in ("dinov2", "biomedclip", "efficientnet_b0")
    ]
    paired = _merge_status_artifacts(root, reports, radiomics)
    paired_path = root / str(paired["path"])
    coverage = _coverage_tables(root=root, config=config, status_path=paired_path)
    integrity = _feature_integrity(root=root, reports=reports, radiomics=radiomics)
    gate = bool(
        coverage["confirmatory_gate_passed"]
        and integrity["status"] == "pass"
        and radiomics["status"] == "pass"
        and all(report["status"] == "pass" for report in reports)
    )
    data = {
        "schema_version": 1,
        "extraction_version": "v1",
        "generated_at_utc": utc_now(),
        "status": "pass" if gate else "blocked",
        "phase5_gate_passed": gate,
        "phase6_clean_benchmark_authorized": gate,
        "diagnostic_performance_inspected": False,
        "external_datasets_opened": [],
        "validation": validation,
        "radiomics_report": radiomics,
        "encoder_reports": reports,
        "paired_extraction_index": paired,
        "coverage": coverage,
        "feature_integrity": integrity,
        "runtime_seconds": time.perf_counter() - started,
    }
    data_path = root / OUTPUT / "phase5_extraction_data_ready_v1.json"
    write_json(data, data_path)
    return {
        "status": data["status"],
        "phase5_gate_passed": gate,
        "phase6_clean_benchmark_authorized": gate,
        "data_ready_artifact": relative(data_path, root),
        "coverage": coverage,
        "runtime_seconds": data["runtime_seconds"],
    }


def _write_report(root: Path, data: dict[str, Any]) -> Path:
    radiomics = data["radiomics_report"]
    reports = data["encoder_reports"]
    coverage = data["coverage"]
    lines = [
        "# Paper 1 Phase 5 full immutable feature extraction report v1",
        "",
        f"Phase 5 gate: **{'PASSED' if data['phase5_gate_passed'] else 'BLOCKED'}**",
        "",
        f"- Source images: `{data['validation']['images']}`.",
        f"- Source cases: `{data['validation']['cases']}`.",
        f"- Paired extraction-status rows: `{coverage['status_rows']}`.",
        f"- Status counts: `{json.dumps(coverage['status_counts'], sort_keys=True)}`.",
        f"- Radiomics primary rows: `{radiomics['primary_artifact']['rows']}`.",
        f"- Radiomics shape-sensitivity rows: `{radiomics['shape_artifact']['rows']}`.",
        *[
            f"- {report['encoder']} embedding rows: `{report['artifact']['rows']}`."
            for report in reports
        ],
        "",
        "## Coverage",
        "",
        (
            "- Minimum confirmatory overall valid-case fraction: "
            f"`{coverage['minimum_confirmatory_overall_valid_case_fraction']:.6f}`."
        ),
        (
            "- Minimum confirmatory pathology-class valid-case fraction: "
            f"`{coverage['minimum_confirmatory_pathology_valid_case_fraction']:.6f}`."
        ),
        (
            "- Minimum confirmatory outer-test valid-case fraction: "
            f"`{coverage['minimum_confirmatory_outer_test_valid_case_fraction']:.6f}`."
        ),
        f"- Supporting combinations below 90%: `{coverage['supporting_omission_count']}`.",
        "",
        "## Decision",
        "",
        (
            "Phase 6 clean repeated nested benchmarking is authorized. Diagnostic "
            "performance was not inspected during Phase 5; external cohorts remain sealed."
            if data["phase5_gate_passed"]
            else "Phase 6 is not authorized; resolve the extraction or coverage gate first."
        ),
        "",
    ]
    path = root / OUTPUT / "phase5_extraction_report_v1.md"
    path.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    return path


def _artifact_paths(root: Path) -> list[Path]:
    paths = []
    for base in (
        root / "artifacts" / "features" / "phase5",
        root / "artifacts" / "embeddings" / "phase5",
    ):
        paths.extend(path for path in base.rglob("*") if path.is_file())
    return sorted(set(paths))


def write_phase5_index(
    *,
    root: Path,
    generated: Iterable[Path],
) -> tuple[Path, Path]:
    sources = [
        root / "configs" / "phase5_extraction.yaml",
        root / "configs" / "radiomics_normalization_sensitivity.yaml",
        root / "protocol" / "phase5_pre_extraction_clarification_v1.md",
        root / "environment" / "radiomics-requirements.txt",
        root / "environment" / "radiomics-lock.txt",
        root / "artifacts" / "provenance" / "phase4_source_evolution_v1.md",
        root / "src" / "bus_feature_reliability" / "phase4.py",
        root / "tests" / "test_phase2_integrity.py",
        root / "tests" / "test_phase3_integrity.py",
        root / "tests" / "test_phase4_integrity.py",
        root / "src" / "bus_feature_reliability" / "phase5_common.py",
        root / "src" / "bus_feature_reliability" / "phase5_models.py",
        root / "src" / "bus_feature_reliability" / "phase5.py",
        root / "scripts" / "run_phase5.py",
        root / "scripts" / "run_phase5_encoders.py",
        root / "scripts" / "run_phase5_radiomics.py",
        root / "scripts" / "update_phase5_notebook.py",
        root / "tests" / "test_phase5_integrity.py",
        root / "phase-5-task.md",
        root / "paper-1.md",
        root / "README.md",
        root / "notebooks" / "Do Stable Features Travel Study.ipynb",
    ]
    bound = [
        root / "artifacts" / "provenance" / "phase4_artifact_hashes_v1.csv",
        root / "artifacts" / "provenance" / "phase4_artifact_hashes_v1.sha256",
        root / "protocol" / "phase2_artifact_hashes_v1.csv",
        root / "protocol" / "phase2_artifact_hashes_v1.sha256",
        root / "splits" / "paper1_outer_inner_v2.parquet",
        root / "artifacts" / "perturbations" / "perturbation_recipe_registry_v1.csv",
    ]
    phase4_snapshot = sorted(
        path
        for path in (root / "artifacts" / "provenance" / "phase4_source_snapshot_v1").rglob("*")
        if path.is_file()
    )
    rows = []
    seen: set[Path] = set()
    for category, paths in (
        ("generated_phase5_artifact", generated),
        ("phase5_code_protocol_test", sources),
        ("bound_frozen_input", bound),
        ("preserved_phase4_source_snapshot", phase4_snapshot),
    ):
        for path in sorted(set(paths)):
            if path in seen or not path.is_file():
                continue
            seen.add(path)
            rows.append(
                {
                    "schema_version": 1,
                    "index_version": "v1",
                    "category": category,
                    **file_record(path, root),
                }
            )
    index_path = root / INDEX
    pd.DataFrame.from_records(rows).to_csv(
        index_path,
        index=False,
        lineterminator="\n",
    )
    sidecar = root / SIDECAR
    sidecar.write_text(
        f"{sha256_file(index_path)}  {index_path.name}\n",
        encoding="ascii",
        newline="\n",
    )
    return index_path, sidecar


def finalize_phase5(root: Path) -> dict[str, Any]:
    data_path = root / OUTPUT / "phase5_extraction_data_ready_v1.json"
    if not data_path.is_file():
        raise FileNotFoundError("Phase 5 data-ready artifact is missing.")
    data = json.loads(data_path.read_text(encoding="utf-8"))
    report = _write_report(root, data)
    gate = bool(data["phase5_gate_passed"])
    audit = {
        "schema_version": 1,
        "audit_version": "v1",
        "phase": "Phase 5",
        "status": "pass" if gate else "blocked",
        "phase5_gate_passed": gate,
        "phase6_clean_benchmark_authorized": gate,
        "diagnostic_performance_inspected": False,
        "external_dataset_access_authorized": False,
        "coverage": data["coverage"],
        "feature_integrity": data["feature_integrity"],
        "unresolved_issues": [] if gate else ["phase5_extraction_or_coverage_gate_failure"],
    }
    audit_path = root / OUTPUT / "phase5_audit_v1.json"
    write_json(audit, audit_path)
    generated = [*_artifact_paths(root), report, audit_path]
    index, sidecar = write_phase5_index(root=root, generated=generated)
    return {
        "status": audit["status"],
        "phase5_gate_passed": gate,
        "phase6_clean_benchmark_authorized": gate,
        "diagnostic_performance_inspected": False,
        "artifact_index_sha256": sha256_file(index),
        "artifact_index_sidecar": relative(sidecar, root),
        "verified_artifact_count": int(len(pd.read_csv(index))),
        "unresolved_issues": audit["unresolved_issues"],
    }


def verify_existing_phase5(root: Path) -> dict[str, Any]:
    index = root / INDEX
    sidecar = root / SIDECAR
    audit_path = root / OUTPUT / "phase5_audit_v1.json"
    if not index.is_file() or not sidecar.is_file() or not audit_path.is_file():
        raise FileNotFoundError("Frozen Phase 5 package is incomplete.")
    expected = sidecar.read_text(encoding="ascii").split()[0]
    observed = sha256_file(index)
    if observed != expected:
        raise RuntimeError("Phase 5 artifact-index sidecar mismatch.")
    table = pd.read_csv(index)
    source_snapshot = (
        root / "artifacts" / "provenance" / "phase5_source_snapshot_v1"
    )
    snapshot_count = 0
    for row in table.itertuples(index=False):
        historical_source = str(row.category) == "phase5_code_protocol_test"
        path = (
            source_snapshot / str(row.path)
            if historical_source
            else root / str(row.path)
        )
        if not path.is_file() or int(path.stat().st_size) != int(row.bytes):
            raise RuntimeError(f"Phase 5 indexed artifact missing or resized: {path}")
        if sha256_file(path) != str(row.sha256):
            raise RuntimeError(f"Phase 5 indexed artifact changed: {path}")
        snapshot_count += int(historical_source)
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    return {
        "status": "verified_existing_phase5",
        "phase5_gate_passed": bool(audit["phase5_gate_passed"]),
        "phase6_clean_benchmark_authorized": bool(audit["phase6_clean_benchmark_authorized"]),
        "diagnostic_performance_inspected": False,
        "artifact_index_sha256": observed,
        "verified_artifact_count": int(len(table)),
        "verified_snapshot_source_count": snapshot_count,
        "unresolved_issues": audit["unresolved_issues"],
    }


def run_phase5(
    root: Path,
    *,
    finalize_only: bool = False,
) -> dict[str, Any]:
    if (root / INDEX).is_file():
        return verify_existing_phase5(root)
    if finalize_only:
        return finalize_phase5(root)
    return generate_phase5_data(root)
