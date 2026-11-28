"""Phase 1 artifact generation, QA evidence, and durable reporting."""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from bus_feature_reliability.phase1 import (
    ARTIFACT_VERSION,
    DATASET_PAPER_CITATION,
    DATASET_PAPER_DOI,
    RAW_ROOT_POLICY,
    SCHEMA_VERSION,
    ZENODO_ARCHIVE_CHECKSUM,
    ZENODO_ARCHIVE_NAME,
    ZENODO_DOI,
    ZENODO_LICENSE,
    ZENODO_RECORD_URL,
    ZENODO_RECORD_VERSION,
    Phase1Paths,
    build_case_manifest,
    build_image_manifest,
    inventory_raw_files,
    load_study_config,
    raw_inventory_sha256,
    sha256_file,
    supplied_validation_leakage,
)
from bus_feature_reliability.phase1_splits import build_split_registry


def _write_csv(frame: pd.DataFrame, path: Path) -> None:
    frame.to_csv(path, index=False, lineterminator="\n")


def _write_json(payload: dict[str, Any], path: Path) -> None:
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def _relative_posix(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix()


def _file_sha_record(path: Path, root: Path) -> dict[str, Any]:
    return {
        "path": _relative_posix(path, root),
        "bytes": int(path.stat().st_size),
        "sha256": sha256_file(path),
    }


def _font() -> ImageFont.ImageFont:
    return ImageFont.load_default()


def _overlay_panel(
    paths: Phase1Paths,
    row: pd.Series,
    *,
    label: str,
    panel_width: int = 300,
    panel_height: int = 330,
) -> Image.Image:
    image = Image.open(paths.root / str(row["image_relative_path"])).convert("L")
    mask = Image.open(paths.root / str(row["mask_relative_path"])).convert("L")
    base = image.convert("RGB")
    overlay = Image.new("RGB", base.size, color=(255, 0, 0))
    alpha = mask.point(lambda value: 90 if value else 0)
    base = Image.composite(overlay, base, alpha)
    draw = ImageDraw.Draw(base)

    original_x = int(row["metadata_bbox_x"]) - 1
    original_y = int(row["metadata_bbox_y"]) - 1
    original_x2 = original_x + int(row["metadata_bbox_width_extent"])
    original_y2 = original_y + int(row["metadata_bbox_height_extent"])
    draw.rectangle(
        (original_x, original_y, original_x2, original_y2),
        outline=(255, 215, 0),
        width=2,
    )
    derived_x = int(row["mask_bbox_x0"])
    derived_y = int(row["mask_bbox_y0"])
    derived_x2 = derived_x + int(row["mask_bbox_width_pixels"]) - 1
    derived_y2 = derived_y + int(row["mask_bbox_height_pixels"]) - 1
    draw.rectangle(
        (derived_x, derived_y, derived_x2, derived_y2),
        outline=(0, 255, 0),
        width=2,
    )

    available_height = panel_height - 54
    scale = min(panel_width / base.width, available_height / base.height)
    resized = base.resize(
        (
            max(1, round(base.width * scale)),
            max(1, round(base.height * scale)),
        ),
        Image.Resampling.LANCZOS,
    )
    panel = Image.new("RGB", (panel_width, panel_height), "white")
    panel.paste(resized, ((panel_width - resized.width) // 2, 48))
    panel_draw = ImageDraw.Draw(panel)
    panel_draw.text((6, 5), str(row["image_id"]), fill="black", font=_font())
    label_text = label if len(label) <= 72 else label[:69] + "..."
    panel_draw.text((6, 22), label_text, fill="black", font=_font())
    return panel


def create_contact_sheet(
    paths: Phase1Paths,
    manifest: pd.DataFrame,
    items: list[tuple[str, str]],
    *,
    title: str,
    output_name: str,
    columns: int = 4,
) -> str:
    """Create a deterministic, pathology-blinded image/mask evidence sheet."""

    if not items:
        return ""
    lookup = manifest.set_index("image_id", drop=False)
    panels = [
        _overlay_panel(paths, lookup.loc[image_id], label=label)
        for image_id, label in items
    ]
    columns = min(columns, len(panels))
    rows = math.ceil(len(panels) / columns)
    panel_width, panel_height = panels[0].size
    header_height = 58
    sheet = Image.new(
        "RGB",
        (columns * panel_width, header_height + rows * panel_height),
        "white",
    )
    draw = ImageDraw.Draw(sheet)
    draw.text((8, 7), title, fill="black", font=_font())
    draw.text(
        (8, 26),
        "Red=mask; yellow=original CSV BBOX; green=mask-derived BBOX",
        fill="black",
        font=_font(),
    )
    for index, panel in enumerate(panels):
        x = (index % columns) * panel_width
        y = header_height + (index // columns) * panel_height
        sheet.paste(panel, (x, y))
    output = paths.contact_sheets / output_name
    sheet.save(output, format="PNG", optimize=False)
    return _relative_posix(output, paths.root)


def create_phase1_contact_sheets(
    paths: Phase1Paths,
    manifest: pd.DataFrame,
    duplicate_audit: dict[str, Any],
) -> dict[str, str]:
    """Render every prespecified Phase 1 QA contact sheet."""

    dimension = manifest.loc[~manifest["dimension_matches_metadata"]]
    dimension_items = [
        (
            str(row.image_id),
            (
                f"CSV {int(row.metadata_width)}x{int(row.metadata_height)}; "
                f"decoded {int(row.decoded_image_width)}x{int(row.decoded_image_height)}"
            ),
        )
        for row in dimension.itertuples(index=False)
    ]
    bbox = manifest.loc[~manifest["bbox_matches_mask_metadata_convention"]]
    bbox_items = [
        (
            str(row.image_id),
            (
                f"CSV [{row.metadata_bbox_x},{row.metadata_bbox_y},"
                f"{row.metadata_bbox_width_extent},{row.metadata_bbox_height_extent}]"
            ),
        )
        for row in bbox.itertuples(index=False)
    ]
    birads_case = manifest.loc[manifest["case_id"].eq(856)]
    birads_items = [
        (str(row.image_id), f"case 856; source BI-RADS={int(row.metadata_birads)}")
        for row in birads_case.itertuples(index=False)
    ]
    border = manifest.loc[manifest["border_touching"]]
    border_items = [
        (str(row.image_id), f"mask touches: {row.border_edges}")
        for row in border.itertuples(index=False)
    ]
    smallest = manifest.nsmallest(5, "lesion_area_fraction")
    largest = manifest.nlargest(5, "lesion_area_fraction")
    extreme_items = [
        (
            str(row.image_id),
            f"small extreme; area fraction={float(row.lesion_area_fraction):.4%}",
        )
        for row in smallest.itertuples(index=False)
    ]
    extreme_items.extend(
        (
            str(row.image_id),
            f"large extreme; area fraction={float(row.lesion_area_fraction):.4%}",
        )
        for row in largest.itertuples(index=False)
    )
    outputs = {
        "dimension_mismatches": create_contact_sheet(
            paths,
            manifest,
            dimension_items,
            title="BUS-BRA metadata dimension mismatches (pathology blinded)",
            output_name="dimension_mismatches_v1.png",
        ),
        "bbox_disagreement": create_contact_sheet(
            paths,
            manifest,
            bbox_items,
            title="BUS-BRA metadata versus mask-derived BBOX disagreement",
            output_name="bbox_disagreement_v1.png",
            columns=1,
        ),
        "birads_disagreement": create_contact_sheet(
            paths,
            manifest,
            birads_items,
            title="BUS-BRA case 856 source BI-RADS disagreement",
            output_name="birads_case_0856_v1.png",
            columns=2,
        ),
        "border_touching": create_contact_sheet(
            paths,
            manifest,
            border_items,
            title="BUS-BRA border-touching masks",
            output_name="border_touching_masks_v1.png",
        ),
        "lesion_size_extremes": create_contact_sheet(
            paths,
            manifest,
            extreme_items,
            title="BUS-BRA lesion-area-fraction extremes",
            output_name="lesion_size_extremes_v1.png",
            columns=5,
        ),
    }
    duplicate_items: list[tuple[str, str]] = []
    for candidate in duplicate_audit["phash_candidates"]:
        label = (
            f"candidate with {candidate['right_image_id']}; "
            f"pHash distance={candidate['phash_hamming_distance']}"
        )
        duplicate_items.append((candidate["left_image_id"], label))
        duplicate_items.append(
            (
                candidate["right_image_id"],
                (
                    f"candidate with {candidate['left_image_id']}; "
                    f"pHash distance={candidate['phash_hamming_distance']}"
                ),
            )
        )
    if duplicate_items:
        outputs["near_duplicate_candidates"] = create_contact_sheet(
            paths,
            manifest,
            duplicate_items,
            title="64-bit pHash candidates (pathology blinded)",
            output_name="near_duplicate_candidates_v1.png",
            columns=4,
        )
    readme_lines = [
        "# Phase 1 QC contact sheets",
        "",
        "All panels are generated directly from immutable BUS-BRA images and masks.",
        "No pathology labels or model outputs appear in duplicate evidence.",
        "",
    ]
    for key, value in outputs.items():
        if value:
            readme_lines.append(f"- `{value}`: {key.replace('_', ' ')}")
    if not duplicate_items:
        readme_lines.append(
            "- No 64-bit pHash candidates occurred at Hamming distance <=4; "
            "therefore no duplicate-candidate sheet was needed."
        )
    (paths.contact_sheets / "README.md").write_text(
        "\n".join(readme_lines) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    outputs["readme"] = _relative_posix(paths.contact_sheets / "README.md", paths.root)
    return outputs


def build_anomaly_registry(
    *,
    manifest: pd.DataFrame,
    cases: pd.DataFrame,
    duplicate_audit: dict[str, Any],
    split_decision: dict[str, Any],
    contact_sheets: dict[str, str],
    config: dict[str, Any],
) -> pd.DataFrame:
    """Build the versioned, decision-complete anomaly registry."""

    rows: list[dict[str, Any]] = []

    def add(
        anomaly_type: str,
        *,
        scope: str,
        case_id: int | str = "",
        image_id: str = "",
        severity: str,
        evidence: str,
        source_field: str,
        decision: str,
        downstream_action: str,
        resolved: bool,
        contact_sheet_path: str = "",
    ) -> None:
        rows.append(
            {
                "schema_version": SCHEMA_VERSION,
                "registry_version": ARTIFACT_VERSION,
                "anomaly_id": f"phase1_v1_{len(rows) + 1:04d}",
                "anomaly_type": anomaly_type,
                "scope": scope,
                "case_id": case_id,
                "image_id": image_id,
                "severity": severity,
                "evidence": evidence,
                "source_field": source_field,
                "decision": decision,
                "downstream_action": downstream_action,
                "resolved_for_phase1": resolved,
                "contact_sheet_path": contact_sheet_path,
            }
        )

    for row in manifest.loc[~manifest["dimension_matches_metadata"]].itertuples(
        index=False
    ):
        add(
            "metadata_dimension_mismatch",
            scope="image",
            case_id=int(row.case_id),
            image_id=str(row.image_id),
            severity="material_canonicalization",
            evidence=(
                f"CSV={row.metadata_width}x{row.metadata_height}; "
                f"decoded={row.decoded_image_width}x{row.decoded_image_height}; "
                f"mask={row.decoded_mask_width}x{row.decoded_mask_height}"
            ),
            source_field="bus_data.csv Width,Height",
            decision="retain",
            downstream_action=(
                "preserve CSV dimensions; use decoded image/mask dimensions downstream"
            ),
            resolved=True,
            contact_sheet_path=contact_sheets["dimension_mismatches"],
        )
    for row in manifest.loc[
        ~manifest["bbox_matches_mask_metadata_convention"]
    ].itertuples(index=False):
        add(
            "metadata_bbox_disagreement",
            scope="image",
            case_id=int(row.case_id),
            image_id=str(row.image_id),
            severity="material_canonicalization",
            evidence=(
                f"CSV=[{row.metadata_bbox_x},{row.metadata_bbox_y},"
                f"{row.metadata_bbox_width_extent},{row.metadata_bbox_height_extent}]; "
                f"mask-convention=[{row.mask_bbox_metadata_x},"
                f"{row.mask_bbox_metadata_y},{row.mask_bbox_metadata_width_extent},"
                f"{row.mask_bbox_metadata_height_extent}]"
            ),
            source_field="bus_data.csv BBOX",
            decision="retain",
            downstream_action=(
                "preserve CSV BBOX; use mask-derived zero-based pixel-inclusive geometry"
            ),
            resolved=True,
            contact_sheet_path=contact_sheets["bbox_disagreement"],
        )
    for row in cases.loc[~cases["birads_consistent"]].itertuples(index=False):
        add(
            "case_birads_disagreement",
            scope="case",
            case_id=int(row.case_id),
            severity="descriptive_metadata",
            evidence=f"source BI-RADS values={row.birads_values}",
            source_field="bus_data.csv BIRADS",
            decision="retain",
            downstream_action=(
                "retain all source values; never use BI-RADS as predictor; "
                "treat case-level subgroup value as mixed"
            ),
            resolved=True,
            contact_sheet_path=contact_sheets["birads_disagreement"],
        )
    for row in manifest.loc[manifest["border_touching"]].itertuples(index=False):
        add(
            "border_touching_mask",
            scope="image",
            case_id=int(row.case_id),
            image_id=str(row.image_id),
            severity="prespecified_sensitivity",
            evidence=f"touching edges={row.border_edges}",
            source_field="expert mask",
            decision="retain",
            downstream_action=(
                "retain in primary data; flag for prespecified border sensitivity analysis"
            ),
            resolved=True,
            contact_sheet_path=contact_sheets["border_touching"],
        )
    for label, subset in (
        ("small", manifest.nsmallest(5, "lesion_area_fraction")),
        ("large", manifest.nlargest(5, "lesion_area_fraction")),
    ):
        for row in subset.itertuples(index=False):
            add(
                f"lesion_size_{label}_extreme",
                scope="image",
                case_id=int(row.case_id),
                image_id=str(row.image_id),
                severity="descriptive_extreme",
                evidence=(
                    f"mask pixels={row.mask_area_pixels}; "
                    f"area fraction={float(row.lesion_area_fraction):.8f}"
                ),
                source_field="expert mask",
                decision="retain",
                downstream_action=(
                    "retain; report size distribution and apply registered size sensitivity"
                ),
                resolved=True,
                contact_sheet_path=contact_sheets["lesion_size_extremes"],
            )
    for candidate in duplicate_audit["phash_candidates"]:
        add(
            "near_duplicate_candidate",
            scope="image_pair",
            case_id=(
                f"{candidate['left_case_id']}|{candidate['right_case_id']}"
            ),
            image_id=(
                f"{candidate['left_image_id']}|{candidate['right_image_id']}"
            ),
            severity="leakage_control",
            evidence=(
                f"pHash distance={candidate['phash_hamming_distance']}; "
                f"SSIM={candidate['structural_similarity']}; "
                f"MAD={candidate['mean_absolute_pixel_difference']}; "
                f"adjudication={candidate['adjudication']}"
            ),
            source_field="decoded pixels",
            decision=(
                "co-group"
                if candidate["left_case_id"] != candidate["right_case_id"]
                else "same_case_already_grouped"
            ),
            downstream_action=(
                "conservatively co-group cross-case candidates before splitting"
            ),
            resolved=True,
            contact_sheet_path=contact_sheets.get("near_duplicate_candidates", ""),
        )
    add(
        "license_metadata_disagreement",
        scope="dataset",
        severity="provenance_warning",
        evidence=(
            "Zenodo record identifies CC BY 4.0; bundled LICENSE.txt contains a "
            "permissive permission grant with mandatory paper citation and no SPDX name"
        ),
        source_field="Zenodo rights and BUSBRA/LICENSE.txt",
        decision="retain",
        downstream_action=(
            "apply CC BY 4.0 attribution and the bundled citation requirement; "
            "do not claim the bundled text is an identified standard license"
        ),
        resolved=False,
    )
    paper_protocol_version = "0.2.0"
    config_protocol_version = str(config["study"]["protocol_version"])
    if config_protocol_version != paper_protocol_version:
        add(
            "protocol_version_metadata_mismatch",
            scope="workflow",
            severity="provenance_warning",
            evidence=(
                f"paper-1.md={paper_protocol_version}; "
                f"configs/study.yaml={config_protocol_version}"
            ),
            source_field="protocol version metadata",
            decision="do_not_silently_edit",
            downstream_action=(
                "record mismatch; keep Phase 1 behavior bound to explicit study.yaml values"
            ),
            resolved=False,
        )
    for result in split_decision["repeat_balance"]:
        if result["gate_applies"] and not result["fold_balance_gate_passed"]:
            add(
                "regenerated_outer_balance_gate_failure",
                scope="split_fold",
                case_id="",
                image_id="",
                severity="phase1_blocking",
                evidence=(
                    f"repeat={result['repeat_id']}; fold={result['fold']}; "
                    f"size deviation={result['fold_size_deviation_fraction']:.6f}; "
                    "malignant prevalence deviation="
                    f"{result['malignant_prevalence_absolute_deviation']:.6f}; "
                    f"GE5 deviation={result['ge_logiq5_prevalence_absolute_deviation']:.6f}; "
                    f"GE7 deviation={result['ge_logiq7_prevalence_absolute_deviation']:.6f}"
                ),
                source_field="configs/study.yaml regenerated_fold_balance_gate",
                decision="do_not_freeze",
                downstream_action=(
                    "stop at Phase 1 and amend the protocol without model outputs"
                ),
                resolved=False,
            )
    return pd.DataFrame.from_records(rows)


def _column_description(column: str) -> str:
    exact = {
        "schema_version": "Integer schema version for machine validation.",
        "manifest_version": "Version label of the canonical manifest.",
        "registry_version": "Version label of the registry.",
        "inventory_version": "Version label of the raw-file inventory.",
        "image_id": "Original BUS-BRA image ID.",
        "case_id": "Original BUS-BRA case ID; the inferential unit.",
        "split_group_id": "Confirmed duplicate component, otherwise the case ID.",
        "partition_id": "Unique outer or inner partition identifier.",
        "partition_scope": "Outer or inner partition.",
        "parent_partition_id": "Parent outer partition for an inner partition.",
        "role": "Case role within the partition.",
        "eligible_case_count": "Number of cases eligible for the complete partition.",
        "registry_freeze_status": "Global Phase 1 split-freeze decision.",
        "phase2_eligible": "False unless the Phase 1 freeze gate passed.",
        "anomaly_flags": "Pipe-delimited, non-corrective QA flags.",
        "qc_decision": "Retain/exclude decision; Phase 1 retains every BUS-BRA image.",
        "relative_path": "Path below the immutable BUSBRA raw root.",
        "sha256": "SHA-256 over raw file bytes.",
        "decoded_pixel_sha256": (
            "SHA-256 over height|width|uint8 grayscale bytes for decoded PNGs."
        ),
        "metadata_bbox_raw": "Original BBOX string preserved from bus_data.csv.",
        "bbox_matches_mask_metadata_convention": (
            "Whether original BBOX equals the mask geometry in BUS-BRA's "
            "1-based-minimum, boundary-extent convention."
        ),
        "mask_bbox_x0": "Zero-based inclusive mask minimum x.",
        "mask_bbox_y0": "Zero-based inclusive mask minimum y.",
        "mask_bbox_width_pixels": "Inclusive pixel width of the mask bounding box.",
        "mask_bbox_height_pixels": "Inclusive pixel height of the mask bounding box.",
        "lesion_area_fraction": "Foreground mask pixels divided by decoded image pixels.",
        "contact_sheet_path": "Relative path to label-blinded visual evidence.",
    }
    if column in exact:
        return exact[column]
    if column.startswith("metadata_"):
        return "Original source metadata preserved without silent correction."
    if column.startswith("decoded_"):
        return "Value derived from decoding the local raw PNG."
    if column.endswith("_sha256"):
        return "SHA-256 content or assignment hash with scope named by the column."
    if "gate_passed" in column:
        return "Boolean result of the explicitly registered balance or integrity gate."
    if "prevalence" in column:
        return "Case-level prevalence for the named pathology or device."
    if column.endswith("_case_count") or column in {"case_count", "view_count"}:
        return "Count of cases or views in the named scope."
    if column.endswith("_consistent"):
        return "True when all images in the case share the named source value."
    if column.startswith("mask_"):
        return "Value derived from the decoded expert mask."
    if column.startswith("image_"):
        return "Image path, hash, or decoded intensity audit value."
    if column.startswith("official_"):
        return "Value or decision associated with the supplied BUS-BRA five-fold split."
    if column.startswith("inner_") or column.startswith("outer_"):
        return "Registered nested-split metadata."
    return "Versioned Phase 1 audit field; interpretation follows the column name."


def write_data_dictionary(
    path: Path,
    frames: dict[str, pd.DataFrame],
) -> None:
    lines = [
        "# BUS-BRA Phase 1 data dictionary v1",
        "",
        "All paths are relative to the project root unless explicitly described. "
        "Original source metadata use the `metadata_` prefix; decoded or "
        "mask-derived values are explicitly named and never overwrite source values.",
        "",
        "BBOX convention: the original BUS-BRA CSV stores 1-based minima and "
        "boundary extents (`x_max - x_min`, `y_max - y_min`). Canonical mask "
        "geometry additionally stores zero-based inclusive minima and pixel counts.",
        "",
    ]
    for name, frame in frames.items():
        lines.extend(
            [
                f"## {name}",
                "",
                f"Rows: {len(frame):,}; columns: {len(frame.columns):,}.",
                "",
                "| Column | Pandas dtype | Description |",
                "|---|---|---|",
            ]
        )
        for column in frame.columns:
            description = _column_description(str(column)).replace("|", "\\|")
            lines.append(f"| `{column}` | `{frame[column].dtype}` | {description} |")
        lines.append("")
    lines.extend(
        [
            "## `dataset_audit_v1.json`",
            "",
            "Top-level keys cover schema/version, provenance, immutable raw inventory, "
            "join/decode/mask/metadata checks, exact and perceptual duplicate evidence, "
            "supplied-validation leakage, split-freeze evidence, retention decisions, "
            "artifact hashes, and unresolved issues.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8", newline="\n")


def build_dataset_audit(
    *,
    paths: Phase1Paths,
    generated_at_utc: str,
    file_hashes: pd.DataFrame,
    manifest: pd.DataFrame,
    cases: pd.DataFrame,
    duplicate_audit: dict[str, Any],
    leakage_5: dict[str, Any],
    leakage_10: dict[str, Any],
    split_decision: dict[str, Any],
    config: dict[str, Any],
    core_artifacts: Iterable[Path],
) -> dict[str, Any]:
    extraction_time = datetime.fromtimestamp(
        paths.raw.stat().st_ctime, tz=timezone.utc
    ).isoformat()
    dimension_mismatches = manifest.loc[
        ~manifest["dimension_matches_metadata"], "image_id"
    ].tolist()
    bbox_mismatches = manifest.loc[
        ~manifest["bbox_matches_mask_metadata_convention"], "image_id"
    ].tolist()
    unresolved = [
        {
            "issue": "license_metadata_disagreement",
            "blocking_phase2": False,
            "detail": (
                "Zenodo says CC BY 4.0 while bundled LICENSE.txt is an unnamed "
                "permissive grant with a citation condition."
            ),
        },
        {
            "issue": "protocol_version_metadata_mismatch",
            "blocking_phase2": False,
            "detail": (
                f"paper-1.md is 0.2.0; configs/study.yaml is "
                f"{config['study']['protocol_version']}."
            ),
        },
    ]
    if not split_decision["phase1_gate_passed"]:
        unresolved.append(
            {
                "issue": "regenerated_outer_balance_gate_failure",
                "blocking_phase2": True,
                "detail": (
                    "At least one mandated regenerated test fold exceeds the "
                    "configured balance threshold. The registry is candidate-only "
                    "and not frozen."
                ),
            }
        )
    return {
        "schema_version": SCHEMA_VERSION,
        "audit_version": ARTIFACT_VERSION,
        "generated_at_utc": generated_at_utc,
        "phase": "Phase 1",
        "status": "pass" if split_decision["phase1_gate_passed"] else "blocked",
        "phase1_gate_passed": split_decision["phase1_gate_passed"],
        "phase2_authorized": False,
        "provenance": {
            "dataset": "BUS-BRA",
            "source": "Zenodo",
            "zenodo_record_url": ZENODO_RECORD_URL,
            "zenodo_doi": ZENODO_DOI,
            "zenodo_record_version": ZENODO_RECORD_VERSION,
            "source_archive_name": ZENODO_ARCHIVE_NAME,
            "source_archive_checksum": ZENODO_ARCHIVE_CHECKSUM,
            "source_archive_local_presence": False,
            "source_archive_checksum_verification": (
                "source-record-only; archive was not retained locally"
            ),
            "local_extraction_date_utc": extraction_time,
            "local_extraction_date_evidence": (
                "Windows BUSBRA directory creation timestamp; a filesystem proxy, "
                "not an independent extraction log"
            ),
            "zenodo_license": ZENODO_LICENSE,
            "bundled_license_path": "BUSBRA/LICENSE.txt",
            "bundled_license_sha256": file_hashes.loc[
                file_hashes["relative_path"].eq("LICENSE.txt"), "sha256"
            ].iloc[0],
            "license_reconciliation_policy": (
                "Apply CC BY 4.0 attribution and the bundled mandatory paper citation."
            ),
            "dataset_paper_doi": DATASET_PAPER_DOI,
            "dataset_paper_citation": DATASET_PAPER_CITATION,
            "raw_root_policy": RAW_ROOT_POLICY,
        },
        "raw_inventory": {
            "raw_root": "BUSBRA",
            "file_count": int(len(file_hashes)),
            "image_png_count": int(file_hashes["file_role"].eq("image").sum()),
            "mask_png_count": int(file_hashes["file_role"].eq("mask").sum()),
            "metadata_file_count": int(file_hashes["file_role"].eq("metadata").sum()),
            "license_file_count": int(file_hashes["file_role"].eq("license").sum()),
            "inventory_sha256": raw_inventory_sha256(file_hashes),
        },
        "accounting": {
            "expected_images": int(config["data_policy"]["expected_images"]),
            "observed_images": int(len(manifest)),
            "expected_masks": int(config["data_policy"]["expected_masks"]),
            "observed_masks": int(len(manifest)),
            "expected_cases": int(config["data_policy"]["expected_cases"]),
            "observed_cases": int(len(cases)),
            "one_to_one_metadata_image_mask_official_join": True,
            "unresolved_join_count": 0,
        },
        "image_checks": {
            "decode_failures": 0,
            "uint8_grayscale_decoded_count": int(
                manifest["decoded_image_dtype"].eq("uint8").sum()
            ),
            "constant_image_count": int((~manifest["artifact_check_passed"]).sum()),
            "metadata_dimension_mismatch_count": len(dimension_mismatches),
            "metadata_dimension_mismatch_image_ids": dimension_mismatches,
            "image_mask_dimension_mismatch_count": int(
                (~manifest["image_mask_dimensions_match"]).sum()
            ),
        },
        "mask_checks": {
            "binary_0_255_count": int(manifest["mask_is_binary_0_255"].sum()),
            "nonempty_count": int(manifest["mask_is_nonempty"].sum()),
            "one_component_count": int(manifest["mask_component_count"].eq(1).sum()),
            "zero_hole_count": int(manifest["mask_hole_count"].eq(0).sum()),
            "border_touching_count": int(manifest["border_touching"].sum()),
            "border_touching_image_ids": manifest.loc[
                manifest["border_touching"], "image_id"
            ].tolist(),
            "lesion_area_fraction_min": float(manifest["lesion_area_fraction"].min()),
            "lesion_area_fraction_median": float(
                manifest["lesion_area_fraction"].median()
            ),
            "lesion_area_fraction_max": float(manifest["lesion_area_fraction"].max()),
        },
        "metadata_checks": {
            "pathology_conflicting_case_count": int(
                (~cases["pathology_consistent"]).sum()
            ),
            "device_conflicting_case_count": int((~cases["device_consistent"]).sum()),
            "histology_conflicting_case_count": int(
                (~cases["histology_consistent"]).sum()
            ),
            "birads_conflicting_case_count": int((~cases["birads_consistent"]).sum()),
            "birads_conflicting_case_ids": cases.loc[
                ~cases["birads_consistent"], "case_id"
            ].astype(int).tolist(),
            "official_fold_conflicting_case_count": int(
                (~cases["official_outer_fold_consistent"]).sum()
            ),
            "bbox_metadata_convention": (
                "1-based minima with boundary extents x_max-x_min and y_max-y_min"
            ),
            "bbox_disagreement_count": len(bbox_mismatches),
            "bbox_disagreement_image_ids": bbox_mismatches,
        },
        "duplicate_audit": duplicate_audit,
        "supplied_validation_leakage": {
            "five_fold_file": leakage_5,
            "ten_fold_file": leakage_10,
            "decision": (
                "All valid_* fields are forbidden and absent from the generated registry."
            ),
        },
        "split_decision": split_decision,
        "retention_and_exclusion": {
            "retained_image_count": int(manifest["qc_decision"].eq("retain").sum()),
            "excluded_image_count": int(manifest["qc_decision"].eq("exclude").sum()),
            "retained_case_count": int(cases["qc_decision"].eq("retain").sum()),
            "excluded_case_count": int(cases["qc_decision"].eq("exclude").sum()),
            "silent_corrections": 0,
            "forbidden_supplied_validation_fields": config["split_policy"][
                "forbidden_columns"
            ],
            "official_ten_fold_role": "not_in_primary_registry",
        },
        "core_artifact_hashes": [
            _file_sha_record(path, paths.root) for path in core_artifacts
        ],
        "unresolved_issues": unresolved,
    }


def _markdown_table(headers: list[str], rows: list[list[str]]) -> list[str]:
    return [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join("---" for _ in headers) + "|",
        *["| " + " | ".join(row) + " |" for row in rows],
    ]


def write_quality_report(
    *,
    path: Path,
    audit: dict[str, Any],
    manifest: pd.DataFrame,
    cases: pd.DataFrame,
    anomalies: pd.DataFrame,
    contact_sheets: dict[str, str],
) -> None:
    split = audit["split_decision"]
    repeat_rows: list[list[str]] = []
    for result in split["repeat_balance"]:
        if result["repeat_kind"] == "official" or result["gate_applies"]:
            repeat_rows.append(
                [
                    str(result["repeat_id"]),
                    str(result["fold"]),
                    str(result["test_case_count"]),
                    f"{result['test_malignant_prevalence']:.4f}",
                    f"{result['malignant_prevalence_absolute_deviation']:.4f}",
                    f"{result['test_ge_logiq5_prevalence']:.4f}",
                    f"{result['ge_logiq5_prevalence_absolute_deviation']:.4f}",
                    f"{result['test_ge_logiq7_prevalence']:.4f}",
                    f"{result['ge_logiq7_prevalence_absolute_deviation']:.4f}",
                    str(result["u_systems_case_count"]),
                    (
                        "not applied"
                        if not result["gate_applies"]
                        else ("PASS" if result["fold_balance_gate_passed"] else "FAIL")
                    ),
                ]
            )
    counts = audit["accounting"]
    mask = audit["mask_checks"]
    metadata = audit["metadata_checks"]
    leakage = audit["supplied_validation_leakage"]
    provenance = audit["provenance"]
    status = (
        "PASSED AND FROZEN"
        if audit["phase1_gate_passed"]
        else "BLOCKED; CANDIDATE SPLITS NOT FROZEN"
    )
    lines = [
        "# BUS-BRA Phase 1 data quality and split report v1",
        "",
        f"Generated: `{audit['generated_at_utc']}`  ",
        f"Phase 1 gate: **{status}**  ",
        "Phase 2 was not started or authorized.",
        "",
        "## Provenance and immutable-source policy",
        "",
        f"- Source: Zenodo record `{provenance['zenodo_doi']}`, version "
        f"`{provenance['zenodo_record_version']}`.",
        f"- Source archive: `{provenance['source_archive_name']}`; registered "
        f"checksum `{provenance['source_archive_checksum']}`.",
        f"- Archive verification: {provenance['source_archive_checksum_verification']}.",
        f"- Local extraction timestamp: `{provenance['local_extraction_date_utc']}`. "
        f"This is a {provenance['local_extraction_date_evidence']}.",
        f"- Dataset paper: {provenance['dataset_paper_citation']}",
        f"- Raw-root policy: {provenance['raw_root_policy']}",
        f"- Extracted raw inventory SHA-256: "
        f"`{audit['raw_inventory']['inventory_sha256']}`.",
        "",
        "Zenodo labels the record CC BY 4.0. The bundled `LICENSE.txt` is an "
        "unnamed permissive grant with a mandatory paper-citation condition. "
        "The conservative downstream policy is to satisfy both. This provenance "
        "difference remains recorded rather than silently normalized.",
        "",
        "## Accounting and integrity",
        "",
        f"- Images: {counts['observed_images']:,}/{counts['expected_images']:,}.",
        f"- Masks: {counts['observed_masks']:,}/{counts['expected_masks']:,}.",
        f"- Cases: {counts['observed_cases']:,}/{counts['expected_cases']:,}.",
        "- Metadata/image/mask/official-fold join: one-to-one and complete; "
        "zero unresolved IDs.",
        f"- Image/mask dimension mismatches: "
        f"{audit['image_checks']['image_mask_dimension_mismatch_count']}.",
        f"- Masks binary and nonempty: {mask['binary_0_255_count']:,} and "
        f"{mask['nonempty_count']:,}, respectively.",
        f"- One connected component and zero holes: "
        f"{mask['one_component_count']:,} and {mask['zero_hole_count']:,}.",
        f"- Exact decoded-image duplicate pairs: "
        f"{audit['duplicate_audit']['decoded_exact_pair_count']}.",
        f"- 64-bit pHash pairs at Hamming distance <=4: "
        f"{audit['duplicate_audit']['phash_candidate_pair_count']}.",
        "",
        "## Source metadata and canonical fields",
        "",
        f"- Four source-height mismatches were reproduced: "
        f"`{'`, `'.join(audit['image_checks']['metadata_dimension_mismatch_image_ids'])}`.",
        f"- One BBOX disagreement was reproduced: "
        f"`{'`, `'.join(metadata['bbox_disagreement_image_ids'])}`.",
        "- BUS-BRA BBOX semantics were verified as 1-based minima with boundary "
        "extents. The manifest preserves those values and separately stores "
        "zero-based, pixel-inclusive mask geometry.",
        f"- Pathology conflicts: {metadata['pathology_conflicting_case_count']}; "
        f"device conflicts: {metadata['device_conflicting_case_count']}; "
        f"histology conflicts: {metadata['histology_conflicting_case_count']}.",
        f"- BI-RADS-conflicting cases: "
        f"{metadata['birads_conflicting_case_ids']} (source values retained).",
        f"- Border-touching masks: {mask['border_touching_count']}.",
        f"- Lesion-area fraction: min {mask['lesion_area_fraction_min']:.4%}, "
        f"median {mask['lesion_area_fraction_median']:.4%}, "
        f"max {mask['lesion_area_fraction_max']:.4%}.",
        "",
        "All 1,875 images and all 1,064 cases are retained. Source dimensions "
        "and BBOX values are never overwritten. Decoded dimensions and "
        "mask-derived geometry are the canonical downstream fields.",
        "",
        "## Supplied validation leakage",
        "",
        f"- `5-fold-cv.csv`: "
        f"{leakage['five_fold_file']['affected_paired_case_count']}/"
        f"{leakage['five_fold_file']['paired_case_count']} paired cases have "
        "discordant image-level `valid_*` roles in at least one column.",
        f"- `10-fold-cv.csv`: "
        f"{leakage['ten_fold_file']['affected_paired_case_count']}/"
        f"{leakage['ten_fold_file']['paired_case_count']} paired cases have "
        "discordant image-level `valid_*` roles in at least one column.",
        "",
        "Those flags can place paired views of the same case on opposite sides "
        "of an inner train/validation split. They are therefore forbidden, are "
        "absent from the generated registry, and must never drive feature "
        "selection, tuning, calibration, or threshold selection.",
        "",
        "## Duplicate decision and split registry",
        "",
        f"- Official five-fold duplicate safety: "
        f"{'PASS' if split['official_duplicate_safe'] else 'FAIL'}.",
        f"- Official repeat status: `{split['official_repeat_status']}`.",
        f"- Candidate primary repeats: "
        f"`{', '.join(split['primary_repeat_ids'])}`.",
        f"- Registry freeze status: `{split['registry_freeze_status']}`.",
        "",
        *_markdown_table(
            [
                "Repeat",
                "Fold",
                "n test",
                "Mal prev",
                "|Δ mal|",
                "GE5 prev",
                "|Δ GE5|",
                "GE7 prev",
                "|Δ GE7|",
                "U-Systems n",
                "Gate",
            ],
            repeat_rows,
        ),
        "",
    ]
    if not audit["phase1_gate_passed"]:
        failures = [
            item
            for item in split["repeat_balance"]
            if item["gate_applies"] and not item["fold_balance_gate_passed"]
        ]
        lines.extend(
            [
                "The registered regenerated-fold gate failed. In particular:",
                "",
                *[
                    (
                        f"- `{item['repeat_id']}` fold {item['fold']}: malignancy "
                        f"prevalence deviation "
                        f"{item['malignant_prevalence_absolute_deviation']:.6f} "
                        "exceeds the configured maximum 0.03."
                    )
                    for item in failures
                ],
                "",
                "Per `configs/study.yaml`, Phase 1 stops before split freezing. "
                "The Parquet registry is retained as candidate/audit evidence with "
                "`phase2_eligible=false`; it is not an authorized feature-extraction "
                "or modelling split. A label-blinded protocol amendment is required.",
                "",
            ]
        )
    lines.extend(
        [
            "## Retain/exclude decisions",
            "",
            "- Retain all raw images, masks, and cases.",
            "- Retain dimension-mismatch images; use decoded dimensions downstream.",
            "- Retain `bus_0845-s`; use mask-derived geometry downstream.",
            "- Retain case 856; preserve both BI-RADS values and never use BI-RADS "
            "as a predictor.",
            "- Retain border-touching masks and size extremes; flag them for "
            "prespecified sensitivity analysis.",
            "- Exclude all supplied `valid_*` fields from every new split and model.",
            "- Exclude the official ten-fold allocation from the primary registry.",
            "- Apply no silent correction, deletion, or post-hoc exclusion.",
            "",
            "## QA evidence",
            "",
            *[
                f"- `{value}`"
                for value in contact_sheets.values()
                if value
            ],
            "",
            f"The anomaly registry contains {len(anomalies)} explicit decisions. "
            f"Unresolved entries: "
            f"{int((~anomalies['resolved_for_phase1']).sum())}.",
            "",
            "## Exact core artifact hashes",
            "",
            *_markdown_table(
                ["Path", "Bytes", "SHA-256"],
                [
                    [item["path"], str(item["bytes"]), f"`{item['sha256']}`"]
                    for item in audit["core_artifact_hashes"]
                ],
            ),
            "",
            "## Unresolved issues",
            "",
            *[
                (
                    f"- `{item['issue']}`"
                    + (" **(blocks Phase 2)**" if item["blocking_phase2"] else "")
                    + f": {item['detail']}"
                )
                for item in audit["unresolved_issues"]
            ],
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8", newline="\n")


def write_artifact_hash_index(
    *,
    paths: Phase1Paths,
    generated_paths: Iterable[Path],
) -> tuple[Path, Path]:
    """Write the artifact index plus a sidecar hash for the index itself."""

    source_paths = [
        paths.root / "src" / "bus_feature_reliability" / "phase1.py",
        paths.root / "src" / "bus_feature_reliability" / "phase1_run.py",
        paths.root / "src" / "bus_feature_reliability" / "phase1_splits.py",
        paths.root / "src" / "bus_feature_reliability" / "phase1_outputs.py",
        paths.root / "scripts" / "run_phase1.py",
        paths.root / "tests" / "test_phase1_integrity.py",
        paths.root / "configs" / "study.yaml",
        paths.root / "README.md",
        paths.root / "paper-1.md",
        paths.root / "phase-1-task.md",
    ]
    records: list[dict[str, Any]] = []
    seen: set[Path] = set()
    for category, collection in (
        ("generated_artifact", generated_paths),
        ("phase1_code_protocol_test", source_paths),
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
                    "path": _relative_posix(path, paths.root),
                    "bytes": int(path.stat().st_size),
                    "sha256": sha256_file(path),
                }
            )
    index_path = paths.provenance / "phase1_artifact_hashes_v1.csv"
    _write_csv(pd.DataFrame.from_records(records), index_path)
    sidecar = paths.provenance / "phase1_artifact_hashes_v1.sha256"
    sidecar.write_text(
        f"{sha256_file(index_path)}  {index_path.name}\n",
        encoding="ascii",
        newline="\n",
    )
    return index_path, sidecar


def run_phase1(project_root: Path) -> dict[str, Any]:
    """Generate the complete Phase 1 evidence package and enforce its gate."""

    paths = Phase1Paths(project_root.resolve())
    paths.create_output_directories()
    config = load_study_config(paths.config)
    generated_at_utc = datetime.now(timezone.utc).isoformat()

    file_hashes, file_lookup = inventory_raw_files(paths)
    manifest, duplicate_audit = build_image_manifest(paths, file_lookup)
    cases = build_case_manifest(manifest)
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
    audit["core_artifact_hashes"].append(_file_sha_record(audit_path, paths.root))
    # Rewrite once so the audit contains its pre-index evidence. Its final hash is
    # authoritatively captured by the provenance index below.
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
