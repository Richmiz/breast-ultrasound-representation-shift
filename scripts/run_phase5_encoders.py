"""Extract or verify the three Phase 5 frozen-neural feature families."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

# See run_phase5.py: preload before pandas/Transformers on this Windows runtime.
if os.name == "nt":
    import sentencepiece  # noqa: F401

from bus_feature_reliability.phase5 import (
    _run_or_verify_model,
    validate_phase5_config,
)
from bus_feature_reliability.phase5_common import (
    load_label_blind_manifest,
    load_phase5_config,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
    )
    args = parser.parse_args()
    root = args.project_root.resolve()
    config = load_phase5_config(root)
    validation = validate_phase5_config(root, config)
    manifest = load_label_blind_manifest(root, config)
    reports = [
        _run_or_verify_model(
            root=root,
            manifest=manifest,
            config=config,
            name=name,
        )
        for name in ("dinov2", "biomedclip", "efficientnet_b0")
    ]
    result = {
        "status": "pass" if all(report["status"] == "pass" for report in reports) else "fail",
        "images": validation["images"],
        "encoders": [
            {
                "encoder": report["encoder"],
                "status": report["status"],
                "rows": report["artifact"]["rows"],
                "invalid": report["invalid_extractions"],
                "errors": report["error_extractions"],
                "peak_vram_allocated_bytes": report["peak_vram_allocated_bytes"],
            }
            for report in reports
        ],
    }
    print(json.dumps(result, indent=2))
    return 0 if result["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
