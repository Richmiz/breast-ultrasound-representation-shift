"""Generate BUS-BRA Phase 1 provenance, QA, and split artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from bus_feature_reliability.phase1_run import run_phase1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Project root containing BUSBRA/, configs/, data/, artifacts/, and splits/.",
    )
    parser.add_argument(
        "--allow-blocked-gate",
        action="store_true",
        help=(
            "Return exit code 0 after writing audit evidence even when the Phase 1 "
            "split-freeze gate is blocked. The registry remains phase2_eligible=false."
        ),
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    project_root = args.project_root.resolve()
    historical_index = project_root / "artifacts" / "provenance" / "phase1_artifact_hashes_v1.csv"
    if historical_index.exists():
        print(
            json.dumps(
                {
                    "status": "refused_historical_overwrite",
                    "message": "v1 is preserved; run scripts/run_phase1_v2.py",
                },
                indent=2,
            )
        )
        return 3
    result = run_phase1(project_root)
    print(json.dumps(result, indent=2, ensure_ascii=False, sort_keys=True))
    if result["phase1_gate_passed"] or args.allow_blocked_gate:
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
