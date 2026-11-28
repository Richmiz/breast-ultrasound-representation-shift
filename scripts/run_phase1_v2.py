"""Generate the amended, non-overwriting BUS-BRA Phase 1 v2 package."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from bus_feature_reliability.phase1_v2 import run_phase1_v2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Project root containing immutable Phase 1 v1 inputs.",
    )
    return parser.parse_args()


def main() -> int:
    project_root = parse_args().project_root.resolve()
    historical_index = project_root / "artifacts" / "provenance" / "phase1_artifact_hashes_v2.csv"
    if historical_index.exists():
        print(
            json.dumps(
                {
                    "status": "refused_historical_overwrite",
                    "message": "Phase 1 v2 is preserved; run scripts/run_phase2.py",
                },
                indent=2,
            )
        )
        return 3
    result = run_phase1_v2(project_root)
    print(json.dumps(result, indent=2, ensure_ascii=False, sort_keys=True))
    return 0 if result["phase1_gate_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
