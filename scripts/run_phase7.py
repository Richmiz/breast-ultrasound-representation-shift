"""Run or verify Phase 7 fixed-pipeline reliability analysis."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from bus_feature_reliability.phase7 import (
    freeze_phase7,
    run_phase7,
    verify_existing_phase7,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--predictions-only", action="store_true")
    parser.add_argument("--analysis-only", action="store_true")
    parser.add_argument("--limit-representations", type=int)
    parser.add_argument("--freeze-only", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    if args.verify_only:
        result = verify_existing_phase7(root)
    elif args.freeze_only:
        result = freeze_phase7(root)
    else:
        result = run_phase7(
            root,
            resume=not args.no_resume,
            predictions_only=args.predictions_only,
            analysis_only=args.analysis_only,
            limit_representations=args.limit_representations,
        )
    print(json.dumps(result, indent=2, sort_keys=True, default=str))


if __name__ == "__main__":
    main()
