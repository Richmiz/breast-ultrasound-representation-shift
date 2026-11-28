"""Build, freeze, or verify the Phase 9 synthesis package."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from bus_feature_reliability.phase9 import (
    freeze_phase9,
    load_phase9_config,
    run_phase9,
    validate_phase9_preflight,
    verify_existing_phase9,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
    )
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--freeze-only", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    root = args.project_root.resolve()
    if args.preflight_only:
        result = validate_phase9_preflight(root, load_phase9_config(root))
    elif args.freeze_only:
        result = freeze_phase9(root)
    elif args.verify_only:
        result = verify_existing_phase9(root)
    else:
        result = run_phase9(root)
    print(json.dumps(result, indent=2, sort_keys=True, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

