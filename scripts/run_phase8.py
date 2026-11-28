"""Run, resume, inspect, finalize, freeze, or verify Phase 8."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from bus_feature_reliability.phase8 import (
    finalize_phase8,
    freeze_phase8,
    load_phase8_config,
    phase8_progress,
    run_phase8,
    validate_phase8_preflight,
    verify_existing_phase8,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
    )
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--limit-representations", type=int)
    parser.add_argument("--representation-offset", type=int, default=0)
    parser.add_argument("--skip-finalize", action="store_true")
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--finalize-only", action="store_true")
    parser.add_argument("--freeze-only", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--progress", action="store_true")
    args = parser.parse_args()
    root = args.project_root.resolve()
    if args.preflight_only:
        result = validate_phase8_preflight(root, load_phase8_config(root))
    elif args.finalize_only:
        result = finalize_phase8(root)
    elif args.freeze_only:
        result = freeze_phase8(root)
    elif args.verify_only:
        result = verify_existing_phase8(root)
    elif args.progress:
        result = phase8_progress(root)
    else:
        result = run_phase8(
            root,
            resume=not args.no_resume,
            limit_representations=args.limit_representations,
            representation_offset=args.representation_offset,
            skip_finalize=args.skip_finalize,
        )
    print(json.dumps(result, indent=2, sort_keys=True, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
