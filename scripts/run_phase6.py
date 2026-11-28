"""Run, resume, preflight, freeze, or verify the Paper 1 Phase 6 benchmark."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from bus_feature_reliability.phase6 import (
    freeze_phase6,
    load_phase6_config,
    run_phase6,
    validate_phase6_preflight,
    verify_existing_phase6,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
    )
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--limit-jobs", type=int)
    parser.add_argument("--job-offset", type=int, default=0)
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--finalize-index", action="store_true")
    parser.add_argument("--freeze-only", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    root = args.project_root.resolve()
    if args.preflight_only:
        result = validate_phase6_preflight(root, load_phase6_config(root))
    elif args.freeze_only:
        result = freeze_phase6(root)
    elif args.verify_only:
        result = verify_existing_phase6(root)
    else:
        result = run_phase6(
            root,
            resume=not args.no_resume,
            limit_jobs=args.limit_jobs,
            job_offset=args.job_offset,
            finalize_index=args.finalize_index,
        )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
