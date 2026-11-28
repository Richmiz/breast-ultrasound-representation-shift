"""Generate, finalize, or verify the Paper 1 Phase 3 perturbation QC package."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from bus_feature_reliability.phase3 import run_phase3


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Paper 1 project root.",
    )
    parser.add_argument(
        "--finalize-only",
        action="store_true",
        help="Finalize existing QC data after visual review and notebook execution.",
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Rebuild only before Phase 4 pilot artifacts exist.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    result = run_phase3(
        args.project_root,
        finalize_only=args.finalize_only,
        rebuild=args.rebuild,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False, sort_keys=True))
    if result.get("phase3_gate_passed"):
        return 0
    if result["status"] == "awaiting_blinded_visual_review_and_notebook":
        return 3
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
