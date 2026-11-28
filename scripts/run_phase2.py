"""Build or verify the Paper 1 Phase 2 pre-diagnostic protocol freeze."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from bus_feature_reliability.phase2 import run_phase2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Paper 1 project root.",
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help=(
            "Rebuild only while diagnostic result directories are still empty. "
            "Without this flag, an existing freeze is verified but never rewritten."
        ),
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    result = run_phase2(args.project_root, rebuild=args.rebuild)
    print(json.dumps(result, indent=2, ensure_ascii=False, sort_keys=True))
    return 0 if result["phase2_gate_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
