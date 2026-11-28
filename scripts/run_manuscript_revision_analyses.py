"""Run the BUS-BRA-only post-review analyses for the final Paper 1 manuscript."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from bus_feature_reliability.manuscript_revision import run_manuscript_revision_analyses


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
    )
    args = parser.parse_args()
    result = run_manuscript_revision_analyses(args.project_root)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

