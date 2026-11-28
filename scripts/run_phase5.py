"""Generate, finalize, or verify Paper 1 Phase 5 full feature extraction."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

# Transformers probes SentencePiece while resolving image-only AutoModel classes.
# Preloading avoids the documented Windows pandas/SentencePiece DLL-order crash.
if os.name == "nt":
    import sentencepiece  # noqa: F401

from bus_feature_reliability.phase5 import run_phase5


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
    )
    parser.add_argument(
        "--finalize-only",
        action="store_true",
        help="Freeze existing Phase 5 data-ready outputs after documentation is current.",
    )
    args = parser.parse_args()
    result = run_phase5(args.project_root.resolve(), finalize_only=args.finalize_only)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result.get("phase5_gate_passed", False) else 1


if __name__ == "__main__":
    raise SystemExit(main())
