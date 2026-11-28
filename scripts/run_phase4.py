"""Generate, finalize, or verify the bounded Paper 1 Phase 4 pilot."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

# On this Windows environment, pandas and SentencePiece load conflicting native
# runtimes if pandas wins the DLL load order. Transformers probes SentencePiece
# while resolving AutoModel even though DINOv2 is image-only, so preload it.
if os.name == "nt":
    import sentencepiece  # noqa: F401

from bus_feature_reliability.phase4 import run_phase4


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
    )
    parser.add_argument(
        "--allow-efficientnet-download",
        action="store_true",
        help="Download the registered TorchVision weight once into the project cache.",
    )
    parser.add_argument(
        "--finalize-only",
        action="store_true",
        help="Finalize existing pilot artifacts after the alignment review.",
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Rebuild only before Phase 5 artifacts exist.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    result = run_phase4(
        args.project_root,
        allow_efficientnet_download=args.allow_efficientnet_download,
        finalize_only=args.finalize_only,
        rebuild=args.rebuild,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False, sort_keys=True))
    if result.get("phase4_gate_passed"):
        return 0
    if result["status"] == "awaiting_label_blind_alignment_review":
        return 3
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
