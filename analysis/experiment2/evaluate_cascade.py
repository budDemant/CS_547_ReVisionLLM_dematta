#!/usr/bin/env python3
"""Tune a confidence threshold on validation videos and evaluate on held-out videos.

This evaluates the supplied prediction logs.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

RECALL_THRESHOLDS = (0.1, 0.3, 0.5, 0.7, 0.9)
RECALL_RANKS = (1, 5, 10, 50)


def get_confidence(record: dict | None, source: str) -> float | None:
    if record is None:
        return None
    values = record.get("info", {}).get(source, [])
    if not isinstance(values, list):
        return None
    finite_values = [
        float(value) for value in values
        if isinstance(value, (int, float)) and math.isfinite(value)
    ]
    
    return sum(finite_values) / len(finite_values) if finite_values else None


def main() -> None:
    from analysis.experiment1.recompute_metrics import load_records

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage1-dir", type=Path,
        default=REPO_ROOT / "checkpoints/mad_stage1_dense/predictions",
    )
    parser.add_argument(
        "--stage2-dir", type=Path,
        default=REPO_ROOT / "checkpoints/mad_stage2_long_100/predictions",
    )
    parser.add_argument("--confidence-source", choices=("mean_entropy", "score_cos"), default="mean_entropy")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("cascade_results.json"))
    args = parser.parse_args()


if __name__ == "__main__":
    main()
