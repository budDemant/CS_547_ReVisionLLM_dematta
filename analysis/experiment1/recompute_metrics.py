#!/usr/bin/env python3
"""Recompute ReVisionLLM grounding metrics from the supplied MAD prediction logs.

This is artifact analysis, not a fresh model inference run. Source prediction files
are read-only. Metric definitions and Stage-2 frame filtering follow the repository's
metric_retrieval_forward.py implementation, with Stage-2-100 selected explicitly.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

RECALL_THRESHOLDS = (0.1, 0.3, 0.5, 0.7, 0.9)
RECALL_RANKS = (1, 5, 10, 50)


def load_records(directory: Path) -> list[dict]:
    files = sorted(directory.glob("predictions_streaming_*.txt"),
                   key=lambda path: int(re.search(r"_(\d+)\.txt$", path.name).group(1)))
    if not files:
        raise FileNotFoundError(f"No predictions_streaming_<shard>.txt files in {directory}")

    records = []
    for path in files:
        with path.open(encoding="utf-8") as source:
            for line_number, line in enumerate(source, start=1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValueError(f"Invalid JSON in {path}:{line_number}: {error}") from error
                if not isinstance(record, dict):
                    raise ValueError(f"Expected a JSON object in {path}:{line_number}")
                records.append(record)
    return records


def stream_metrics(records: list[dict]) -> dict[str, float]:
    """Mirror grounding_metrics_stream() in metric_retrieval_forward.py."""
    if not records:
        raise ValueError("Cannot compute metrics on an empty set of records")

    ranked_ious = []
    for record in records:
        info = record["info"]
        try:
            scores = info["scores"]
            order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
            query_ious = [info["iou"][i] for i in order]
        except Exception:
            query_ious = [info["iou"]]
        ranked_ious.append(query_ious)

    count = len(ranked_ious)
    metrics = {"mIoU": sum(iou[0] for iou in ranked_ious if iou) / count * 100}
    metrics.update({
        f"R{rank}@{threshold}": sum(
            any(iou > threshold for iou in query[:rank]) for query in ranked_ious
        ) / count * 100
        for threshold in RECALL_THRESHOLDS for rank in RECALL_RANKS
    })
    return metrics




def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    default_root = Path(__file__).resolve().parents[2]
    parser.add_argument("--repo-root", type=Path, default=default_root)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("recomputed_metrics.json"))
    args = parser.parse_args()

    root = args.repo_root.resolve()
    stage1_dir = root / "checkpoints/mad_stage1_dense/predictions"
    stage2_100_dir = root / "checkpoints/mad_stage2_long_100/predictions"
    stage1_records = load_records(stage1_dir)
    stage2_records = load_records(stage2_100_dir)

    report = [
        "# Experiment 1: artifact-based MAD metric recomputation",
        "",
        "Recomputed from supplied predictions; not fresh inference or a full reproduction.",
        "",
        "## Results (percent)",
        "",
        *rows,
        "",
        "## Method and scope",
        "",
        "- Follows `grounding_metrics_stream()` in `revisionllm/eval/metric_retrieval_forward.py`; recall uses strict IoU `>` thresholds.",
        "- Stage-2-100 only, buffer 0; Stage-2-33 is not included. No deduplication or NaN cleanup was applied.",
        f"- Records: {len(stage1_records):,} Stage-1, {len(stage2_records):,} Stage-2-100; candidates retained by filtering for {kept:,} queries.",
        "- Source prediction logs were read-only. Full-precision values are in `recomputed_metrics.json`.",
        "",
    ]


if __name__ == "__main__":
    main()
