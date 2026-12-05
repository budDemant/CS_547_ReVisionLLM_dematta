#!/usr/bin/env python3
"""Recompute ReVisionLLM grounding metrics from the supplied MAD prediction logs.

Artifact Analysis: Source prediction files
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


def filter_with_stage2_100(
    grounding_records: list[dict], retrieval_records: list[dict],
) -> tuple[list[dict], int]:
    """Apply the repository's Stage-2 frame-window filter using Stage-2-100 only."""
    retrieval_by_query = {record["query_id"]: record for record in retrieval_records}
    filtered_records, missing, kept = [], 0, 0

    for original in grounding_records:
        query_id = original["query_id"]
        retrieval = retrieval_by_query.get(query_id)
        if retrieval is None:
            missing += 1
            continue

        # Work on a shallow copy and fresh info dict, never mutate loaded source records.
        record = dict(original)
        record["info"] = dict(original["info"])
        answers = original["answer"]
        candidate_indices = [i for i, answer in enumerate(answers)
                             if answer not in ("Not Present", "From 249 to 249.")]
        frame_indices: set[int] = set()
        for window in retrieval["info"]["frames"].values():
            frame_indices.update(range(max(0, int(0.4 * window[0])),
                                       min(int(0.4 * window[1]), len(answers) - 1)))

        present_indices = [index for index in candidate_indices if index in frame_indices]
        if present_indices:
            candidate_answers = [answers[index] for index in present_indices]
            candidate_positions = [candidate_indices.index(index) for index in present_indices]
            record["answer"] = candidate_answers
            record["info"]["iou"] = [original["info"]["iou"][i] for i in candidate_positions]
            record["info"]["scores"] = [original["info"]["scores"][i] for i in candidate_positions]
            kept += 1

        filtered_records.append(record)

    if missing:
        raise ValueError(
            f"Stage-2-100 is missing {missing} Stage-1 records; refusing a partial comparison"
        )
    return filtered_records, kept


def json_safe_metrics(metrics: dict[str, float]) -> dict[str, float | None]:
    return {key: (value if math.isfinite(value) else None) for key, value in metrics.items()}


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
    filtered_records, kept = filter_with_stage2_100(stage1_records, stage2_records)
    stage1_metrics = json_safe_metrics(stream_metrics(stage1_records))
    filtered_metrics = json_safe_metrics(stream_metrics(filtered_records))

    result = {
        "scope": "Artifact-based recomputation.",
        "method": "Repository streaming metrics; Stage-2-100 filter only, buffer=0; duplicates and NaN values preserved.",
        "records": {"stage1": len(stage1_records), "stage2_100": len(stage2_records), "candidates_kept": kept},
        "stage1_dense": stage1_metrics,
        "stage1_plus_stage2_100": filtered_metrics,
        "thresholds": list(RECALL_THRESHOLDS),
        "ranks": list(RECALL_RANKS),
    }

    output_path = args.output.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    rows = [
        "| IoU threshold | Metric | Stage-1 dense | Stage-1 + Stage-2-100 |",
        "|---:|:---|---:|---:|",
        f"| — | mIoU | {stage1_metrics['mIoU']:.2f} | {filtered_metrics['mIoU']:.2f} |",
    ]
    for threshold in RECALL_THRESHOLDS:
        for rank in RECALL_RANKS:
            name = f"R{rank}@{threshold}"
            rows.append(
                f"| {threshold:.1f} | R{rank} | {stage1_metrics[name]:.2f} | {filtered_metrics[name]:.2f} |"
            )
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
    markdown_path = output_path.with_suffix(".md")
    markdown_path.write_text("\n".join(report), encoding="utf-8")

    print(f"Computed metrics for {len(stage1_records):,} Stage-1 and {len(filtered_records):,} filtered records.")
    print(f"mIoU: {stage1_metrics['mIoU']:.2f}% -> {filtered_metrics['mIoU']:.2f}%")
    print(f"R1@0.5: {stage1_metrics['R1@0.5']:.2f}% -> {filtered_metrics['R1@0.5']:.2f}%")
    print(f"Results: {output_path} and {markdown_path}")


if __name__ == "__main__":
    main()
