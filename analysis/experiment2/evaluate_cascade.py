#!/usr/bin/env python3
"""Tune a confidence threshold on validation videos and evaluate on held-out videos.

This evaluates the supplied prediction logs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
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


def split_by_video(records: list[dict], seed: int) -> tuple[set[str], set[str]]:
    video_ids = set()
    for record in records:
        if "video_id" not in record:
            raise ValueError("Prediction records must include video_id for a leakage-safe split")
        video_ids.add(str(record["video_id"]))
    if len(video_ids) < 2:
        raise ValueError("At least two distinct videos are required for validation/test splitting")

    ordered = sorted(
        video_ids,
        key=lambda video_id: hashlib.sha256(f"{seed}:{video_id}".encode()).hexdigest(),
    )
    split_index = max(1, min(len(ordered) - 1, len(ordered) // 2))
    
    return set(ordered[:split_index]), set(ordered[split_index:])


def filter_with_stage2(record: dict, retrieval: dict | None) -> dict:
    if retrieval is None:
        return record

    answers = record["answer"]
    candidate_indices = [
        index for index, answer in enumerate(answers)
        if answer not in ("Not Present", "From 249 to 249.")
    ]
    frame_indices = set()
    for start, end in retrieval.get("info", {}).get("frames", {}).values():
        frame_indices.update(
            range(max(0, int(0.4 * start)), min(int(0.4 * end), len(answers) - 1))
        )

    present_indices = [index for index in candidate_indices if index in frame_indices]
    if not present_indices:
        return record

    candidate_positions = [candidate_indices.index(index) for index in present_indices]
    filtered = dict(record)
    filtered["answer"] = [answers[index] for index in present_indices]
    filtered["info"] = dict(record["info"])
    filtered["info"]["iou"] = [record["info"]["iou"][index] for index in candidate_positions]
    filtered["info"]["scores"] = [
        record["info"]["scores"][index] for index in candidate_positions
    ]
    
    return filtered


def apply_policy(
    records: list[dict],
    retrieval_by_query: dict,
    confidence_source: str,
    threshold: float | None,
) -> tuple[list[dict], int]:
    output = []
    trusted = 0
    for record in records:
        retrieval = retrieval_by_query.get(record["query_id"])
        confidence = get_confidence(retrieval, confidence_source)
        if threshold is None:
            output.append(filter_with_stage2(record, retrieval))
        elif confidence is not None and confidence >= threshold:
            trusted += 1
            output.append(filter_with_stage2(record, retrieval))
        else:
            output.append(record)
            
    return output, trusted


def metric_contributions(record: dict) -> dict[str, float]:
    info = record["info"]
    ious = info["iou"]
    scores = info.get("scores", [])
    if isinstance(ious, list):
        if scores and len(scores) == len(ious):
            order = sorted(range(len(scores)), key=lambda index: scores[index], reverse=True)
            ranked_ious = [ious[index] for index in order]
        else:
            ranked_ious = ious
    else:
        ranked_ious = [ious]

    metrics = {"mIoU": ranked_ious[0] if ranked_ious else 0.0}
    for threshold in RECALL_THRESHOLDS:
        for rank in RECALL_RANKS:
            metrics[f"R{rank}@{threshold}"] = float(
                any(iou > threshold for iou in ranked_ious[:rank])
            )
    return metrics


def metrics_from_sums(sums: dict[str, float], count: int) -> dict[str, float]:
    return {name: value / count * 100 for name, value in sums.items()}


def grounding_metrics(records: list[dict]) -> dict[str, float]:
    if not records:
        raise ValueError("Cannot calculate metrics for an empty split")

    sums = {name: 0.0 for name in metric_contributions(records[0])}
    for record in records:
        for name, value in metric_contributions(record).items():
            sums[name] += value
    return metrics_from_sums(sums, len(records))


def select_threshold(
    records: list[dict],
    retrieval_by_query: dict,
    confidence_source: str,
) -> tuple[float, dict[str, float]]:
    if not records:
        raise ValueError("Cannot tune a threshold on an empty validation split")

    metric_names = list(metric_contributions(records[0]))
    baseline_sums = {name: 0.0 for name in metric_names}
    changes = []
    for record in records:
        baseline = metric_contributions(record)
        for name in metric_names:
            baseline_sums[name] += baseline[name]

        retrieval = retrieval_by_query.get(record["query_id"])
        confidence = get_confidence(retrieval, confidence_source)
        if confidence is None:
            continue

        filtered = filter_with_stage2(record, retrieval)
        filtered_metrics = metric_contributions(filtered)
        deltas = tuple(filtered_metrics[name] - baseline[name] for name in metric_names)
        changes.append((confidence, deltas))

    if not changes:
        raise ValueError(f"No usable {confidence_source} values in validation predictions")

    changes.sort(key=lambda item: item[0], reverse=True)
    best_threshold = math.nextafter(changes[0][0], math.inf)
    best_metrics = metrics_from_sums(baseline_sums, len(records))
    running_sums = baseline_sums.copy()
    index = 0

    while index < len(changes):
        threshold = changes[index][0]
        while index < len(changes) and changes[index][0] == threshold:
            for name, delta in zip(metric_names, changes[index][1]):
                running_sums[name] += delta
            index += 1

        metrics = metrics_from_sums(running_sums, len(records))
        if (
            metrics["mIoU"] > best_metrics["mIoU"]
            or (
                metrics["mIoU"] == best_metrics["mIoU"]
                and threshold > best_threshold
            )
        ):
            best_threshold = threshold
            best_metrics = metrics

    return best_threshold, best_metrics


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

    stage1_records = load_records(args.stage1_dir)
    stage2_records = load_records(args.stage2_dir)
    validation_videos, test_videos = split_by_video(stage1_records, args.seed)
    retrieval_by_query = {record["query_id"]: record for record in stage2_records}
    validation = [
        record for record in stage1_records
        if str(record["video_id"]) in validation_videos
    ]
    test = [record for record in stage1_records if str(record["video_id"]) in test_videos]

    best_threshold, best_validation_metrics = select_threshold(
        validation, retrieval_by_query, args.confidence_source
    )
    stage1_test_metrics = grounding_metrics(test)
    hard_filter_test, _ = apply_policy(test, retrieval_by_query, args.confidence_source, None)
    hard_filter_test_metrics = grounding_metrics(hard_filter_test)
    cascade_test, trusted_test = apply_policy(
        test, retrieval_by_query, args.confidence_source, best_threshold
    )
    cascade_test_metrics = grounding_metrics(cascade_test)
    result = {
        "scope": "Offline confidence-policy evaluation on author-provided predictions.",
        "split": {
            "method": "Deterministic 50/50 split by video_id using SHA-256 ordering.",
            "seed": args.seed,
            "validation_videos": len(validation_videos),
            "test_videos": len(test_videos),
            "validation_queries": len(validation),
            "test_queries": len(test),
        },
        "confidence_source": args.confidence_source,
        "selected_threshold": best_threshold,
        "validation_cascade_metrics": best_validation_metrics,
        "test_metrics": {
            "stage1": stage1_test_metrics,
            "hard_stage2_filter": hard_filter_test_metrics,
            "confidence_cascade": cascade_test_metrics,
        },
        "test_cascade": {
            "trusted_queries": trusted_test,
            "total_queries": len(test),
            "trusted_fraction": trusted_test / len(test),
        },
    }

    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Validation-selected threshold: {best_threshold:.8g}")
    print(f"Test mIoU - Stage-1: {stage1_test_metrics['mIoU']:.2f}%")
    print(f"Test mIoU - hard Stage-2: {hard_filter_test_metrics['mIoU']:.2f}%")
    print(f"Test mIoU - cascade: {cascade_test_metrics['mIoU']:.2f}%")
    print(f"Test queries trusting Stage-2: {trusted_test}/{len(test)}")
    print(f"Results: {output}")



if __name__ == "__main__":
    main()
