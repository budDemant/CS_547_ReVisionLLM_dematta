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


def grounding_metrics(records: list[dict]) -> dict[str, float]:
    if not records:
        raise ValueError("Cannot calculate metrics for an empty split")

    ranked_ious = []
    for record in records:
        info = record["info"]
        ious = info["iou"]
        scores = info.get("scores", [])
        if isinstance(ious, list):
            if scores and len(scores) == len(ious):
                order = sorted(range(len(scores)), key=lambda index: scores[index], reverse=True)
                ranked_ious.append([ious[index] for index in order])
            else:
                ranked_ious.append(ious)
        else:
            ranked_ious.append([ious])

    count = len(ranked_ious)
    result = {
        "mIoU": sum(values[0] for values in ranked_ious if values) / count * 100,
    }
    for threshold in RECALL_THRESHOLDS:
        for rank in RECALL_RANKS:
            result[f"R{rank}@{threshold}"] = sum(
                any(iou > threshold for iou in values[:rank]) for values in ranked_ious
            ) / count * 100
            
    return result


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

    validation_confidences = {
        confidence
        for record in validation
        if (confidence := get_confidence(
            retrieval_by_query.get(record["query_id"]), args.confidence_source
        )) is not None
    }
    if not validation_confidences:
        raise ValueError(f"No usable {args.confidence_source} values in validation predictions")
    thresholds = sorted(validation_confidences)
    thresholds.append(math.nextafter(thresholds[-1], math.inf))

    best_threshold = None
    best_validation_metrics = None
    for threshold in thresholds:
        candidates, _ = apply_policy(
            validation, retrieval_by_query, args.confidence_source, threshold
        )
        metrics = grounding_metrics(candidates)
        if (
            best_validation_metrics is None
            or metrics["mIoU"] > best_validation_metrics["mIoU"]
            or (
                metrics["mIoU"] == best_validation_metrics["mIoU"]
                and threshold > best_threshold
            )
        ):
            best_threshold = threshold
            best_validation_metrics = metrics




if __name__ == "__main__":
    main()
