# Experiment 1: artifact-based MAD metric recomputation

Recomputed from supplied predictions; not fresh inference or a full reproduction.

## Results (percent)

| IoU threshold | Metric | Stage-1 dense | Stage-1 + Stage-2-100 |
|---:|:---|---:|---:|
| — | mIoU | 7.92 | 6.60 |
| 0.1 | R1 | 17.34 | 14.41 |
| 0.1 | R5 | 31.43 | 23.71 |
| 0.1 | R10 | 36.86 | 26.57 |
| 0.1 | R50 | 42.82 | 28.76 |
| 0.3 | R1 | 12.69 | 10.59 |
| 0.3 | R5 | 23.55 | 17.92 |
| 0.3 | R10 | 27.45 | 20.02 |
| 0.3 | R50 | 31.39 | 21.51 |
| 0.5 | R1 | 6.73 | 5.59 |
| 0.5 | R5 | 13.08 | 10.01 |
| 0.5 | R10 | 15.13 | 11.14 |
| 0.5 | R50 | 17.04 | 11.87 |
| 0.7 | R1 | 2.14 | 1.79 |
| 0.7 | R5 | 4.69 | 3.58 |
| 0.7 | R10 | 5.41 | 4.01 |
| 0.7 | R50 | 6.00 | 4.25 |
| 0.9 | R1 | 0.18 | 0.16 |
| 0.9 | R5 | 0.50 | 0.39 |
| 0.9 | R10 | 0.58 | 0.43 |
| 0.9 | R50 | 0.63 | 0.46 |

## Method and scope

- Follows `grounding_metrics_stream()` in `revisionllm/eval/metric_retrieval_forward.py`; recall uses strict IoU `>` thresholds.
- Stage-2-100 only, buffer 0; Stage-2-33 is not included. No deduplication or NaN cleanup was applied.
- Records: 72,054 Stage-1, 72,044 Stage-2-100; candidates retained by filtering for 30,430 queries.
- Source prediction logs were read-only. Full-precision values are in `recomputed_metrics.json`.
