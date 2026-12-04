# Experiment 1 prediction-log audit

Generated: 2026-12-04T21:43:25.041Z

Scope: only files matching `predictions_streaming_<shard>.txt` in the three listed MAD prediction directories. Source logs were opened read-only; outputs are stored beside this audit script, outside the checkpoint folders. Existing result summary files were not included or modified.

## Run totals

| Run | Shards | Physical lines | Parsed records | Malformed lines | Python JSON extension lines | Blank lines | Unique query IDs | Duplicate IDs | Extra duplicate records | Cross-shard duplicate IDs | Missing query IDs | Candidate answer/IoU/score length mismatches |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| mad_stage1_dense | 16 | 72054 | 72054 | 0 | 3 | 0 | 72044 | 10 | 10 | 0 | 0 | 0 |
| mad_stage2_long_100 | 16 | 72044 | 72044 | 0 | 0 | 0 | 72044 | 0 | 0 | 0 | 0 | 0 |
| mad_stage2_long_33 | 16 | 72746 | 72745 | 1 | 0 | 0 | 72044 | 120 | 701 | 0 | 0 | 0 |

## Shards with anomalies

- checkpoints/mad_stage1_dense/predictions/predictions_streaming_0.txt: 10 repeated query ID(s), 10 extra record(s).
- checkpoints/mad_stage1_dense/predictions/predictions_streaming_2.txt: Python JSON extension values at line(s) 619 (1 value(s)), 696 (1 value(s)).
- checkpoints/mad_stage1_dense/predictions/predictions_streaming_15.txt: Python JSON extension values at line(s) 574 (1 value(s)).
- checkpoints/mad_stage2_long_33/predictions/predictions_streaming_0.txt: malformed JSON at line(s) 138; 120 repeated query ID(s), 701 extra record(s).

## Run-level duplicate query IDs

- mad_stage1_dense: 10 IDs repeated, 10 extra record(s). Examples: string:534 (2 records; shard(s) 0); string:535 (2 records; shard(s) 0); string:536 (2 records; shard(s) 0); string:537 (2 records; shard(s) 0); string:538 (2 records; shard(s) 0); string:539 (2 records; shard(s) 0); string:540 (2 records; shard(s) 0); string:541 (2 records; shard(s) 0); string:542 (2 records; shard(s) 0); string:543 (2 records; shard(s) 0).
- mad_stage2_long_100: none.
- mad_stage2_long_33: 120 IDs repeated, 701 extra record(s). Examples: string:67 (7 records; shard(s) 0); string:68 (7 records; shard(s) 0); string:69 (7 records; shard(s) 0); string:70 (7 records; shard(s) 0); string:71 (7 records; shard(s) 0); string:72 (7 records; shard(s) 0); string:73 (7 records; shard(s) 0); string:74 (7 records; shard(s) 0); string:75 (7 records; shard(s) 0); string:76 (7 records; shard(s) 0); string:77 (6 records; shard(s) 0); string:78 (7 records; shard(s) 0); string:79 (7 records; shard(s) 0); string:80 (7 records; shard(s) 0); string:81 (7 records; shard(s) 0); string:82 (7 records; shard(s) 0); string:83 (7 records; shard(s) 0); string:84 (7 records; shard(s) 0); string:85 (7 records; shard(s) 0); string:86 (7 records; shard(s) 0); 100 more omitted.

## Stage-1 query coverage comparison

| Run | Stage-1 unique IDs | Run unique IDs | Shared | Missing vs Stage 1 | Extra vs Stage 1 | Stage-1 coverage |
|---|---:|---:|---:|---:|---:|---:|
| mad_stage2_long_100 | 72044 | 72044 | 72044 | 0 | 0 | 100.00% |
| mad_stage2_long_33 | 72044 | 72044 | 72044 | 0 | 0 | 100.00% |

## Notes

- Duplicate IDs are counted by the typed string representation of `query_id`; “extra records” counts occurrences beyond the first within each run.
- Per-shard `unique_query_ids` is the number of distinct non-null query IDs in that shard. Run totals deduplicate across all shards.
- Candidate answer counts exclude `Not Present` and `From 249 to 249.` entries, matching the candidate-index convention used by the metric code; the full frame-wise `answer` list is not compared directly to candidate-level IoU and score arrays.
- Python accepts non-standard numeric tokens such as `NaN`; these are normalized to `null` only for parsing and query-ID inventory. Their metric treatment must be examined separately because Python loads them as non-finite floats.
- Review genuinely malformed lines and duplicate IDs before metric aggregation. Do not silently drop records or select a duplicate winner.

## Malformed-line details

- checkpoints/mad_stage2_long_33/predictions/predictions_streaming_0.txt:138: Unexpected token ']', "]}}" is not valid JSON

## Python JSON extension details

- checkpoints/mad_stage1_dense/predictions/predictions_streaming_2.txt:619: normalized 1 non-standard numeric token(s) for inventory only.
- checkpoints/mad_stage1_dense/predictions/predictions_streaming_2.txt:696: normalized 1 non-standard numeric token(s) for inventory only.
- checkpoints/mad_stage1_dense/predictions/predictions_streaming_15.txt:574: normalized 1 non-standard numeric token(s) for inventory only.
