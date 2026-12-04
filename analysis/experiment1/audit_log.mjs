import { createReadStream } from 'node:fs';
import { mkdir, readdir, stat, writeFile } from 'node:fs/promises';
import { createHash } from 'node:crypto';
import { createInterface } from 'node:readline';
import { dirname, relative, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const scriptDir = dirname(fileURLToPath(import.meta.url));
const repoRoot = resolve(scriptDir, '../..');
const outputDir = scriptDir;
const runs = [
  ['mad_stage1_dense', 'checkpoints/mad_stage1_dense/predictions'],
  ['mad_stage2_long_100', 'checkpoints/mad_stage2_long_100/predictions'],
  ['mad_stage2_long_33', 'checkpoints/mad_stage2_long_33/predictions'],
];

function csvCell(value) {
  const text = String(value ?? '');
  return /[",\n\r]/.test(text) ? `"${text.replaceAll('"', '""')}"` : text;
}

function shardNumber(filename) {
  return Number(filename.match(/predictions_streaming_(\d+)\.txt$/)?.[1] ?? -1);
}

function formatPercent(numerator, denominator) {
  return denominator === 0 ? 'n/a' : `${(numerator / denominator * 100).toFixed(2)}%`;
}

function normalizePythonJsonExtensions(text) {
  let normalized = '';
  let replacements = 0;
  let inString = false;
  let escaped = false;

  for (let index = 0; index < text.length;) {
    const character = text[index];
    if (inString) {
      normalized += character;
      if (escaped) escaped = false;
      else if (character === '\\') escaped = true;
      else if (character === '"') inString = false;
      index += 1;
      continue;
    }
    if (character === '"') {
      inString = true;
      normalized += character;
      index += 1;
      continue;
    }

    const token = ['-Infinity', 'Infinity', 'NaN'].find((candidate) => text.startsWith(candidate, index));
    if (token) {
      const before = text.slice(0, index).trimEnd().at(-1);
      const after = text.slice(index + token.length).trimStart()[0];
      if ((!before || '[:,['.includes(before)) && (!after || ',]}'.includes(after))) {
        normalized += 'null';
        replacements += 1;
        index += token.length;
        continue;
      }
    }
    normalized += character;
    index += 1;
  }

  return { normalized, replacements };
}

async function auditFile(runName, relativePath) {
  const absolutePath = resolve(repoRoot, relativePath);
  const fileStat = await stat(absolutePath);
  const hash = createHash('sha256');
  const input = createReadStream(absolutePath);
  input.on('data', (chunk) => hash.update(chunk));
  const lines = createInterface({ input, crlfDelay: Infinity });

  const queryCounts = new Map();
  const malformed = [];
  const nonstandardJson = [];
  const taskCounts = new Map();
  let physicalLines = 0;
  let validRecords = 0;
  let blankLines = 0;
  let missingQueryId = 0;
  let candidateArrayLengthMismatches = 0;

  for await (const line of lines) {
    physicalLines += 1;
    if (line.trim() === '') {
      blankLines += 1;
      continue;
    }

    let record;
    try {
      const { normalized, replacements } = normalizePythonJsonExtensions(line);
      record = JSON.parse(normalized);
      validRecords += 1;
      if (replacements > 0) nonstandardJson.push({ line: physicalLines, replacements });
    } catch (error) {
      malformed.push({
        line: physicalLines,
        error: String(error.message).replaceAll(/\s+/g, ' ').slice(0, 180),
      });
      continue;
    }

    if (!record || typeof record !== 'object' || Array.isArray(record)) {
      missingQueryId += 1;
      continue;
    }

    const task = String(record.task ?? '(missing)');
    taskCounts.set(task, (taskCounts.get(task) ?? 0) + 1);

    if (record.query_id === undefined || record.query_id === null) {
      missingQueryId += 1;
    } else {
      const idKey = `${typeof record.query_id}:${String(record.query_id)}`;
      queryCounts.set(idKey, (queryCounts.get(idKey) ?? 0) + 1);
    }

    const info = record.info;
    if (
      Array.isArray(record.answer) &&
      info &&
      Array.isArray(info.iou) &&
      Array.isArray(info.scores) &&
      (() => {
        const candidateCount = record.answer.filter(
          (answer) => answer !== 'Not Present' && answer !== 'From 249 to 249.',
        ).length;
        return candidateCount !== info.iou.length || info.iou.length !== info.scores.length;
      })()
    ) {
      candidateArrayLengthMismatches += 1;
    }
  }

  const duplicateIds = [...queryCounts.entries()]
    .filter(([, count]) => count > 1)
    .map(([id, count]) => ({ id, count }));
  const uniqueIds = new Set(queryCounts.keys());

  return {
    runName,
    relativePath,
    shard: shardNumber(relativePath.split('/').at(-1)),
    bytes: fileStat.size,
    sha256: hash.digest('hex'),
    physicalLines,
    validRecords,
    malformed,
    nonstandardJson,
    blankLines,
    missingQueryId,
    uniqueIds,
    queryCounts,
    duplicateIds,
    duplicateRecordsInShard: duplicateIds.reduce((sum, item) => sum + item.count - 1, 0),
    candidateArrayLengthMismatches,
    taskCounts,
  };
}

function aggregateRun(runName, shards) {
  const queryCounts = new Map();
  const idShardSets = new Map();
  const tasks = new Map();
  for (const shard of shards) {
    for (const [id, count] of shard.queryCounts) {
      queryCounts.set(id, (queryCounts.get(id) ?? 0) + count);
      if (!idShardSets.has(id)) idShardSets.set(id, new Set());
      idShardSets.get(id).add(shard.shard);
    }
    for (const [task, count] of shard.taskCounts) {
      tasks.set(task, (tasks.get(task) ?? 0) + count);
    }
  }
  const duplicateIds = [...queryCounts.entries()]
    .filter(([, count]) => count > 1)
    .map(([id, count]) => ({ id, count, shards: idShardSets.get(id) }));
  return {
    runName,
    shards,
    queryCounts,
    idShardSets,
    uniqueIds: new Set(queryCounts.keys()),
    tasks,
    lines: shards.reduce((sum, s) => sum + s.physicalLines, 0),
    valid: shards.reduce((sum, s) => sum + s.validRecords, 0),
    malformed: shards.reduce((sum, s) => sum + s.malformed.length, 0),
    blanks: shards.reduce((sum, s) => sum + s.blankLines, 0),
    missingQueryId: shards.reduce((sum, s) => sum + s.missingQueryId, 0),
    duplicateRecords: duplicateIds.reduce((sum, item) => sum + item.count - 1, 0),
    duplicateIds,
    crossShardDuplicateIds: duplicateIds.filter((item) => item.shards.size > 1),
    nonstandardJsonLines: shards.reduce((sum, s) => sum + s.nonstandardJson.length, 0),
    candidateArrayLengthMismatches: shards.reduce((sum, s) => sum + s.candidateArrayLengthMismatches, 0),
  };
}

await mkdir(outputDir, { recursive: true });
const shardResults = [];
for (const [runName, relativeDir] of runs) {
  const directory = resolve(repoRoot, relativeDir);
  const files = (await readdir(directory))
    .filter((name) => /^predictions_streaming_\d+\.txt$/.test(name))
    .sort((a, b) => shardNumber(a) - shardNumber(b));
  for (const filename of files) {
    shardResults.push(await auditFile(runName, `${relativeDir}/${filename}`));
  }
}

const summaries = runs.map(([runName]) =>
  aggregateRun(runName, shardResults.filter((item) => item.runName === runName)),
);
const baseline = summaries[0];

const inventoryHeaders = [
  'run', 'shard', 'path', 'bytes', 'sha256', 'physical_lines', 'valid_json_records',
  'malformed_json_lines', 'malformed_line_numbers', 'python_json_extension_lines', 'blank_lines', 'records_missing_query_id',
  'unique_query_ids', 'duplicate_query_id_keys_in_shard', 'duplicate_extra_records_in_shard',
  'candidate_answer_iou_score_length_mismatches', 'task_counts',
];
const inventoryRows = shardResults.map((item) => [
  item.runName,
  item.shard,
  item.relativePath,
  item.bytes,
  item.sha256,
  item.physicalLines,
  item.validRecords,
  item.malformed.length,
  item.malformed.map((entry) => entry.line).join(';'),
  item.nonstandardJson.map((entry) => `${entry.line}:${entry.replacements}`).join(';'),
  item.blankLines,
  item.missingQueryId,
  item.uniqueIds.size,
  item.duplicateIds.length,
  item.duplicateRecordsInShard,
  item.candidateArrayLengthMismatches,
  JSON.stringify(Object.fromEntries(item.taskCounts)),
]);
await writeFile(
  resolve(outputDir, 'shard_inventory.csv'),
  [inventoryHeaders, ...inventoryRows].map((row) => row.map(csvCell).join(',')).join('\n') + '\n',
);

const coverageRows = [
  ['comparison_run', 'stage1_unique_ids', 'comparison_unique_ids', 'shared_ids', 'missing_vs_stage1', 'extra_vs_stage1', 'stage1_coverage'],
];
for (const summary of summaries.slice(1)) {
  const shared = [...baseline.uniqueIds].filter((id) => summary.uniqueIds.has(id)).length;
  coverageRows.push([
    summary.runName,
    baseline.uniqueIds.size,
    summary.uniqueIds.size,
    shared,
    baseline.uniqueIds.size - shared,
    summary.uniqueIds.size - shared,
    formatPercent(shared, baseline.uniqueIds.size),
  ]);
}
await writeFile(
  resolve(outputDir, 'query_coverage.csv'),
  coverageRows.map((row) => row.map(csvCell).join(',')).join('\n') + '\n',
);

const checksumLines = shardResults.map((item) => `${item.sha256}  ${item.relativePath}`);
await writeFile(resolve(outputDir, 'prediction_shards.sha256'), checksumLines.join('\n') + '\n');

const report = [
  '# Experiment 1 prediction-log audit',
  '',
  `Generated: ${new Date().toISOString()}`,
  '',
  'Scope: only files matching `predictions_streaming_<shard>.txt` in the three listed MAD prediction directories. Source logs were opened read-only; outputs are stored beside this audit script, outside the checkpoint folders. Existing result summary files were not included or modified.',
  '',
  '## Run totals',
  '',
  '| Run | Shards | Physical lines | Parsed records | Malformed lines | Python JSON extension lines | Blank lines | Unique query IDs | Duplicate IDs | Extra duplicate records | Cross-shard duplicate IDs | Missing query IDs | Candidate answer/IoU/score length mismatches |',
  '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
  ...summaries.map((s) => `| ${s.runName} | ${s.shards.length} | ${s.lines} | ${s.valid} | ${s.malformed} | ${s.nonstandardJsonLines} | ${s.blanks} | ${s.uniqueIds.size} | ${s.duplicateIds.length} | ${s.duplicateRecords} | ${s.crossShardDuplicateIds.length} | ${s.missingQueryId} | ${s.candidateArrayLengthMismatches} |`),
  '',
  '## Shards with anomalies',
  '',
  ...shardResults.filter((s) => s.malformed.length || s.nonstandardJson.length || s.blankLines || s.missingQueryId || s.duplicateIds.length || s.candidateArrayLengthMismatches)
    .map((s) => {
      const details = [];
      if (s.malformed.length) details.push(`malformed JSON at line(s) ${s.malformed.map((x) => x.line).join(', ')}`);
      if (s.nonstandardJson.length) details.push(`Python JSON extension values at line(s) ${s.nonstandardJson.map((x) => `${x.line} (${x.replacements} value(s))`).join(', ')}`);
      if (s.blankLines) details.push(`${s.blankLines} blank line(s)`);
      if (s.missingQueryId) details.push(`${s.missingQueryId} record(s) without query_id`);
      if (s.duplicateIds.length) details.push(`${s.duplicateIds.length} repeated query ID(s), ${s.duplicateRecordsInShard} extra record(s)`);
      if (s.candidateArrayLengthMismatches) details.push(`${s.candidateArrayLengthMismatches} candidate-answer/IoU/score length mismatch(es)`);
      return `- ${s.relativePath}: ${details.join('; ')}.`;
    }),
  '',
  '## Run-level duplicate query IDs',
  '',
  ...summaries.map((s) => {
    if (!s.duplicateIds.length) return `- ${s.runName}: none.`;
    const examples = s.duplicateIds.slice(0, 20).map((item) => `${item.id} (${item.count} records; shard(s) ${[...item.shards].sort((a, b) => a - b).join(',')})`);
    const omitted = s.duplicateIds.length > 20 ? `; ${s.duplicateIds.length - 20} more omitted` : '';
    return `- ${s.runName}: ${s.duplicateIds.length} IDs repeated, ${s.duplicateRecords} extra record(s). Examples: ${examples.join('; ')}${omitted}.`;
  }),
  '',
  '## Stage-1 query coverage comparison',
  '',
  '| Run | Stage-1 unique IDs | Run unique IDs | Shared | Missing vs Stage 1 | Extra vs Stage 1 | Stage-1 coverage |',
  '|---|---:|---:|---:|---:|---:|---:|',
  ...summaries.slice(1).map((s) => {
    const shared = [...baseline.uniqueIds].filter((id) => s.uniqueIds.has(id)).length;
    return `| ${s.runName} | ${baseline.uniqueIds.size} | ${s.uniqueIds.size} | ${shared} | ${baseline.uniqueIds.size - shared} | ${s.uniqueIds.size - shared} | ${formatPercent(shared, baseline.uniqueIds.size)} |`;
  }),
  '',
  '## Notes',
  '',
  '- Duplicate IDs are counted by the typed string representation of `query_id`; “extra records” counts occurrences beyond the first within each run.',
  '- Per-shard `unique_query_ids` is the number of distinct non-null query IDs in that shard. Run totals deduplicate across all shards.',
  '- Candidate answer counts exclude `Not Present` and `From 249 to 249.` entries, matching the candidate-index convention used by the metric code; the full frame-wise `answer` list is not compared directly to candidate-level IoU and score arrays.',
  '- Python accepts non-standard numeric tokens such as `NaN`; these are normalized to `null` only for parsing and query-ID inventory. Their metric treatment must be examined separately because Python loads them as non-finite floats.',
  '- Review genuinely malformed lines and duplicate IDs before metric aggregation. Do not silently drop records or select a duplicate winner.',
  '',
  '## Malformed-line details',
  '',
  ...shardResults.flatMap((s) => s.malformed.map((item) => `- ${s.relativePath}:${item.line}: ${item.error}`)),
  '',
  '## Python JSON extension details',
  '',
  ...shardResults.flatMap((s) => s.nonstandardJson.map((item) => `- ${s.relativePath}:${item.line}: normalized ${item.replacements} non-standard numeric token(s) for inventory only.`)),
  '',
].join('\n');
await writeFile(resolve(outputDir, 'audit_report.md'), report);

console.log(`Audited ${shardResults.length} prediction shards; report and CSVs written to ${relative(repoRoot, outputDir)}/`);
for (const summary of summaries) {
  console.log(`${summary.runName}: ${summary.valid} valid records, ${summary.uniqueIds.size} unique IDs, ${summary.malformed} malformed lines, ${summary.duplicateRecords} extra duplicate records`);
}
