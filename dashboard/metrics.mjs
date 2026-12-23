/**
 * KernelForge v1 — Pure measurement validation and summarization module.
 *
 * Zero DOM dependencies, zero external imports, zero input mutation.
 * Exports summarize(doc) returning exactly [{ index, median_ms, speedup }]
 * for eligible rows matching doc.run_id in original 0-based source row order.
 *
 * Note: summarize(doc) is a calculation layer and intentionally accepts
 * fixture=true documents for unit testing. The production import layer
 * (parseProductionDocument) refuses fixture=true documents separately.
 */

export const SUPPORTED_SCHEMA_VERSION = 1;

export const SUPPORTED_BACKENDS = Object.freeze(['cpu', 'cuda']);
export const SUPPORTED_OPS = Object.freeze(['matmul', 'transpose', 'reduce', 'vector']);
export const SUPPORTED_DTYPES = Object.freeze(['fp32']);
export const SUPPORTED_STATUSES = Object.freeze(['ok', 'skipped', 'failed']);

export const VALID_SCOPES_BY_BACKEND = Object.freeze({
  cpu: Object.freeze(['compute', 'end_to_end']),
  cuda: Object.freeze(['kernel', 'end_to_end', 'h2d', 'd2h']),
});

export const TRANSFER_SCOPES = Object.freeze(['h2d', 'd2h']);

export const BASELINE_BY_BACKEND_OP = Object.freeze({
  cpu: Object.freeze({
    matmul: 'reference',
    transpose: 'reference',
    reduce: 'reference',
    vector: 'reference',
  }),
  cuda: Object.freeze({
    matmul: 'naive',
    transpose: 'naive',
    reduce: 'basic',
    vector: 'unfused',
  }),
});

export const CSV_COLUMNS = Object.freeze([
  'run_id',
  'backend',
  'device',
  'op',
  'shape',
  'variant',
  'dtype',
  'scope',
  'status',
  'correct',
  'iterations',
  'warmup',
  'median_ms',
  'p95_ms',
  'min_ms',
  'max_ms',
  'mean_ms',
  'stddev_ms',
  'gflops',
  'gbps',
  'reason',
]);

const OPTIONAL_POSITIVE_TIMING_FIELDS = Object.freeze([
  'p95_ms',
  'min_ms',
  'max_ms',
  'mean_ms',
]);

const OPTIONAL_NONNEG_FIELDS = Object.freeze(['stddev_ms', 'gflops', 'gbps']);

const COPY_VARIANT_NAMES = new Set([
  'copy',
  'copy_ref',
  'ref_copy',
  'copy-ref',
  'ref-copy',
  'copy_only',
  'copy-only',
  'copy_baseline',
  'copy-baseline',
  'copy_ceiling',
  'copy-ceiling',
  'copy_bench',
  'copy-bench',
  'copy_2d',
  'copy-2d',
  'memcpy',
  'memcpy_ref',
  'memcpy-ref',
  'device_copy',
  'device-copy',
  'vector_add_ref',
  'vector-add-ref',
  'add_ref',
  'add-ref',
]);

function isPlainObject(value) {
  return value !== null && typeof value === 'object' && !Array.isArray(value);
}

function isNonEmptyString(value) {
  return typeof value === 'string' && value.trim().length > 0;
}

function isPositiveFiniteNumber(value) {
  return typeof value === 'number' && Number.isFinite(value) && value > 0;
}

function isNonNegativeFiniteNumber(value) {
  return typeof value === 'number' && Number.isFinite(value) && value >= 0;
}

function isPositiveSafeInteger(value) {
  return typeof value === 'number' && Number.isSafeInteger(value) && value >= 1;
}

function isNonNegativeSafeInteger(value) {
  return typeof value === 'number' && Number.isSafeInteger(value) && value >= 0;
}

/**
 * Parse a KernelForge shape string (lowercase 'x', positive safe integers).
 * Returns an array of dimensions or null if malformed or incompatible with op.
 */
export function parseShape(op, shape) {
  if (typeof shape !== 'string' || shape.length === 0) {
    return null;
  }
  const parts = shape.split('x');
  const expectedDims =
    op === 'matmul' ? 3 : op === 'transpose' ? 2 : op === 'reduce' || op === 'vector' ? 1 : 0;
  if (expectedDims === 0 || parts.length !== expectedDims) {
    return null;
  }
  const dims = [];
  for (const part of parts) {
    if (!/^[1-9]\d*$/.test(part)) {
      return null;
    }
    const n = Number(part);
    if (!Number.isSafeInteger(n) || n <= 0) {
      return null;
    }
    dims.push(n);
  }
  return dims;
}

export function isTransferScope(scope) {
  return TRANSFER_SCOPES.includes(scope);
}

export function isValidBackendScope(backend, scope) {
  const allowed = VALID_SCOPES_BY_BACKEND[backend];
  return Array.isArray(allowed) && allowed.includes(scope);
}

export function getBaselineVariant(backend, op) {
  const byOp = BASELINE_BY_BACKEND_OP[backend];
  if (!byOp || !Object.prototype.hasOwnProperty.call(byOp, op)) {
    return null;
  }
  return byOp[op];
}

export function isCopyReferenceVariant(variant) {
  if (typeof variant !== 'string') {
    return false;
  }
  const lower = variant.toLowerCase();
  return (
    COPY_VARIANT_NAMES.has(lower) ||
    lower.startsWith('memcpy_') ||
    lower.startsWith('memcpy-')
  );
}

/**
 * Canonical collision-free JSON tuple for measurement uniqueness.
 */
export function makeMeasurementKey(row) {
  return JSON.stringify([
    row.run_id,
    row.backend,
    row.device,
    row.op,
    row.shape,
    row.variant,
    row.dtype,
    row.scope,
  ]);
}

/**
 * Canonical collision-free JSON tuple for baseline pairing (omits variant).
 */
export function makeGroupKey(row) {
  return JSON.stringify([
    row.run_id,
    row.backend,
    row.device,
    row.op,
    row.shape,
    row.dtype,
    row.scope,
  ]);
}

/**
 * Compute documented theoretical work/traffic metrics from op, shape, and median_ms.
 * Clearly distinguishes contract-specified formulas from minimum-traffic assumptions.
 */
export function deriveMetrics(op, shape, medianMs, scope) {
  const result = {
    gflops: null,
    gbps: null,
    gflopsAssumption: null,
    gbpsAssumption: null,
    transferBytes: null,
  };
  if (!isPositiveFiniteNumber(medianMs)) {
    return result;
  }
  const dims = parseShape(op, shape);
  if (!dims) {
    return result;
  }
  const denom = medianMs * 1e6;

  if (op === 'matmul') {
    const [m, n, k] = dims;
    const ops = 2 * m * n * k;
    const bytes = (m * k + k * n + m * n) * 4;
    if (scope === 'h2d') {
      result.transferBytes = (m * k + k * n) * 4;
      result.gbps = result.transferBytes / denom;
      result.gbpsAssumption = 'Host-to-device input matrices A[M,K] + B[K,N] (FP32, 4 B/elem)';
      return result;
    }
    if (scope === 'd2h') {
      result.transferBytes = m * n * 4;
      result.gbps = result.transferBytes / denom;
      result.gbpsAssumption = 'Device-to-host output matrix C[M,N] (FP32, 4 B/elem)';
      return result;
    }
    if (Number.isFinite(ops)) {
      result.gflops = ops / denom;
      result.gflopsAssumption = 'Contract formula: 2*M*N*K / (median_ms * 1e6)';
    }
    if (Number.isFinite(bytes)) {
      result.gbps = bytes / denom;
      result.gbpsAssumption = 'Minimum cold-cache traffic assumption: (M*K + K*N + M*N)*4 / (median_ms * 1e6)';
    }
    return result;
  }

  if (op === 'transpose') {
    const [m, n] = dims;
    const elemBytes = m * n * 4;
    if (scope === 'h2d' || scope === 'd2h') {
      result.transferBytes = elemBytes;
      result.gbps = elemBytes / denom;
      result.gbpsAssumption =
        scope === 'h2d'
          ? 'Host-to-device input matrix M*N (FP32, 4 B/elem)'
          : 'Device-to-host output matrix N*M (FP32, 4 B/elem)';
      return result;
    }
    const bytes = 2 * elemBytes;
    if (Number.isFinite(bytes)) {
      result.gbps = bytes / denom;
      result.gbpsAssumption = 'Contract formula: 2*M*N*4 / (median_ms * 1e6) (1 read + 1 write)';
    }
    return result;
  }

  if (op === 'reduce') {
    const [n] = dims;
    if (scope === 'h2d') {
      result.transferBytes = n * 4;
      result.gbps = result.transferBytes / denom;
      result.gbpsAssumption = 'Host-to-device input vector N (FP32, 4 B/elem)';
      return result;
    }
    if (scope === 'd2h') {
      result.transferBytes = 4;
      result.gbps = result.transferBytes / denom;
      result.gbpsAssumption = 'Device-to-host scalar sum (1 FP32, 4 B)';
      return result;
    }
    const ops = Math.max(0, n - 1);
    const bytes = (n + 1) * 4;
    if (ops > 0 && Number.isFinite(ops)) {
      result.gflops = ops / denom;
      result.gflopsAssumption = 'Assumption: (N - 1) FP32 additions / (median_ms * 1e6)';
    }
    if (Number.isFinite(bytes)) {
      result.gbps = bytes / denom;
      result.gbpsAssumption = 'Minimum traffic assumption: (N + 1)*4 / (median_ms * 1e6) (read N + write 1)';
    }
    return result;
  }

  if (op === 'vector') {
    const [n] = dims;
    if (scope === 'h2d') {
      result.transferBytes = 2 * n * 4;
      result.gbps = result.transferBytes / denom;
      result.gbpsAssumption = 'Host-to-device input vectors x and y: 2*N*4 B (FP32)';
      return result;
    }
    if (scope === 'd2h') {
      result.transferBytes = n * 4;
      result.gbps = result.transferBytes / denom;
      result.gbpsAssumption = 'Device-to-host output vector: N*4 B (FP32)';
      return result;
    }
    const ops = 2 * n;
    const bytes = 3 * n * 4;
    if (Number.isFinite(ops)) {
      result.gflops = ops / denom;
      result.gflopsAssumption = 'Assumption: 2*N FLOPs (1 mul + 1 add for 2*x + y) / (median_ms * 1e6)';
    }
    if (Number.isFinite(bytes)) {
      result.gbps = bytes / denom;
      result.gbpsAssumption = 'Minimum traffic assumption: 3*N*4 / (median_ms * 1e6) (read x, read y, write out)';
    }
    return result;
  }

  return result;
}

/**
 * Validate top-level KernelForge v1 measurement document header.
 * Does not check fixture=true (that belongs to production import validation).
 */
export function validateDocumentHeader(doc) {
  if (!isPlainObject(doc)) {
    throw new TypeError('Measurement document must be a JSON object.');
  }
  if (
    typeof doc.schema_version !== 'number' ||
    !Number.isInteger(doc.schema_version) ||
    doc.schema_version !== SUPPORTED_SCHEMA_VERSION
  ) {
    throw new Error(
      `Unsupported schema_version: expected integer ${SUPPORTED_SCHEMA_VERSION}, got ${String(doc.schema_version)}.`
    );
  }
  if (!isNonEmptyString(doc.run_id)) {
    throw new Error('Document run_id must be a nonempty string.');
  }
  if (!Array.isArray(doc.rows)) {
    throw new Error('Document rows must be an array.');
  }
}

// Same allowance as qa/verify_results.py: six decimals or six significant digits.
const timeAllowance = (ms) => 1e-6 + 1e-5 * Math.abs(ms);

/**
 * Find statistics that no set of samples could produce, and rates that do not follow
 * from shape and median. The browser has no raw samples, so this is a plausibility
 * check. qa/verify_results.py remains the authority.
 */
function findContradictions(row) {
  const found = [];
  const known = (v) => v !== null && v !== undefined;
  const above = (a, b) => known(a) && known(b) && a > b + timeAllowance(b);
  if (above(row.min_ms, row.max_ms)) found.push('min_ms exceeds max_ms');
  for (const field of ['median_ms', 'p95_ms', 'mean_ms']) {
    if (above(row.min_ms, row[field])) found.push(`${field} is below min_ms`);
    if (above(row[field], row.max_ms)) found.push(`${field} exceeds max_ms`);
  }
  if (above(row.median_ms, row.p95_ms)) found.push('median_ms exceeds p95_ms');
  if (known(row.min_ms) && known(row.max_ms) && above(row.stddev_ms, row.max_ms - row.min_ms)) {
    found.push('stddev_ms exceeds the sample range');
  }
  const derived = deriveMetrics(row.op, row.shape, row.median_ms, row.scope);
  for (const field of ['gflops', 'gbps']) {
    if (!known(row[field])) continue;
    const want = isCopyReferenceVariant(row.variant) && field === 'gflops' ? null : derived[field];
    if (want === null) {
      found.push(`${field} reported for work that has no such rate`);
    } else if (Math.abs(row[field] - want) > 1e-6 + want * (1e-5 + timeAllowance(row.median_ms) / row.median_ms)) {
      found.push(`${field} does not follow from shape and median_ms (reported ${row[field]}, expected ${want})`);
    }
  }
  return found;
}

/**
 * Inspect a single measurement row and return { ok, reasons }.
 * When strictContract is true, optional statistical fields are also type-checked
 * and skipped/failed rows are checked against contract null rules.
 */
export function inspectRow(row, expectedRunId, { strictContract = false } = {}) {
  const reasons = [];

  if (!isPlainObject(row)) {
    return { ok: false, reasons: ['Row is not an object'] };
  }

  if (!isNonEmptyString(row.run_id)) {
    reasons.push('Missing or empty run_id');
  } else if (row.run_id !== expectedRunId) {
    reasons.push(`Mismatched run_id ("${row.run_id}" !== "${expectedRunId}")`);
  }

  for (const field of ['backend', 'device', 'op', 'shape', 'variant', 'dtype', 'scope']) {
    if (!isNonEmptyString(row[field])) {
      reasons.push(`Missing or empty ${field}`);
    }
  }

  if (isNonEmptyString(row.backend) && !SUPPORTED_BACKENDS.includes(row.backend)) {
    reasons.push(`Unsupported backend "${row.backend}"`);
  }

  if (isNonEmptyString(row.dtype) && !SUPPORTED_DTYPES.includes(row.dtype)) {
    reasons.push(`Unsupported dtype "${row.dtype}"`);
  }

  if (isNonEmptyString(row.op) && !SUPPORTED_OPS.includes(row.op)) {
    reasons.push(`Unsupported op "${row.op}"`);
  } else if (isNonEmptyString(row.op) && isNonEmptyString(row.shape) && !parseShape(row.op, row.shape)) {
    reasons.push(`Invalid shape "${row.shape}" for op "${row.op}"`);
  }

  if (
    isNonEmptyString(row.backend) &&
    SUPPORTED_BACKENDS.includes(row.backend) &&
    isNonEmptyString(row.scope) &&
    !isValidBackendScope(row.backend, row.scope)
  ) {
    reasons.push(`Invalid backend/scope pair "${row.backend}"/"${row.scope}"`);
  }

  if (row.status !== 'ok') {
    if (row.status === 'skipped' || row.status === 'failed') {
      const detail = typeof row.reason === 'string' && row.reason.trim() ? `: ${row.reason.trim()}` : '';
      reasons.push(`Status is "${row.status}"${detail}`);
    } else {
      reasons.push(`Invalid status "${String(row.status)}"`);
    }
  }

  if (row.correct !== true) {
    if (typeof row.correct === 'boolean') {
      reasons.push('correct is false');
    } else {
      reasons.push(`Invalid non-boolean correct (${typeof row.correct})`);
    }
  }

  if (!isPositiveSafeInteger(row.iterations)) {
    reasons.push(`iterations must be a positive integer (got ${typeof row.iterations === 'number' ? row.iterations : typeof row.iterations})`);
  }

  if (!isNonNegativeSafeInteger(row.warmup)) {
    reasons.push(`warmup must be a nonnegative integer (got ${typeof row.warmup === 'number' ? row.warmup : typeof row.warmup})`);
  }

  if (!isPositiveFiniteNumber(row.median_ms)) {
    reasons.push(
      `median_ms must be a positive finite number (got ${typeof row.median_ms === 'number' ? String(row.median_ms) : typeof row.median_ms})`
    );
  }

  if (strictContract && reasons.length === 0) {
    for (const field of OPTIONAL_POSITIVE_TIMING_FIELDS) {
      if (Object.prototype.hasOwnProperty.call(row, field) && row[field] !== null && row[field] !== undefined) {
        if (!isPositiveFiniteNumber(row[field])) {
          reasons.push(`${field} must be a positive finite number or null`);
        }
      }
    }
    for (const field of OPTIONAL_NONNEG_FIELDS) {
      if (Object.prototype.hasOwnProperty.call(row, field) && row[field] !== null && row[field] !== undefined) {
        if (!isNonNegativeFiniteNumber(row[field])) {
          reasons.push(`${field} must be a nonnegative finite number or null`);
        }
      }
    }
    if (reasons.length === 0) {
      reasons.push(...findContradictions(row));
    }
    if (Object.prototype.hasOwnProperty.call(row, 'reason') && typeof row.reason !== 'string') {
      reasons.push('reason must be a string');
    }
  }

  return { ok: reasons.length === 0, reasons };
}

/**
 * Summarize a KernelForge v1 measurement document.
 *
 * Returns an array of exactly { index, median_ms, speedup } objects for eligible
 * rows, preserving input order and 0-based source row index.
 *
 * Throws on unsupported schema_version, absent/malformed run_id or rows array,
 * and duplicate measurement keys among eligible rows.
 */
export function summarize(doc) {
  validateDocumentHeader(doc);

  const seenKeys = new Set();
  const eligible = [];
  const baselines = new Map();

  for (let index = 0; index < doc.rows.length; index++) {
    const row = doc.rows[index];
    const check = inspectRow(row, doc.run_id, { strictContract: false });
    if (!check.ok) {
      continue;
    }

    const key = makeMeasurementKey(row);
    if (seenKeys.has(key)) {
      throw new Error(`Duplicate measurement key at row ${index}: ${key}`);
    }
    seenKeys.add(key);

    eligible.push({ index, row });

    if (!isTransferScope(row.scope)) {
      const baselineVariant = getBaselineVariant(row.backend, row.op);
      if (baselineVariant !== null && row.variant === baselineVariant) {
        const groupKey = makeGroupKey(row);
        baselines.set(groupKey, row);
      }
    }
  }

  return eligible.map(({ index, row }) => {
    let speedup = null;
    if (!isTransferScope(row.scope) && !isCopyReferenceVariant(row.variant)) {
      const baselineVariant = getBaselineVariant(row.backend, row.op);
      if (baselineVariant !== null && row.variant !== baselineVariant) {
        const groupKey = makeGroupKey(row);
        const baselineRow = baselines.get(groupKey);
        if (baselineRow && isPositiveFiniteNumber(baselineRow.median_ms)) {
          const ratio = baselineRow.median_ms / row.median_ms;
          if (isPositiveFiniteNumber(ratio)) {
            speedup = ratio;
          }
        }
      }
    }
    return {
      index,
      median_ms: row.median_ms,
      speedup,
    };
  });
}

/**
 * Full analysis helper for the dashboard UI.
 * Never mutates input doc. Refuses fixture=true unless allowFixtures is explicitly true.
 * Returns eligible rows enriched with baseline info and derived metrics, plus
 * excluded rows with detailed reasons and counts.
 */
export function analyzeDocument(doc, { allowFixtures = false, strictContract = true } = {}) {
  validateDocumentHeader(doc);

  // CSV v1 has no fixture column. Reserve a portable run id prefix so that
  // test exports cannot lose their label on a CSV to JSON round trip.
  const isFixture = doc.fixture === true || /^test[-_ ]only(?:[-_ ]|$)/i.test(doc.run_id.trim());
  if (isFixture && !allowFixtures) {
    throw new Error(
      'Synthetic fixture documents (fixture=true) are refused in production mode. Real measured benchmarks are required.'
    );
  }
  if (doc.fixture !== undefined && typeof doc.fixture !== 'boolean') {
    throw new Error('Document fixture flag must be a boolean when present.');
  }

  const seenKeys = new Set();
  const eligibleRaw = [];
  const excluded = [];
  const baselines = new Map();
  const mixedRunIds = new Set();
  const reasonCounts = new Map();
  const backendsPresent = new Set();

  const recordReason = (reason) => {
    const bucket = reason.split(' (')[0].split(': ')[0];
    reasonCounts.set(bucket, (reasonCounts.get(bucket) || 0) + 1);
  };

  for (let index = 0; index < doc.rows.length; index++) {
    const row = doc.rows[index];
    if (isPlainObject(row) && isNonEmptyString(row.run_id) && row.run_id !== doc.run_id) {
      mixedRunIds.add(row.run_id);
    }

    const check = inspectRow(row, doc.run_id, { strictContract });
    if (!check.ok) {
      for (const r of check.reasons) {
        recordReason(r);
      }
      excluded.push({
        index,
        row: isPlainObject(row) ? { ...row } : row,
        reasons: check.reasons,
      });
      continue;
    }

    const key = makeMeasurementKey(row);
    if (seenKeys.has(key)) {
      throw new Error(`Duplicate measurement key at row ${index}: ${key}`);
    }
    seenKeys.add(key);

    backendsPresent.add(row.backend);
    eligibleRaw.push({ index, row });

    if (!isTransferScope(row.scope)) {
      const baselineVariant = getBaselineVariant(row.backend, row.op);
      if (baselineVariant !== null && row.variant === baselineVariant) {
        baselines.set(makeGroupKey(row), row);
      }
    }
  }

  const eligible = eligibleRaw.map(({ index, row }) => {
    const transfer = isTransferScope(row.scope);
    const copyRef = isCopyReferenceVariant(row.variant);
    const baselineVariant = transfer ? null : getBaselineVariant(row.backend, row.op);
    const isBaseline = baselineVariant !== null && row.variant === baselineVariant;
    let baselineMedianMs = null;
    let speedup = null;
    let speedupNote = null;

    if (transfer) {
      speedupNote = 'Transfer scope (no speedup)';
    } else if (copyRef) {
      speedupNote = 'Reference copy variant (no speedup)';
    } else if (isBaseline) {
      speedupNote = `Baseline (${baselineVariant})`;
      baselineMedianMs = row.median_ms;
    } else if (baselineVariant !== null) {
      const baselineRow = baselines.get(makeGroupKey(row));
      if (baselineRow && isPositiveFiniteNumber(baselineRow.median_ms)) {
        const ratio = baselineRow.median_ms / row.median_ms;
        if (isPositiveFiniteNumber(ratio)) {
          speedup = ratio;
          baselineMedianMs = baselineRow.median_ms;
          speedupNote = ratio < 1 ? `Slower than ${baselineVariant}` : `vs ${baselineVariant}`;
        } else {
          speedupNote = 'Invalid speedup ratio';
        }
      } else {
        speedupNote = `Missing matching baseline (${baselineVariant})`;
      }
    } else {
      speedupNote = 'No baseline defined';
    }

    const derived = deriveMetrics(row.op, row.shape, row.median_ms, row.scope);
    const reportedGflops = isNonNegativeFiniteNumber(row.gflops) ? row.gflops : null;
    const reportedGbps = isNonNegativeFiniteNumber(row.gbps) ? row.gbps : null;

    return {
      index,
      row: { ...row },
      groupKey: makeGroupKey(row),
      baselineVariant,
      isBaseline,
      isTransfer: transfer,
      isCopyReference: copyRef,
      baselineMedianMs,
      speedup,
      speedupNote,
      gflops: reportedGflops !== null ? reportedGflops : derived.gflops,
      gflopsSource:
        reportedGflops !== null ? 'reported' : derived.gflops !== null ? 'derived' : 'unavailable',
      gflopsAssumption: reportedGflops !== null ? 'Reported in measurement file' : derived.gflopsAssumption,
      gbps: reportedGbps !== null ? reportedGbps : derived.gbps,
      gbpsSource:
        reportedGbps !== null ? 'reported' : derived.gbps !== null ? 'derived' : 'unavailable',
      gbpsAssumption: reportedGbps !== null ? 'Reported in measurement file' : derived.gbpsAssumption,
    };
  });

  const reasonSummary = Array.from(reasonCounts.entries())
    .map(([reason, count]) => ({ reason, count }))
    .sort((a, b) => b.count - a.count || a.reason.localeCompare(b.reason));

  const hasCpu = backendsPresent.has('cpu');
  const hasCuda = backendsPresent.has('cuda');
  let dataState = 'mixed';
  if (doc.rows.length === 0) {
    dataState = 'empty';
  } else if (eligible.length === 0) {
    dataState = 'no_eligible';
  } else if (hasCpu && !hasCuda) {
    dataState = 'cpu_only';
  } else if (hasCuda && !hasCpu) {
    dataState = 'cuda_only';
  }

  return {
    schema_version: doc.schema_version,
    run_id: doc.run_id,
    fixture: isFixture,
    totalRows: doc.rows.length,
    eligible,
    excluded,
    reasonSummary,
    mixedRunIds: Array.from(mixedRunIds).sort(),
    hasCpu,
    hasCuda,
    dataState,
  };
}
