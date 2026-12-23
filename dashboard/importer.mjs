/**
 * KernelForge v1 — Strict local JSON and RFC 4180 CSV importer.
 *
 * Pure ES module (works in Node 20+ and browsers with zero external imports).
 * Production mode refuses fixture=true documents. No silent coercion of
 * booleans, integers, floats, headers, or mixed run_ids.
 */

import { CSV_COLUMNS, analyzeDocument } from './metrics.mjs';

const STRICT_INT_RE = /^-?\d+$/;
const STRICT_FLOAT_RE = /^-?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?$/;

const INT_FIELDS = new Set(['iterations', 'warmup']);
const FLOAT_FIELDS = new Set([
  'median_ms',
  'p95_ms',
  'min_ms',
  'max_ms',
  'mean_ms',
  'stddev_ms',
  'gflops',
  'gbps',
]);
const BOOL_FIELDS = new Set(['correct']);

function stripBom(text) {
  return text.charCodeAt(0) === 0xfeff ? text.slice(1) : text;
}

/**
 * Parse RFC 4180 CSV text into an array of row arrays (strings).
 * Supports CRLF/LF/CR, quoted fields with commas, embedded newlines,
 * and doubled quotes (""). Rejects unclosed quotes and trailing junk
 * after a closing quote.
 */
export function parseCsvRecords(rawText) {
  if (typeof rawText !== 'string') {
    throw new TypeError('CSV input must be a string.');
  }
  const text = stripBom(rawText);
  if (text.trim().length === 0) {
    throw new Error('CSV input is empty.');
  }

  const records = [];
  let row = [];
  let field = '';
  let inQuotes = false;
  let fieldWasQuoted = false;
  let afterClosingQuote = false;
  let i = 0;

  while (i < text.length) {
    const ch = text[i];

    if (inQuotes) {
      if (ch === '"') {
        if (i + 1 < text.length && text[i + 1] === '"') {
          field += '"';
          i += 2;
          continue;
        }
        inQuotes = false;
        afterClosingQuote = true;
        i += 1;
        continue;
      }
      field += ch;
      i += 1;
      continue;
    }

    if (afterClosingQuote) {
      if (ch === ',') {
        row.push(field);
        field = '';
        fieldWasQuoted = false;
        afterClosingQuote = false;
        i += 1;
        continue;
      }
      if (ch === '\r' || ch === '\n') {
        row.push(field);
        records.push(row);
        row = [];
        field = '';
        fieldWasQuoted = false;
        afterClosingQuote = false;
        if (ch === '\r' && i + 1 < text.length && text[i + 1] === '\n') {
          i += 2;
        } else {
          i += 1;
        }
        continue;
      }
      throw new Error(`Malformed CSV: unexpected character ${JSON.stringify(ch)} after closing quote at offset ${i}.`);
    }

    if (ch === '"') {
      if (field.length !== 0) {
        throw new Error(`Malformed CSV: unexpected quote inside unquoted field at offset ${i}.`);
      }
      inQuotes = true;
      fieldWasQuoted = true;
      i += 1;
      continue;
    }

    if (ch === ',') {
      row.push(field);
      field = '';
      fieldWasQuoted = false;
      i += 1;
      continue;
    }

    if (ch === '\r' || ch === '\n') {
      row.push(field);
      // Skip a single blank line only at EOF.
      const isTrailingBlank =
        row.length === 1 && row[0] === '' && !fieldWasQuoted && i + 1 >= text.length;
      if (!isTrailingBlank) {
        records.push(row);
      }
      row = [];
      field = '';
      fieldWasQuoted = false;
      if (ch === '\r' && i + 1 < text.length && text[i + 1] === '\n') {
        i += 2;
      } else {
        i += 1;
      }
      continue;
    }

    field += ch;
    i += 1;
  }

  if (inQuotes) {
    throw new Error('Malformed CSV: unclosed quoted field at end of file.');
  }

  if (row.length > 0 || field.length > 0 || fieldWasQuoted || afterClosingQuote) {
    row.push(field);
    records.push(row);
  }

  return records;
}

function parseCsvCell(column, rawValue) {
  if (BOOL_FIELDS.has(column)) {
    if (rawValue === 'true') return true;
    if (rawValue === 'false') return false;
    return rawValue; // Preserved as invalid non-boolean string so inspectRow flags it.
  }
  if (INT_FIELDS.has(column)) {
    if (rawValue === '') return null;
    if (!STRICT_INT_RE.test(rawValue)) return rawValue;
    const n = Number(rawValue);
    if (!Number.isSafeInteger(n)) return rawValue;
    return n === 0 ? 0 : n;
  }
  if (FLOAT_FIELDS.has(column)) {
    if (rawValue === '') return null;
    if (!STRICT_FLOAT_RE.test(rawValue)) return rawValue;
    const n = Number(rawValue);
    if (!Number.isFinite(n)) return rawValue;
    return n === 0 ? 0 : n;
  }
  return rawValue;
}

/**
 * Convert KernelForge v1 CSV text into a measurement document object.
 * Enforces exact contract header order, column count per row, and single run_id.
 */
export function parseCsvDocument(rawText) {
  const records = parseCsvRecords(rawText);
  if (records.length === 0) {
    throw new Error('CSV input has no header row.');
  }

  const header = records[0];
  if (header.length !== CSV_COLUMNS.length) {
    throw new Error(
      `Invalid CSV header: expected ${CSV_COLUMNS.length} columns (${CSV_COLUMNS.join(', ')}), got ${header.length}.`
    );
  }
  for (let i = 0; i < CSV_COLUMNS.length; i++) {
    if (header[i] !== CSV_COLUMNS[i]) {
      throw new Error(
        `Invalid CSV header at column ${i + 1}: expected "${CSV_COLUMNS[i]}", got "${header[i]}".`
      );
    }
  }

  const rows = [];
  const runIds = new Set();

  for (let r = 1; r < records.length; r++) {
    const cells = records[r];
    if (cells.length === 1 && cells[0] === '' && r === records.length - 1) {
      continue;
    }
    if (cells.length !== CSV_COLUMNS.length) {
      throw new Error(
        `Malformed CSV row ${r + 1}: expected ${CSV_COLUMNS.length} columns, got ${cells.length}.`
      );
    }
    const obj = {};
    for (let c = 0; c < CSV_COLUMNS.length; c++) {
      const col = CSV_COLUMNS[c];
      obj[col] = parseCsvCell(col, cells[c]);
    }
    if (typeof obj.run_id === 'string' && obj.run_id.trim().length > 0) {
      runIds.add(obj.run_id);
    }
    rows.push(obj);
  }

  if (runIds.size > 1) {
    const list = Array.from(runIds).sort().join(', ');
    throw new Error(
      `Mixed run_id values detected in CSV (${list}). A single benchmarks.csv must contain exactly one run invocation.`
    );
  }

  if (rows.length === 0) {
    throw new Error(
      'CSV contains only the header row and no run_id. Cannot determine run identity from an empty CSV.'
    );
  }

  const runId = runIds.size === 1 ? Array.from(runIds)[0] : '';
  if (!runId) {
    throw new Error('CSV rows are missing a nonempty run_id.');
  }

  return {
    schema_version: 1,
    run_id: runId,
    rows,
  };
}

/**
 * Parse strict JSON measurement document. Rejects fixture=true unless explicitly allowed.
 */
export function parseJsonDocument(rawText) {
  if (typeof rawText !== 'string') {
    throw new TypeError('JSON input must be a string.');
  }
  const text = stripBom(rawText);
  if (text.trim().length === 0) {
    throw new Error('JSON input is empty.');
  }

  let parsed;
  try {
    parsed = JSON.parse(text);
  } catch (err) {
    throw new Error(`Invalid JSON syntax: ${err.message}`);
  }

  if (
    parsed !== null &&
    typeof parsed === 'object' &&
    !Array.isArray(parsed) &&
    !('schema_version' in parsed) &&
    !('rows' in parsed) &&
    'compiler' in parsed &&
    'os' in parsed
  ) {
    throw new Error(
      'This file looks like hardware.json metadata. Import benchmarks.json or benchmarks.csv as the measurement file.'
    );
  }

  return parsed;
}

/**
 * Parse and validate a KernelForge v1 JSON or CSV payload end-to-end.
 * formatHint: 'auto' | 'json' | 'csv'
 */
export function importMeasurements(rawText, { formatHint = 'auto', filename = '', allowFixtures = false } = {}) {
  if (typeof rawText !== 'string' || stripBom(rawText).trim().length === 0) {
    throw new Error('Empty input: choose or paste a KernelForge benchmarks.json or benchmarks.csv file.');
  }

  let format = formatHint;
  if (format === 'auto') {
    const lowerName = String(filename || '').toLowerCase();
    const trimmed = stripBom(rawText).trimStart();
    if (lowerName.endsWith('.csv')) {
      format = 'csv';
    } else if (lowerName.endsWith('.json')) {
      format = 'json';
    } else if (trimmed.startsWith('{') || trimmed.startsWith('[')) {
      format = 'json';
    } else {
      format = 'csv';
    }
  }

  let doc;
  if (format === 'json') {
    doc = parseJsonDocument(rawText);
  } else if (format === 'csv') {
    doc = parseCsvDocument(rawText);
  } else {
    throw new Error(`Unsupported import format "${format}". Expected JSON or CSV.`);
  }

  const analysis = analyzeDocument(doc, { allowFixtures, strictContract: true });
  return {
    format,
    filename: filename || null,
    analysis,
  };
}

/**
 * Parse optional hardware.json metadata safely for display alongside a run.
 */
export function parseHardwareMetadata(rawText) {
  const text = stripBom(String(rawText ?? ''));
  if (!text.trim()) {
    throw new Error('hardware.json input is empty.');
  }
  let parsed;
  try {
    parsed = JSON.parse(text);
  } catch (err) {
    throw new Error(`Invalid hardware.json syntax: ${err.message}`);
  }
  if (parsed === null || typeof parsed !== 'object' || Array.isArray(parsed)) {
    throw new Error('hardware.json must be a JSON object.');
  }
  const fields = [
    'run_id',
    'backend',
    'device',
    'os',
    'compiler',
    'flags',
    'driver',
    'toolkit',
    'compute_capability',
    'seed',
  ];
  const out = {};
  for (const key of fields) {
    const val = parsed[key];
    if (val === undefined || val === null) {
      out[key] = null;
    } else if (typeof val === 'string' || typeof val === 'number' || typeof val === 'boolean') {
      out[key] = val;
    } else {
      throw new Error(`hardware.json field "${key}" must be a scalar or null.`);
    }
  }
  return out;
}
