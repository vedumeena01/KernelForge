// KernelForge v1 — Comprehensive offline unit, contract, security & reference tests.
// Run from project root: node --test dashboard/tests/all.test.mjs
// All inline/file datasets in this suite are TEST ONLY synthetic fixtures.

import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import path from 'node:path';

import {
  CSV_COLUMNS,
  analyzeDocument,
  deriveMetrics,
  isCopyReferenceVariant,
  makeGroupKey,
  makeMeasurementKey,
  parseShape,
  summarize,
} from '../metrics.mjs';

import {
  importMeasurements,
  parseCsvDocument,
  parseCsvRecords,
  parseHardwareMetadata,
} from '../importer.mjs';

import {
  GLSL_FRAGMENT_SHADER,
  GLSL_VERTEX_SHADER,
  buildGlslFragmentShader,
  buildTransposeWgsl,
  compareMatrices,
  computeWorkgroupDispatch,
  makeDeterministicMatrix,
  normalizeMatrixToRgba,
  samplePalette,
  transposeCpu,
  validateMatrixDims,
} from '../../webgpu/cpu-ref.mjs';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const WORK_ROOT = path.resolve(HERE, '..', '..');

const makeRow = (patch = {}) => ({
  run_id: 'unit-run-1',
  backend: 'cuda',
  device: 'TEST-DEV',
  op: 'matmul',
  shape: '31x37x17',
  variant: 'naive',
  dtype: 'fp32',
  scope: 'kernel',
  status: 'ok',
  correct: true,
  iterations: 30,
  warmup: 5,
  median_ms: 4.0,
  p95_ms: 4.2,
  min_ms: 3.9,
  max_ms: 4.3,
  mean_ms: 4.05,
  stddev_ms: 0.1,
  gflops: null,
  gbps: null,
  reason: '',
  ...patch,
});

const makeDoc = (rows, extra = {}) => ({
  schema_version: 1,
  run_id: 'unit-run-1',
  fixture: true,
  rows,
  ...extra,
});

const csvHeader = CSV_COLUMNS.join(',');

// ---------- metrics.mjs tests ----------

test('metrics: tuple keys prevent separator collisions', () => {
  const a = makeRow({ device: 'gpu|matmul', op: 'matmul' });
  const b = makeRow({ device: 'gpu', op: 'matmul|x' });
  assert.notEqual(makeMeasurementKey(a), makeMeasurementKey(b));
  assert.notEqual(makeGroupKey(a), makeGroupKey(b));

  const c = makeRow({ device: 'a","b', op: 'matmul' });
  const d = makeRow({ device: 'a', op: 'b' });
  assert.notEqual(makeMeasurementKey(c), makeMeasurementKey(d));
});

test('metrics: parseShape enforces lowercase x and op arity', () => {
  assert.deepEqual(parseShape('matmul', '31x37x17'), [31, 37, 17]);
  assert.deepEqual(parseShape('transpose', '31x37'), [31, 37]);
  assert.deepEqual(parseShape('reduce', '1003'), [1003]);
  assert.deepEqual(parseShape('vector', '1003'), [1003]);

  assert.equal(parseShape('matmul', '31X37x17'), null);
  assert.equal(parseShape('matmul', '31x37'), null);
  assert.equal(parseShape('matmul', '0x37x17'), null);
  assert.equal(parseShape('transpose', '31x37x17'), null);
  assert.equal(parseShape('reduce', '-5'), null);
  assert.equal(parseShape('vector', '010'), null);
});

test('metrics: header validation rejects bad versions, run_id, and rows', () => {
  for (const bad of [
    null,
    undefined,
    [],
    'str',
    makeDoc([], { schema_version: '1' }),
    makeDoc([], { schema_version: 2 }),
    makeDoc([], { schema_version: 1.5 }),
    makeDoc([], { schema_version: true }),
    makeDoc([], { run_id: '' }),
    makeDoc([], { run_id: '   ' }),
    makeDoc([], { run_id: 42 }),
    makeDoc([], { rows: {} }),
    makeDoc([], { rows: '[]' }),
  ]) {
    assert.throws(() => summarize(bad));
  }
});

test('metrics: duplicates among ineligible rows do not throw; eligible duplicates throw', () => {
  const twoFailed = makeDoc([
    makeRow({ status: 'failed', correct: false, median_ms: null }),
    makeRow({ status: 'failed', correct: false, median_ms: null }),
    makeRow({ variant: 'tiled', median_ms: 2 }),
  ]);
  assert.deepEqual(summarize(twoFailed), [{ index: 2, median_ms: 2, speedup: null }]);

  const twoOk = makeDoc([
    makeRow({ variant: 'tiled', median_ms: 2 }),
    makeRow({ variant: 'tiled', median_ms: 3 }),
  ]);
  assert.throws(() => summarize(twoOk));
});

test('metrics: rejects bad shape, unsupported dtype, invalid warmup/iterations, non-object rows', () => {
  const doc = makeDoc([
    null,
    'not-an-object',
    makeRow({ variant: 'badshape', shape: '31X37x17' }),
    makeRow({ variant: 'baddtype', dtype: 'fp16' }),
    makeRow({ variant: 'badop', op: 'conv2d' }),
    makeRow({ variant: 'baditer', iterations: 1.5 }),
    makeRow({ variant: 'badwarm', warmup: 0.5 }),
    makeRow({ variant: 'badbackend', backend: 'opencl' }),
    makeRow({ variant: 'valid', warmup: 0, iterations: 1, median_ms: 2.5 }),
  ]);
  assert.deepEqual(summarize(doc), [{ index: 8, median_ms: 2.5, speedup: null }]);
});

test('metrics: CPU reference pairing stays separate from CUDA and computes valid CPU speedup', () => {
  const doc = makeDoc([
    makeRow({ backend: 'cpu', device: 'CPU', scope: 'compute', variant: 'reference', median_ms: 10 }),
    makeRow({ backend: 'cpu', device: 'CPU', scope: 'compute', variant: 'blocked', median_ms: 4 }),
    makeRow({ backend: 'cpu', device: 'CPU', scope: 'end_to_end', variant: 'blocked', median_ms: 6 }),
    makeRow({ backend: 'cuda', device: 'CPU', scope: 'end_to_end', variant: 'naive', median_ms: 10 }),
    makeRow({ backend: 'cuda', device: 'CPU', scope: 'end_to_end', variant: 'tiled', median_ms: 5 }),
    makeRow({ backend: 'cpu', device: 'CPU', scope: 'h2d', variant: 'x', median_ms: 1 }),
  ]);
  assert.deepEqual(summarize(doc), [
    { index: 0, median_ms: 10, speedup: null },
    { index: 1, median_ms: 4, speedup: 2.5 },
    { index: 2, median_ms: 6, speedup: null },
    { index: 3, median_ms: 10, speedup: null },
    { index: 4, median_ms: 5, speedup: 2 },
  ]);
});

test('metrics: copy reference and transfer variants never show speedup', () => {
  assert.equal(isCopyReferenceVariant('copy'), true);
  assert.equal(isCopyReferenceVariant('copy_ref'), true);
  assert.equal(isCopyReferenceVariant('memcpy'), true);
  assert.equal(isCopyReferenceVariant('vector_add_ref'), true);
  assert.equal(isCopyReferenceVariant('tiled'), false);
  assert.equal(isCopyReferenceVariant('padded'), false);

  const doc = makeDoc([
    makeRow({ op: 'transpose', shape: '31x37', variant: 'naive', median_ms: 8 }),
    makeRow({ op: 'transpose', shape: '31x37', variant: 'copy', median_ms: 1 }),
    makeRow({ op: 'transpose', shape: '31x37', variant: 'memcpy_ref', median_ms: 1 }),
    makeRow({ op: 'transpose', shape: '31x37', variant: 'tiled', median_ms: 4 }),
    makeRow({ op: 'transpose', shape: '31x37', variant: 'padded', median_ms: 16 }),
    makeRow({ op: 'transpose', shape: '31x37', variant: 'naive', scope: 'd2h', median_ms: 2 }),
    makeRow({ op: 'transpose', shape: '31x37', variant: 'padded', scope: 'd2h', median_ms: 1 }),
  ]);
  assert.deepEqual(summarize(doc), [
    { index: 0, median_ms: 8, speedup: null },
    { index: 1, median_ms: 1, speedup: null },
    { index: 2, median_ms: 1, speedup: null },
    { index: 3, median_ms: 4, speedup: 2 },
    { index: 4, median_ms: 16, speedup: 0.5 },
    { index: 5, median_ms: 2, speedup: null },
    { index: 6, median_ms: 1, speedup: null },
  ]);
});

test('metrics: exact output object keys and no mutation', () => {
  const doc = makeDoc([makeRow({ variant: 'naive', median_ms: 7 }), makeRow({ variant: 'tiled', median_ms: 3 })]);
  const snapshot = structuredClone(doc);
  const res = summarize(doc);
  assert.deepEqual(doc, snapshot);
  for (const entry of res) {
    assert.deepEqual(Object.keys(entry).sort(), ['index', 'median_ms', 'speedup']);
  }
});

test('metrics: deriveMetrics matches contract formulas for matmul and transpose', () => {
  const mm = deriveMetrics('matmul', '10x20x30', 2, 'kernel');
  assert.equal(mm.gflops, (2 * 10 * 20 * 30) / (2 * 1e6));
  assert.equal(mm.gbps, ((10 * 30 + 30 * 20 + 10 * 20) * 4) / (2 * 1e6));

  const tr = deriveMetrics('transpose', '31x37', 4, 'kernel');
  assert.equal(tr.gflops, null);
  assert.equal(tr.gbps, (2 * 31 * 37 * 4) / (4 * 1e6));

  const h2d = deriveMetrics('transpose', '31x37', 2, 'h2d');
  assert.equal(h2d.gflops, null);
  assert.equal(h2d.gbps, (31 * 37 * 4) / (2 * 1e6));
});

test('metrics: analyzeDocument refuses fixture=true in production mode and distinguishes cpu_only', () => {
  const synth = makeDoc([makeRow()]);
  assert.throws(() => analyzeDocument(synth, { allowFixtures: false }), /fixture=true/);

  const allowed = analyzeDocument(synth, { allowFixtures: true });
  assert.equal(allowed.fixture, true);
  assert.equal(allowed.eligible.length, 1);

  const cpuOnly = analyzeDocument(
    makeDoc([makeRow({ backend: 'cpu', device: 'CPU', scope: 'compute', variant: 'reference' })], { fixture: false }),
    { allowFixtures: false }
  );
  assert.equal(cpuOnly.dataState, 'cpu_only');
  assert.equal(cpuOnly.hasCpu, true);
  assert.equal(cpuOnly.hasCuda, false);
});

test('metrics: analyzeDocument strictContract flags bad optional stats', () => {
  const doc = makeDoc(
    [
      makeRow({ variant: 'badminmax', min_ms: 5, max_ms: 3 }),
      makeRow({ variant: 'badp95', p95_ms: '4.2' }),
      makeRow({ variant: 'good' }),
    ],
    { fixture: false }
  );
  const res = analyzeDocument(doc, { allowFixtures: false, strictContract: true });
  assert.equal(res.eligible.length, 1);
  assert.equal(res.excluded.length, 2);
});

// ---------- importer.mjs tests ----------

test('importer: RFC 4180 CSV parser handles quotes, commas, doubled quotes, newlines, BOM, CRLF', () => {
  const raw =
    '\uFEFF' +
    csvHeader +
    '\r\n' +
    'run-csv,cpu,"My, ""Quoted""\nCPU",matmul,31x37x17,reference,fp32,compute,ok,true,30,5,1.5,1.6,1.4,1.7,1.51,0.05,,,ok\r\n';
  const records = parseCsvRecords(raw);
  assert.equal(records.length, 2);
  assert.equal(records[1][2], 'My, "Quoted"\nCPU');

  const doc = parseCsvDocument(raw);
  assert.equal(doc.run_id, 'run-csv');
  assert.equal(doc.rows[0].correct, true);
  assert.equal(doc.rows[0].iterations, 30);
  assert.equal(doc.rows[0].median_ms, 1.5);
  assert.equal(doc.rows[0].gflops, null);
});

test('importer: CSV rejects unclosed quotes, trailing junk, bad headers, wrong column counts, mixed runs', () => {
  assert.throws(() => parseCsvRecords('a,b\n"unclosed,2'));
  assert.throws(() => parseCsvRecords('a,b\n"ok"junk,2'));
  assert.throws(() => parseCsvDocument('wrong,header\n1,2\n'));
  assert.throws(() => parseCsvDocument(`${csvHeader}\n`));

  const reordered = [...CSV_COLUMNS].reverse().join(',');
  assert.throws(() => parseCsvDocument(`${reordered}\n${CSV_COLUMNS.map(() => 'x').join(',')}\n`));

  const shortRow = `${csvHeader}\nrun-a,cpu,CPU\n`;
  assert.throws(() => parseCsvDocument(shortRow));

  const blankMiddle =
    `${csvHeader}\n` +
    'run-a,cpu,CPU,matmul,31x37x17,reference,fp32,compute,ok,true,30,5,1,1,1,1,1,0,,,\n\n' +
    'run-a,cpu,CPU,reduce,1003,reference,fp32,compute,ok,true,30,5,1,1,1,1,1,0,,,\n';
  assert.throws(() => parseCsvDocument(blankMiddle));

  const mixedRuns =
    `${csvHeader}\n` +
    'run-a,cpu,CPU,matmul,31x37x17,reference,fp32,compute,ok,true,30,5,1,1,1,1,1,0,,,\n' +
    'run-b,cpu,CPU,reduce,1003,reference,fp32,compute,ok,true,30,5,1,1,1,1,1,0,,,\n';
  assert.throws(() => parseCsvDocument(mixedRuns), /Mixed run_id/);
});

test('importer: CSV preserves invalid booleans and numbers without coercion so inspectRow excludes them', () => {
  const raw =
    `${csvHeader}\n` +
    'run-t,cpu,CPU,matmul,31x37x17,v1,fp32,compute,ok,TRUE,30,5,1,1,1,1,1,0,,,\n' +
    'run-t,cpu,CPU,matmul,31x37x17,v2,fp32,compute,ok,true,3.5,5,1,1,1,1,1,0,,,\n' +
    'run-t,cpu,CPU,matmul,31x37x17,v3,fp32,compute,ok,true,30,5,NaN,1,1,1,1,0,,,\n' +
    'run-t,cpu,CPU,matmul,31x37x17,v4,fp32,compute,ok,true,30,5,1e999,1,1,1,1,0,,,\n' +
    'run-t,cpu,CPU,matmul,31x37x17,v5,fp32,compute,ok,true,30,5,4ms,1,1,1,1,0,,,\n' +
    'run-t,cpu,CPU,matmul,31x37x17,v6,fp32,compute,ok,true,30,5, 2.0 ,1,1,1,1,0,,,\n' +
    'run-t,cpu,CPU,matmul,31x37x17,reference,fp32,compute,ok,true,30,5,2.0,2.1,1.9,2.2,2.0,0.05,,,\n';

  const result = importMeasurements(raw, { formatHint: 'csv' });
  assert.equal(result.analysis.eligible.length, 1);
  assert.equal(result.analysis.excluded.length, 6);
  assert.equal(result.analysis.dataState, 'cpu_only');
});

test('importer: JSON fixture files, syntax errors, and hardware.json mis-drop handled cleanly', () => {
  const synthJson = readFileSync(path.join(HERE, 'fixtures', 'synthetic-valid.json'), 'utf8');
  assert.throws(() => importMeasurements(synthJson, { filename: 'synthetic-valid.json' }), /fixture=true/);

  const testLoaded = importMeasurements(synthJson, {
    filename: 'synthetic-valid.json',
    allowFixtures: true,
  });
  assert.equal(testLoaded.analysis.fixture, true);
  assert.equal(testLoaded.analysis.mixedRunIds.includes('foreign-run-99'), true);
  assert.equal(testLoaded.analysis.excluded.length, 2); // 1 skipped + 1 foreign run_id

  const synthCsv = readFileSync(path.join(HERE, 'fixtures', 'synthetic-valid.csv'), 'utf8');
  assert.throws(() => importMeasurements(synthCsv, { filename: 'synthetic-valid.csv' }), /fixture=true/);
  const csvLoaded = importMeasurements(synthCsv, { filename: 'synthetic-valid.csv', allowFixtures: true });
  assert.equal(csvLoaded.analysis.fixture, true);
  assert.equal(csvLoaded.analysis.eligible.length, 2);
  assert.equal(csvLoaded.analysis.excluded.length, 1);
  assert.equal(csvLoaded.analysis.eligible[0].row.device, 'TEST-ONLY, "Quoted" CPU');

  assert.throws(() => importMeasurements('{bad json', { formatHint: 'json' }), /Invalid JSON/);
  assert.throws(() => importMeasurements('   '), /Empty input/);
  assert.throws(
    () =>
      importMeasurements(
        JSON.stringify({ run_id: 'r1', backend: 'cpu', device: 'CPU', os: 'Windows', compiler: 'MSVC' }),
        { formatHint: 'json' }
      ),
    /hardware\.json/
  );
});

test('importer: parseHardwareMetadata validates object and scalar fields', () => {
  const meta = parseHardwareMetadata(
    JSON.stringify({
      run_id: 'r1',
      backend: 'cpu',
      device: 'CPU',
      os: 'OS',
      compiler: 'cl',
      flags: '/O2',
      driver: null,
      toolkit: null,
      compute_capability: null,
      seed: 1234,
    })
  );
  assert.equal(meta.seed, 1234);
  assert.equal(meta.driver, null);
  assert.throws(() => parseHardwareMetadata(JSON.stringify({ driver: { nested: true } })));
});

test('importer: XSS strings survive purely as inert text values', () => {
  const payload = '<img src=x onerror=alert(1)>';
  const doc = makeDoc(
    [makeRow({ device: payload, variant: 'naive', reason: '<script>alert(2)</script>' })],
    { fixture: false }
  );
  const res = importMeasurements(JSON.stringify(doc), { formatHint: 'json' });
  assert.equal(res.analysis.eligible[0].row.device, payload);
});

// ---------- webgpu/cpu-ref.mjs & shader source checks ----------

test('webgpu cpu-ref: deterministic transpose handles irregular rectangles and edges', () => {
  for (const [r, c] of [
    [31, 37],
    [37, 31],
    [1, 1],
    [1, 17],
    [17, 1],
    [16, 16],
    [64, 48],
    [127, 93],
  ]) {
    const a = makeDeterministicMatrix(r, c, 1234);
    const b = makeDeterministicMatrix(r, c, 1234);
    assert.deepEqual(a, b);

    const t = transposeCpu(a, r, c);
    // Double transpose must recover exact input bit-for-bit.
    const tt = transposeCpu(t, c, r);
    assert.deepEqual(compareMatrices(a, tt, 0).ok, true);

    // Check far corner specifically.
    assert.equal(t[(c - 1) * r + (r - 1)], a[(r - 1) * c + (c - 1)]);

    const disp = computeWorkgroupDispatch(r, c, 16);
    assert.equal(disp.workgroupsX, Math.ceil(c / 16));
    assert.equal(disp.workgroupsY, Math.ceil(r / 16));
    assert.ok(disp.totalInvocations >= r * c);
  }
});

test('webgpu cpu-ref: compareMatrices catches mismatch, length mismatch, and NaN/Infinity', () => {
  const x = new Float32Array([1, 2, 3]);
  const y = new Float32Array([1, 2.5, 3]);
  const bad = compareMatrices(x, y, 0);
  assert.equal(bad.ok, false);
  assert.equal(bad.mismatchCount, 1);
  assert.equal(bad.firstMismatch.index, 1);

  const nanArr = new Float32Array([1, Number.NaN, 3]);
  const nanCheck = compareMatrices(x, nanArr, 0);
  assert.equal(nanCheck.ok, false);
  assert.equal(nanCheck.nonFiniteCount, 1);

  const shortCheck = compareMatrices(x, new Float32Array([1, 2]), 0);
  assert.equal(shortCheck.ok, false);

  assert.throws(() => validateMatrixDims(0, 10));
  assert.throws(() => validateMatrixDims(10, 9999));
});

test('webgpu cpu-ref: palette and RGBA normalization stay bounded and valid', () => {
  const mat = makeDeterministicMatrix(31, 37, 7);
  const { rgba, minVal, maxVal } = normalizeMatrixToRgba(mat);
  assert.equal(rgba.length, 31 * 37 * 4);
  assert.ok(maxVal > minVal);
  for (let i = 3; i < rgba.length; i += 4) assert.equal(rgba[i], 255);
  assert.deepEqual(samplePalette(-1).length, 3);
  assert.deepEqual(samplePalette(2).length, 3);
});

test('webgpu shaders: WGSL bounds checks, uniform barrier, and GLSL ES 3.00 sources exist', () => {
  const wgsl = buildTransposeWgsl();
  assert.match(wgsl, /@workgroup_size\(16,\s*16,\s*1\)/);
  assert.match(wgsl, /array<array<f32,\s*17>,\s*16>/);
  assert.match(wgsl, /in_row\s*<\s*params\.rows\s*&&\s*in_col\s*<\s*params\.cols/);
  assert.match(wgsl, /out_row\s*<\s*params\.cols\s*&&\s*out_col\s*<\s*params\.rows/);
  assert.match(wgsl, /workgroupBarrier\(\)/);

  const badWgsl = buildTransposeWgsl({ injectSyntaxError: true });
  assert.match(badWgsl, /this_symbol_does_not_exist/);

  assert.match(GLSL_VERTEX_SHADER, /#version 300 es/);
  assert.match(GLSL_FRAGMENT_SHADER, /#version 300 es/);
  assert.match(GLSL_FRAGMENT_SHADER, /out vec4 fragColor/);
  assert.match(buildGlslFragmentShader({ injectSyntaxError: true }), /undefined_glsl_symbol/);
});

// ---------- static security & offline hygiene checks ----------

test('security & offline hygiene: no innerHTML, eval, remote URLs, or preloaded benchmarks', () => {
  const files = [
    'dashboard/index.html',
    'dashboard/app.mjs',
    'dashboard/charts.mjs',
    'dashboard/importer.mjs',
    'dashboard/metrics.mjs',
    'dashboard/styles.css',
    'webgpu/index.html',
    'webgpu/app.mjs',
    'webgpu/cpu-ref.mjs',
    'webgpu/styles.css',
  ];

  for (const rel of files) {
    const content = readFileSync(path.join(WORK_ROOT, rel), 'utf8');
    assert.doesNotMatch(content, /\.(innerHTML|outerHTML)\s*=/, `Unsafe HTML sink in ${rel}`);
    assert.doesNotMatch(content, /\bdocument\.write\s*\(/, `document.write in ${rel}`);
    assert.doesNotMatch(content, /\beval\s*\(|\bnew\s+Function\b/, `Dynamic eval in ${rel}`);
    const urls = content.match(/https?:\/\/[^\s"'<>)]+/g) || [];
    for (const u of urls) {
      assert.equal(u, 'http://www.w3.org/2000/svg', `Unexpected external URL ${u} in ${rel}`);
    }
    if (rel.endsWith('.html')) {
      assert.match(content, /Content-Security-Policy/, `Missing CSP in ${rel}`);
      assert.doesNotMatch(content, /\sstyle\s*=/i, `Inline style attribute violates CSP in ${rel}`);
      assert.doesNotMatch(content, /\son[a-z]+\s*=/i, `Inline event handler violates CSP in ${rel}`);
    }
  }
});
