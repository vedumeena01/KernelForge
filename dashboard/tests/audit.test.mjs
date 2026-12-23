// One regression test per browser defect found by the final audit.
// All rows, adapters and devices here are TEST ONLY synthetic stand-ins.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { analyzeDocument } from '../metrics.mjs';
import { compareMatrices, makeDeterministicMatrix, transposeCpu } from '../../webgpu/cpu-ref.mjs';

const row = (patch = {}) => ({
  run_id: 'audit', backend: 'cuda', device: 'TEST-DEV', op: 'transpose', shape: '1000x1000', variant: 'naive',
  dtype: 'fp32', scope: 'kernel', status: 'ok', correct: true, iterations: 30, warmup: 5,
  median_ms: 4, p95_ms: 4.2, min_ms: 3.9, max_ms: 4.3, mean_ms: 4.05, stddev_ms: 0.1, gflops: null, gbps: 2, reason: '', ...patch,
});
const analyze = (patch) => analyzeDocument({ schema_version: 1, run_id: 'audit', rows: [row(patch)] });

test('audit: statistics that no samples could produce are excluded', () => {
  assert.equal(analyze().eligible.length, 1);
  for (const [patch, reason] of [
    [{ median_ms: 99, gbps: null }, 'median_ms exceeds max_ms'],
    [{ median_ms: 1, gbps: null }, 'median_ms is below min_ms'],
    [{ p95_ms: 3.95 }, 'median_ms exceeds p95_ms'],
    [{ p95_ms: 9 }, 'p95_ms exceeds max_ms'],
    [{ mean_ms: 3 }, 'mean_ms is below min_ms'],
    [{ min_ms: 5 }, 'min_ms exceeds max_ms'],
    [{ stddev_ms: 50 }, 'stddev_ms exceeds the sample range'],
  ]) {
    const { eligible, excluded } = analyze(patch);
    assert.equal(eligible.length, 0, reason);
    assert.ok(excluded[0].reasons.includes(reason), `${reason}: ${excluded[0].reasons}`);
  }
});

test('audit: reported rates must follow from shape and median', () => {
  const ok = [
    {}, { gbps: 2.00001 }, { gbps: null }, { variant: 'copy' },
    { scope: 'h2d', gbps: 1 },
    { op: 'matmul', shape: '100x100x100', gflops: 0.5, gbps: null },
    { op: 'reduce', shape: '1000001', variant: 'basic', gflops: 0.25, gbps: (4 * 1000002) / 4e6 },
    { op: 'vector', shape: '1000000', variant: 'fused', gflops: 0.5, gbps: 3 },
  ];
  for (const patch of ok) assert.equal(analyze(patch).eligible.length, 1, JSON.stringify(patch));
  const bad = [
    { gbps: 2000 }, { gbps: 2.01 }, { gflops: 5 }, { variant: 'copy', gflops: 5 }, { scope: 'h2d', gbps: 2 },
    { op: 'matmul', shape: '100x100x100', gflops: 500, gbps: null },
  ];
  for (const patch of bad) {
    const { eligible, excluded } = analyze(patch);
    assert.equal(eligible.length, 0, JSON.stringify(patch));
    assert.match(excluded[0].reasons.join(), /does not follow|no such rate/);
  }
});

test('audit: every lab input element is distinct, so any wrong index is visible', () => {
  for (const [r, c] of [[512, 512], [31, 37], [1, 512]]) {
    for (const seed of [0, 1234, -5, Number.MAX_SAFE_INTEGER]) {
      const m = makeDeterministicMatrix(r, c, seed);
      assert.equal(new Set(m).size, r * c);
      assert.ok(m.every((v) => Number.isInteger(v * 8) && Math.abs(v) <= 2 ** 14));
    }
  }
  // The old pattern repeated every 257 rows, so this wrong read used to pass.
  const [R, C] = [512, 512];
  const a = makeDeterministicMatrix(R, C, 1234);
  const good = transposeCpu(a, R, C);
  const bad = good.slice();
  for (let c = 0; c < C; c++) bad[c * R] = a[257 * C + c];
  assert.equal(compareMatrices(good, bad, 0).mismatchCount, C);
});

// ---- the lab controller itself, on a minimal DOM and a mock WebGPU device

class Node {
  constructor(id = '') {
    Object.assign(this, { id, children: [], className: '', dataset: {}, options: [], checked: false, disabled: false, value: '', width: 8, height: 8, on: {} });
    this.text = '';
  }
  get textContent() { return this.text + this.children.map((c) => c.textContent).join(' '); }
  set textContent(t) { this.text = String(t); this.children = []; }
  get valueAsNumber() { return Number(this.value); }
  appendChild(n) { this.children.push(n); return n; }
  replaceChildren(...n) { this.text = ''; this.children = n; }
  replaceWith() {}
  setAttribute() {}
  getAttribute() { return null; }
  addEventListener(type, f) { this.on[type] = f; }
  getContext(kind) {
    return kind === '2d' ? { createImageData: (w, h) => ({ data: new Uint8ClampedArray(w * h * 4) }), putImageData() {} } : null;
  }
}

function mockGpu(produce) {
  const calls = { devices: 0 };
  const buffer = (spec) => ({
    spec, data: new ArrayBuffer(spec.size),
    async mapAsync() { await new Promise((r) => setTimeout(r, 5)); },
    getMappedRange() { return this.data; }, unmap() {},
  });
  const device = {
    lost: new Promise(() => {}), pushErrorScope() {}, popErrorScope: async () => null, destroy() {},
    createShaderModule: () => ({}), createComputePipelineAsync: async () => ({ getBindGroupLayout: () => ({}) }),
    createBuffer: buffer, createBindGroup: () => ({}),
    queue: { writeBuffer(b, _, data) { if (data instanceof Float32Array) device.input = data; }, submit() {} },
    createCommandEncoder: () => ({
      beginComputePass: () => ({ setPipeline() {}, setBindGroup() {}, dispatchWorkgroups() {}, end() {} }),
      copyBufferToBuffer(_, __, target) { new Float32Array(target.data).set(produce(device.input)); }, finish: () => ({}),
    }),
  };
  return { calls, requestAdapter: async () => ({ features: new Set(), info: { vendor: 'TEST ONLY mock' }, requestDevice: async () => { calls.devices++; return device; } }) };
}

async function loadLab(name, produce) {
  const nodes = new Map();
  const get = (id) => nodes.get(id) ?? nodes.set(id, new Node(id)).get(id);
  Object.assign(get('rows-input'), { value: '31' });
  Object.assign(get('cols-input'), { value: '37' });
  Object.assign(get('seed-input'), { value: '1234' });
  const gpu = mockGpu(produce);
  globalThis.document = { getElementById: get, createElement: () => new Node(), createElementNS: () => new Node() };
  globalThis.window = { location: { search: '' } };
  globalThis.GPUBufferUsage = new Proxy({}, { get: () => 1 });
  globalThis.GPUMapMode = { READ: 1 };
  Object.defineProperty(globalThis, 'navigator', { value: { gpu }, configurable: true });
  await import(`../../webgpu/app.mjs?${name}`);
  await new Promise((r) => setTimeout(r, 0));
  const idle = async () => { do await new Promise((r) => setTimeout(r, 10)); while (get('run-btn').disabled); };
  return { get, gpu, idle };
}

test('audit: a second click during a run does not mix results', async () => {
  const lab = await loadLab('double', (input) => transposeCpu(input, 31, 37));
  lab.get('run-btn').on.click();
  lab.get('run-btn').on.click();
  lab.get('run-cpu-btn').on.click();
  assert.equal(lab.get('run-btn').disabled, true);
  await lab.idle();
  assert.equal(lab.gpu.calls.devices, 1);
  const labels = lab.get('compute-metrics-grid').children.map((c) => c.children[0].textContent);
  assert.equal(labels.length, new Set(labels).size, labels.join());
  assert.match(lab.get('compute-backend-badge').textContent, /WEBGPU \(WGSL\)/);
  lab.get('run-cpu-btn').on.click();
  await lab.idle();
  assert.match(lab.get('compute-backend-badge').textContent, /CPU REFERENCE/);
});

test('audit: wrong WebGPU output raises an error state, not a success badge', async () => {
  const lab = await loadLab('wrong', (input) => input);
  lab.get('run-btn').on.click();
  await lab.idle();
  assert.match(lab.get('compute-backend-badge').textContent, /WRONG/);
  assert.match(lab.get('compute-alert').className, /banner-err/);
  assert.match(lab.get('compute-log').textContent, /FAIL/);
  lab.get('rows-input').value = '1.5';
  lab.get('run-btn').on.click();
  await lab.idle();
  assert.match(lab.get('compute-log').textContent, /Nothing ran/);
  // Real adapters answered in 0.0655 ms steps, so a bare four-decimal time misleads.
  assert.match(readFileSync(new URL('../../webgpu/app.mjs', import.meta.url), 'utf8'), /coarse browser clock/);
});
