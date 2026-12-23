/**
 * KernelForge v1 — WebGPU WGSL Transpose & WebGL2 GLSL ES Demo Controller.
 *
 * Strictly separates:
 * - Active compute backend: WEBGPU vs CPU FALLBACK vs ERROR
 * - Active render backend : WEBGL2 vs CPU CANVAS 2D FALLBACK vs ERROR
 * - Timing sources        : GPU timestamp query (when adapter supports timestamp-query)
 *                           vs wall-clock dispatch+readback / JS execution
 *
 * Never labels CPU fallback or browser GPU runs as native CUDA.
 */

import {
  MAX_DEMO_DIM,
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
} from './cpu-ref.mjs';

const params = new URLSearchParams(window.location.search);

const dom = {
  presetSelect: document.getElementById('preset-select'),
  rowsInput: document.getElementById('rows-input'),
  colsInput: document.getElementById('cols-input'),
  seedInput: document.getElementById('seed-input'),
  runBtn: document.getElementById('run-btn'),
  runCpuBtn: document.getElementById('run-cpu-btn'),
  simNoWebGpu: document.getElementById('sim-no-webgpu'),
  simNoWebGl2: document.getElementById('sim-no-webgl2'),
  simBadWgsl: document.getElementById('sim-bad-wgsl'),
  simBadGlsl: document.getElementById('sim-bad-glsl'),
  computeBadge: document.getElementById('compute-backend-badge'),
  renderBadge: document.getElementById('render-backend-badge'),
  computeAlert: document.getElementById('compute-alert'),
  renderAlert: document.getElementById('render-alert'),
  computeGrid: document.getElementById('compute-metrics-grid'),
  computeLog: document.getElementById('compute-log'),
  renderLog: document.getElementById('render-log'),
  canvasIn: document.getElementById('canvas-input'),
  canvasOut: document.getElementById('canvas-output'),
  captionIn: document.getElementById('caption-input'),
  captionOut: document.getElementById('caption-output'),
  previewIn: document.getElementById('preview-input'),
  previewOut: document.getElementById('preview-output'),
  wgslSource: document.getElementById('wgsl-source'),
  glslVertSource: document.getElementById('glsl-vert-source'),
  glslFragSource: document.getElementById('glsl-frag-source'),
  envSummary: document.getElementById('env-summary'),
};

// Apply URL test flags if provided (non-destructive diagnostic toggles).
if (params.get('disableWebGPU') === '1') dom.simNoWebGpu.checked = true;
if (params.get('disableWebGL2') === '1') dom.simNoWebGl2.checked = true;
if (params.get('badWgsl') === '1') dom.simBadWgsl.checked = true;
if (params.get('badGlsl') === '1') dom.simBadGlsl.checked = true;

// Always populate canonical shader sources via textContent.
dom.wgslSource.textContent = buildTransposeWgsl({ injectSyntaxError: false });
dom.glslVertSource.textContent = GLSL_VERTEX_SHADER;
dom.glslFragSource.textContent = GLSL_FRAGMENT_SHADER;

function el(tag, className = '', text = null) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== null) node.textContent = String(text);
  return node;
}

function setBadge(node, cls, text) {
  node.className = `badge ${cls}`;
  node.textContent = text;
}

function showAlert(node, typeClass, title, body) {
  node.className = `banner ${typeClass}`;
  node.replaceChildren(el('strong', '', title), el('p', '', body));
}

function clearAlert(node) {
  node.className = 'banner hidden';
  node.replaceChildren();
}

function addKv(grid, label, value, sub = '') {
  const card = el('div', 'kv-card');
  card.appendChild(el('div', 'kv-label', label));
  card.appendChild(el('div', 'kv-value', value));
  if (sub) card.appendChild(el('div', 'kv-sub', sub));
  grid.appendChild(card);
}

function formatCornerPreview(mat, rows, cols) {
  const sampleR = Math.min(rows, 4);
  const sampleC = Math.min(cols, 5);
  const lines = [`shape: ${rows} x ${cols} (showing top-left ${sampleR}x${sampleC} + bottom-right corner)`];
  for (let r = 0; r < sampleR; r++) {
    const vals = [];
    for (let c = 0; c < sampleC; c++) {
      vals.push(mat[r * cols + c].toFixed(3).padStart(7, ' '));
    }
    lines.push(`r=${String(r).padStart(2, ' ')}: ${vals.join(' ')}`);
  }
  const lr = rows - 1;
  const lc = cols - 1;
  lines.push(`last [${lr}, ${lc}] = ${mat[lr * cols + lc].toFixed(3)}`);
  return lines.join('\n');
}

function reportStaticEnvironment() {
  const hasGpuApi = typeof navigator !== 'undefined' && 'gpu' in navigator && Boolean(navigator.gpu);
  let hasWebGl2Api = false;
  try {
    const probe = document.createElement('canvas');
    hasWebGl2Api = Boolean(probe.getContext('webgl2'));
  } catch {
    hasWebGl2Api = false;
  }
  dom.envSummary.textContent =
    `Browser API probe — navigator.gpu: ${hasGpuApi ? 'present (adapter probe runs on click)' : 'unavailable'} | ` +
    `WebGL2 context: ${hasWebGl2Api ? 'available' : 'unavailable'}. ` +
    `Note: API presence does not guarantee hardware GPU execution (software adapters or missing drivers may still fail).`;
}

/**
 * Execute WGSL compute transpose on WebGPU.
 * Returns detailed metadata including separate wall-clock vs optional GPU timestamp timing.
 */
async function runWebGpuTranspose(input, rows, cols, { injectSyntaxError = false } = {}) {
  if (dom.simNoWebGpu.checked) {
    throw new Error('WebGPU disabled by diagnostic toggle (simulated unsupported browser / missing adapter).');
  }
  if (typeof navigator === 'undefined' || !navigator.gpu) {
    throw new Error('navigator.gpu is unavailable in this browser.');
  }

  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) {
    throw new Error('navigator.gpu.requestAdapter() returned null (no WebGPU adapter available).');
  }

  const supportsTimestamp = adapter.features ? adapter.features.has('timestamp-query') : false;
  const requiredFeatures = supportsTimestamp ? ['timestamp-query'] : [];
  const device = await adapter.requestDevice({ requiredFeatures });

  let deviceLostMessage = null;
  device.lost.then((info) => {
    deviceLostMessage = `WebGPU device lost (${info.reason || 'unknown'}): ${info.message || ''}`;
  });

  const wgsl = buildTransposeWgsl({ injectSyntaxError });
  const dispatch = computeWorkgroupDispatch(rows, cols, 16);

  try {
    device.pushErrorScope('validation');
    const shaderModule = device.createShaderModule({ label: 'kf_transpose_wgsl', code: wgsl });
    if (typeof shaderModule.getCompilationInfo === 'function') {
      const info = await shaderModule.getCompilationInfo();
      const errors = info.messages.filter((m) => m.type === 'error');
      if (errors.length > 0) {
        const formatted = errors
          .map((m) => `line ${m.lineNum}:${m.linePos} ${m.message}`)
          .join(' | ');
        await device.popErrorScope();
        throw new Error(`WGSL shader compilation failed: ${formatted}`);
      }
    }

    const pipeline = await device.createComputePipelineAsync({
      label: 'kf_transpose_pipeline',
      layout: 'auto',
      compute: { module: shaderModule, entryPoint: 'main' },
    });

    const validationErrAfterPipe = await device.popErrorScope();
    if (validationErrAfterPipe) {
      throw new Error(`WebGPU pipeline validation error: ${validationErrAfterPipe.message}`);
    }

    const byteSize = input.byteLength;
    const uniformData = new Uint32Array([rows, cols, 0, 0]);
    const uniformBuf = device.createBuffer({
      size: uniformData.byteLength,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    const srcBuf = device.createBuffer({
      size: byteSize,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    const dstBuf = device.createBuffer({
      size: byteSize,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    });
    const readBuf = device.createBuffer({
      size: byteSize,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });

    device.queue.writeBuffer(uniformBuf, 0, uniformData);
    device.queue.writeBuffer(srcBuf, 0, input);

    let querySet = null;
    let resolveBuf = null;
    let timestampReadBuf = null;
    if (supportsTimestamp) {
      querySet = device.createQuerySet({ type: 'timestamp', count: 2 });
      resolveBuf = device.createBuffer({
        size: 16,
        usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC,
      });
      timestampReadBuf = device.createBuffer({
        size: 16,
        usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
      });
    }

    const bindGroup = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: uniformBuf } },
        { binding: 1, resource: { buffer: srcBuf } },
        { binding: 2, resource: { buffer: dstBuf } },
      ],
    });

    const tWallStart = performance.now();
    device.pushErrorScope('validation');
    const encoder = device.createCommandEncoder();
    const passDesc = supportsTimestamp
      ? {
          timestampWrites: {
            querySet,
            beginningOfPassWriteIndex: 0,
            endOfPassWriteIndex: 1,
          },
        }
      : undefined;
    const pass = encoder.beginComputePass(passDesc);
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.dispatchWorkgroups(dispatch.workgroupsX, dispatch.workgroupsY, 1);
    pass.end();

    encoder.copyBufferToBuffer(dstBuf, 0, readBuf, 0, byteSize);
    if (supportsTimestamp) {
      encoder.resolveQuerySet(querySet, 0, 2, resolveBuf, 0);
      encoder.copyBufferToBuffer(resolveBuf, 0, timestampReadBuf, 0, 16);
    }

    device.queue.submit([encoder.finish()]);
    await readBuf.mapAsync(GPUMapMode.READ);
    const outCopy = new Float32Array(readBuf.getMappedRange().slice(0));
    readBuf.unmap();

    let gpuTimestampMs = null;
    if (supportsTimestamp) {
      await timestampReadBuf.mapAsync(GPUMapMode.READ);
      const ticks = new BigUint64Array(timestampReadBuf.getMappedRange().slice(0));
      timestampReadBuf.unmap();
      if (ticks.length >= 2 && ticks[1] >= ticks[0]) {
        gpuTimestampMs = Number(ticks[1] - ticks[0]) / 1e6;
      }
    }

    const wallMs = performance.now() - tWallStart;
    const postErr = await device.popErrorScope();
    if (postErr) {
      throw new Error(`WebGPU dispatch validation error: ${postErr.message}`);
    }
    if (deviceLostMessage) {
      throw new Error(deviceLostMessage);
    }

    const adapterInfo = adapter.info || {};
    const isFallback = Boolean(adapter.isFallbackAdapter || adapterInfo.isFallbackAdapter);
    const baseLabel = [adapterInfo.vendor, adapterInfo.architecture, adapterInfo.description]
      .filter(Boolean)
      .join(' ') || 'WebGPU adapter (details hidden by browser)';
    const adapterLabel = isFallback ? `${baseLabel} [fallback/software adapter]` : baseLabel;

    return {
      backend: 'webgpu',
      adapterLabel,
      supportsTimestamp,
      gpuTimestampMs,
      wallClockMs: wallMs,
      dispatch,
      output: outCopy,
    };
  } finally {
    try {
      device.destroy();
    } catch {
      // Ignore destroy errors during cleanup.
    }
  }
}

/**
 * Compile a GLSL ES shader and surface full getShaderInfoLog on failure.
 */
function compileGlslShader(gl, type, source, label) {
  const shader = gl.createShader(type);
  if (!shader) throw new Error(`Failed to allocate ${label} shader object.`);
  gl.shaderSource(shader, source);
  gl.compileShader(shader);
  if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
    const log = gl.getShaderInfoLog(shader) || 'Unknown GLSL compile error.';
    gl.deleteShader(shader);
    throw new Error(`${label} compilation failed: ${log.trim()}`);
  }
  return shader;
}

/**
 * Render one matrix onto canvas via WebGL2 (GLSL ES 3.00).
 * Keeps a separate fresh-canvas fallback path for honest error handling.
 */
function renderMatrixWebGl2(canvas, matrix, rows, cols, { injectSyntaxError = false } = {}) {
  if (dom.simNoWebGl2.checked) {
    throw new Error('WebGL2 disabled by diagnostic toggle (simulated unavailable WebGL2).');
  }

  const gl = canvas.getContext('webgl2', { antialias: false, preserveDrawingBuffer: true });
  if (!gl) {
    throw new Error('WebGL2 context unavailable in this browser.');
  }

  const vertSource = GLSL_VERTEX_SHADER;
  const fragSource = buildGlslFragmentShader({ injectSyntaxError });
  let vs = null;
  let fs = null;
  let program = null;
  let tex = null;
  let buf = null;

  try {
    vs = compileGlslShader(gl, gl.VERTEX_SHADER, vertSource, 'GLSL vertex shader');
    fs = compileGlslShader(gl, gl.FRAGMENT_SHADER, fragSource, 'GLSL fragment shader');

    program = gl.createProgram();
    gl.attachShader(program, vs);
    gl.attachShader(program, fs);
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
      const log = gl.getProgramInfoLog(program) || 'Unknown program link error.';
      throw new Error(`GLSL program link failed: ${log.trim()}`);
    }

    const { rgba } = normalizeMatrixToRgba(matrix);

    gl.viewport(0, 0, canvas.width, canvas.height);
    gl.clearColor(0.03, 0.05, 0.08, 1.0);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.useProgram(program);

    const verts = new Float32Array([
      -1, -1, 0, 0,
       1, -1, 1, 0,
      -1,  1, 0, 1,
       1,  1, 1, 1,
    ]);
    buf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    gl.bufferData(gl.ARRAY_BUFFER, verts, gl.STATIC_DRAW);

    const aPos = gl.getAttribLocation(program, 'a_pos');
    const aUv = gl.getAttribLocation(program, 'a_uv');
    gl.enableVertexAttribArray(aPos);
    gl.vertexAttribPointer(aPos, 2, gl.FLOAT, false, 16, 0);
    gl.enableVertexAttribArray(aUv);
    gl.vertexAttribPointer(aUv, 2, gl.FLOAT, false, 16, 8);

    tex = gl.createTexture();
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, cols, rows, 0, gl.RGBA, gl.UNSIGNED_BYTE, rgba);

    gl.uniform1i(gl.getUniformLocation(program, 'u_tex'), 0);
    gl.uniform2f(gl.getUniformLocation(program, 'u_dims'), cols, rows);

    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    const err = gl.getError();
    if (err !== gl.NO_ERROR) {
      throw new Error(`WebGL2 draw error code: ${err}`);
    }

    return {
      backend: 'webgl2',
      renderer: gl.getParameter(gl.RENDERER) || 'WebGL2 renderer (string unavailable)',
    };
  } finally {
    if (tex) gl.deleteTexture(tex);
    if (buf) gl.deleteBuffer(buf);
    if (program) gl.deleteProgram(program);
    if (vs) gl.deleteShader(vs);
    if (fs) gl.deleteShader(fs);
  }
}

/**
 * Honest CPU Canvas 2D fallback renderer. Uses a separate canvas replacement
 * if a WebGL2 context already owns the existing canvas element.
 */
function ensureCanvasForMode(existingCanvas, want2d) {
  // Browsers prohibit mixing webgl2 and 2d contexts on the same canvas node.
  const currentMode = existingCanvas.dataset.ctxMode || '';
  const targetMode = want2d ? '2d' : 'webgl2';
  if (!currentMode || currentMode === targetMode) {
    existingCanvas.dataset.ctxMode = targetMode;
    return existingCanvas;
  }
  const clone = document.createElement('canvas');
  clone.id = existingCanvas.id;
  clone.width = existingCanvas.width;
  clone.height = existingCanvas.height;
  clone.setAttribute('aria-label', existingCanvas.getAttribute('aria-label') || 'Matrix heatmap');
  clone.dataset.ctxMode = targetMode;
  existingCanvas.replaceWith(clone);
  return clone;
}

function renderMatrixCpu2d(canvas, matrix, rows, cols) {
  const ctx = canvas.getContext('2d');
  if (!ctx) {
    throw new Error('CPU Canvas 2D fallback context is unavailable.');
  }
  const { rgba } = normalizeMatrixToRgba(matrix);
  const img = ctx.createImageData(canvas.width, canvas.height);
  for (let py = 0; py < canvas.height; py++) {
    const r = Math.min(rows - 1, Math.floor((py / canvas.height) * rows));
    for (let px = 0; px < canvas.width; px++) {
      const c = Math.min(cols - 1, Math.floor((px / canvas.width) * cols));
      const norm = rgba[(r * cols + c) * 4] / 255;
      const [cr, cg, cb] = samplePalette(norm);
      const idx = (py * canvas.width + px) * 4;
      img.data[idx] = cr;
      img.data[idx + 1] = cg;
      img.data[idx + 2] = cb;
      img.data[idx + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
}

function renderVisuals(input, output, rows, cols) {
  const injectBadGlsl = dom.simBadGlsl.checked;
  clearAlert(dom.renderAlert);
  const errors = [];
  let webglRenderer = null;

  try {
    dom.canvasIn = ensureCanvasForMode(dom.canvasIn, false);
    dom.canvasOut = ensureCanvasForMode(dom.canvasOut, false);
    const infoIn = renderMatrixWebGl2(dom.canvasIn, input, rows, cols, { injectSyntaxError: injectBadGlsl });
    renderMatrixWebGl2(dom.canvasOut, output, cols, rows, { injectSyntaxError: injectBadGlsl });
    webglRenderer = infoIn.renderer;
    setBadge(dom.renderBadge, 'badge-webgl', 'ACTIVE RENDERER: WEBGL2 (GLSL ES 3.00)');
    dom.renderLog.className = 'log-box';
    dom.renderLog.textContent =
      `Rendered via WebGL2 (GLSL ES 3.00). Input [${rows}x${cols}] and transposed output [${cols}x${rows}]. ` +
      `GL RENDERER: ${webglRenderer}`;
  } catch (err) {
    errors.push(err instanceof Error ? err.message : String(err));
    try {
      dom.canvasIn = ensureCanvasForMode(dom.canvasIn, true);
      dom.canvasOut = ensureCanvasForMode(dom.canvasOut, true);
      renderMatrixCpu2d(dom.canvasIn, input, rows, cols);
      renderMatrixCpu2d(dom.canvasOut, output, cols, rows);
      setBadge(dom.renderBadge, 'badge-cpu', 'ACTIVE RENDERER: CPU CANVAS 2D FALLBACK');
      showAlert(
        dom.renderAlert,
        'banner-warn',
        'WebGL2 shader/context failed — fell back to CPU Canvas 2D (NOT WebGL2)',
        errors.join(' | ')
      );
      dom.renderLog.className = 'log-box is-error';
      dom.renderLog.textContent = `WebGL2 error: ${errors.join(' | ')}\nFallback: CPU Canvas 2D rendered honestly.`;
    } catch (fallbackErr) {
      setBadge(dom.renderBadge, 'badge-err', 'RENDERER ERROR');
      showAlert(
        dom.renderAlert,
        'banner-err',
        'Both WebGL2 and CPU Canvas 2D rendering failed',
        `${errors.join(' | ')} | Fallback: ${fallbackErr.message}`
      );
      dom.renderLog.className = 'log-box is-error';
      dom.renderLog.textContent = `WebGL2 error: ${errors.join(' | ')}\nCPU fallback error: ${fallbackErr.message}`;
    }
  }

  dom.captionIn.textContent = `${rows} x ${cols}`;
  dom.captionOut.textContent = `${cols} x ${rows}`;
}

// Only one run at a time: overlapping runs would mix their cards and canvases.
let running = false;

async function runExperiment(options) {
  if (running) return;
  running = true;
  dom.runBtn.disabled = dom.runCpuBtn.disabled = true;
  try {
    await experiment(options);
  } finally {
    running = false;
    dom.runBtn.disabled = dom.runCpuBtn.disabled = false;
  }
}

async function experiment({ forceCpu = false } = {}) {
  clearAlert(dom.computeAlert);
  dom.computeGrid.replaceChildren();

  let dims;
  let seed;
  try {
    const r = dom.rowsInput.valueAsNumber;
    const c = dom.colsInput.valueAsNumber;
    seed = dom.seedInput.valueAsNumber;
    if (!Number.isSafeInteger(seed)) throw new RangeError('Seed must be a safe integer.');
    dims = validateMatrixDims(r, c);
  } catch (err) {
    setBadge(dom.computeBadge, 'badge-err', 'INVALID DIMENSIONS');
    showAlert(dom.computeAlert, 'banner-err', 'Invalid matrix dimensions', `${err.message} (max ${MAX_DEMO_DIM})`);
    dom.computeLog.className = 'log-box is-error';
    dom.computeLog.textContent = 'Nothing ran. The images below belong to the previous run.';
    return;
  }

  const { rows, cols } = dims;
  const input = makeDeterministicMatrix(rows, cols, seed);
  const tCpuStart = performance.now();
  const cpuExpected = transposeCpu(input, rows, cols);
  const cpuMs = performance.now() - tCpuStart;
  const dispatch = computeWorkgroupDispatch(rows, cols, 16);

  let output = cpuExpected;
  let usedBackend = 'cpu';
  let gpuInfo = null;
  let computeErr = null;

  if (!forceCpu) {
    try {
      gpuInfo = await runWebGpuTranspose(input, rows, cols, {
        injectSyntaxError: dom.simBadWgsl.checked,
      });
      output = gpuInfo.output;
      usedBackend = 'webgpu';
    } catch (err) {
      computeErr = err instanceof Error ? err.message : String(err);
      usedBackend = 'cpu_fallback';
      output = cpuExpected;
    }
  }

  const check = compareMatrices(cpuExpected, output, 0);

  if (usedBackend === 'webgpu') {
    if (check.ok) {
      setBadge(dom.computeBadge, 'badge-webgpu', 'ACTIVE COMPUTE: WEBGPU (WGSL)');
    } else {
      setBadge(dom.computeBadge, 'badge-err', 'WEBGPU RESULT IS WRONG');
      showAlert(
        dom.computeAlert,
        'banner-err',
        'WebGPU output does not match the CPU reference',
        `${check.reason}. Do not use the timings of this run.`
      );
    }
    addKv(dom.computeGrid, 'Active Compute', 'WebGPU (WGSL)', gpuInfo.adapterLabel);
    addKv(
      dom.computeGrid,
      'GPU Timestamp Time',
      gpuInfo.gpuTimestampMs !== null ? `${gpuInfo.gpuTimestampMs.toFixed(4)} ms` : 'Unavailable',
      gpuInfo.supportsTimestamp
        ? gpuInfo.gpuTimestampMs === 0
          ? 'Below browser timestamp-query quantization resolution (tiny workload)'
          : 'One pass on a coarse browser clock (steps near 0.07 to 0.1 ms); not a benchmark'
        : 'Adapter lacks timestamp-query feature'
    );
    addKv(
      dom.computeGrid,
      'Wall-Clock Roundtrip',
      `${gpuInfo.wallClockMs.toFixed(3)} ms`,
      'Encode, submit (with queued uploads) and mapAsync readback'
    );
    dom.computeLog.className = check.ok ? 'log-box' : 'log-box is-error';
    dom.computeLog.textContent =
      `WebGPU compute pipeline ran for ${rows}x${cols} -> ${cols}x${rows}. ` +
      `CPU reference check: ${check.ok ? 'PASS' : 'FAIL'} (maxAbsDiff=${check.maxAbsDiff}). ` +
      `This browser WebGPU run is NOT native CUDA.`;
  } else if (usedBackend === 'cpu_fallback') {
    setBadge(dom.computeBadge, 'badge-cpu', 'ACTIVE COMPUTE: CPU FALLBACK (JS)');
    showAlert(
      dom.computeAlert,
      dom.simBadWgsl.checked ? 'banner-err' : 'banner-warn',
      dom.simBadWgsl.checked
        ? 'WGSL shader error caught — fell back to deterministic CPU reference (NOT WebGPU)'
        : 'WebGPU unavailable — using deterministic CPU fallback (NOT WebGPU / NOT CUDA)',
      computeErr
    );
    addKv(dom.computeGrid, 'Active Compute', 'CPU Fallback (JS)', 'WebGPU did NOT execute');
    addKv(dom.computeGrid, 'GPU Timestamp Time', 'N/A', 'No GPU compute pass executed');
    addKv(dom.computeGrid, 'CPU Wall-Clock', `${cpuMs.toFixed(3)} ms`, 'JavaScript Float32Array transpose');
    dom.computeLog.className = 'log-box is-error';
    dom.computeLog.textContent = `WebGPU failure: ${computeErr}\nFallback: deterministic CPU reference computed ${rows}x${cols} -> ${cols}x${rows}.`;
  } else {
    setBadge(dom.computeBadge, 'badge-cpu', 'ACTIVE COMPUTE: CPU REFERENCE (JS)');
    addKv(dom.computeGrid, 'Active Compute', 'CPU Reference (JS)', 'Requested explicitly');
    addKv(dom.computeGrid, 'GPU Timestamp Time', 'N/A', 'No GPU compute pass executed');
    addKv(dom.computeGrid, 'CPU Wall-Clock', `${cpuMs.toFixed(3)} ms`, 'JavaScript Float32Array transpose');
    dom.computeLog.className = 'log-box';
    dom.computeLog.textContent = `Ran deterministic CPU transpose reference only (${rows}x${cols} -> ${cols}x${rows}). WebGPU was not invoked.`;
  }

  addKv(
    dom.computeGrid,
    'Dispatch Geometry',
    `${dispatch.workgroupsX} x ${dispatch.workgroupsY} x 1`,
    `tile 16x16 · ${dispatch.activeElements}/${dispatch.totalInvocations} active threads`
  );
  addKv(
    dom.computeGrid,
    'CPU Validation',
    check.ok ? 'PASS' : 'FAIL',
    `maxAbsDiff=${check.maxAbsDiff} · mismatches=${check.mismatchCount} · nonFinite=${check.nonFiniteCount}`
  );
  addKv(dom.computeGrid, 'CPU Reference Time', `${cpuMs.toFixed(3)} ms`, 'Wall-clock JS reference check');

  dom.previewIn.textContent = formatCornerPreview(input, rows, cols);
  dom.previewOut.textContent = formatCornerPreview(output, cols, rows);

  renderVisuals(input, output, rows, cols);
}

for (const field of [dom.rowsInput, dom.colsInput]) {
  field.addEventListener('input', () => {
    const shape = dom.rowsInput.value + 'x' + dom.colsInput.value;
    dom.presetSelect.value = Array.from(dom.presetSelect.options).some(opt => opt.value === shape)
      ? shape : 'custom';
  });
}

dom.presetSelect.addEventListener('change', () => {
  const [r, c] = dom.presetSelect.value.split('x');
  if (r && c) {
    dom.rowsInput.value = r;
    dom.colsInput.value = c;
  }
});

dom.runBtn.addEventListener('click', () => runExperiment({ forceCpu: false }));
dom.runCpuBtn.addEventListener('click', () => runExperiment({ forceCpu: true }));

reportStaticEnvironment();
runExperiment({ forceCpu: true });
