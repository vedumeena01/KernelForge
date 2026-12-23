/**
 * KernelForge v1 — Pure CPU transpose reference, shader sources, and validation helpers.
 *
 * Zero DOM dependencies so Node 20+ tests and browser WebGPU/WebGL2 Lab share
 * the exact same reference math, dispatch geometry, and shader source code.
 */

export const WORKGROUP_SIZE_X = 16;
export const WORKGROUP_SIZE_Y = 16;
export const MAX_DEMO_DIM = 512;
const UNIQUE_CODES = 2 ** 18; // MAX_DEMO_DIM squared

export function validateMatrixDims(rows, cols) {
  if (!Number.isSafeInteger(rows) || !Number.isSafeInteger(cols)) {
    throw new RangeError('Matrix dimensions must be safe integers.');
  }
  if (rows < 1 || cols < 1) {
    throw new RangeError('Matrix dimensions must be positive integers (>= 1).');
  }
  if (rows > MAX_DEMO_DIM || cols > MAX_DEMO_DIM) {
    throw new RangeError(`Demo dimensions must be <= ${MAX_DEMO_DIM} per side (got ${rows}x${cols}).`);
  }
  return { rows, cols, count: rows * cols };
}

/**
 * Deterministic FP32 matrix generator using exact dyadic fractions (k / 8).
 * Every element is distinct up to the 512 x 512 limit: an odd multiplier is a bijection
 * modulo 2^18. A repeating pattern would let some wrong indices pass the CPU comparison.
 * Guarantees identical bit-for-bit input across CPU, WGSL, and WebGL2 without shared PRNG state.
 */
export function makeDeterministicMatrix(rows, cols, seed = 1234) {
  validateMatrixDims(rows, cols);
  if (!Number.isSafeInteger(seed)) {
    throw new RangeError('Seed must be a safe integer.');
  }
  const out = new Float32Array(rows * cols);
  const s = ((seed % UNIQUE_CODES) + UNIQUE_CODES) % UNIQUE_CODES;
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      // Exact integers in [-2^17, 2^17) divided by 8 -> exact in IEEE-754 FP32.
      const code = (Math.imul(r * cols + c, 1029) + s) % UNIQUE_CODES;
      out[r * cols + c] = (code - UNIQUE_CODES / 2) / 8;
    }
  }
  return out;
}

/**
 * Row-major FP32 matrix transpose reference: input[rows, cols] -> output[cols, rows].
 */
export function transposeCpu(input, rows, cols) {
  const { count } = validateMatrixDims(rows, cols);
  if (!(input instanceof Float32Array) || input.length !== count) {
    throw new TypeError(`Expected Float32Array of length ${count}.`);
  }
  const output = new Float32Array(count);
  for (let r = 0; r < rows; r++) {
    const rowOffset = r * cols;
    for (let c = 0; c < cols; c++) {
      output[c * rows + r] = input[rowOffset + c];
    }
  }
  return output;
}

/**
 * Compute explicit 2D workgroup dispatch counts for a tile size of 16x16.
 */
export function computeWorkgroupDispatch(rows, cols, tileDim = WORKGROUP_SIZE_X) {
  validateMatrixDims(rows, cols);
  return {
    tileDim,
    workgroupsX: Math.ceil(cols / tileDim),
    workgroupsY: Math.ceil(rows / tileDim),
    workgroupsZ: 1,
    totalInvocations: Math.ceil(cols / tileDim) * Math.ceil(rows / tileDim) * tileDim * tileDim,
    activeElements: rows * cols,
  };
}

/**
 * Compare expected and actual FP32 matrices. Catches length mismatches, NaN/Infinity,
 * and absolute differences exceeding tolerance.
 */
export function compareMatrices(expected, actual, tolerance = 0) {
  if (!(expected instanceof Float32Array) || !(actual instanceof Float32Array)) {
    throw new TypeError('Both matrices must be Float32Array instances.');
  }
  if (expected.length !== actual.length) {
    return {
      ok: false,
      reason: `Length mismatch: expected ${expected.length}, got ${actual.length}`,
      maxAbsDiff: Infinity,
      mismatchCount: Math.max(expected.length, actual.length),
      nonFiniteCount: 0,
      firstMismatch: null,
    };
  }

  let maxAbsDiff = 0;
  let mismatchCount = 0;
  let nonFiniteCount = 0;
  let firstMismatch = null;

  for (let i = 0; i < expected.length; i++) {
    const e = expected[i];
    const a = actual[i];
    if (!Number.isFinite(e) || !Number.isFinite(a)) {
      nonFiniteCount += 1;
      mismatchCount += 1;
      if (!firstMismatch) {
        firstMismatch = { index: i, expected: e, actual: a, diff: NaN };
      }
      continue;
    }
    const diff = Math.abs(e - a);
    if (diff > maxAbsDiff) {
      maxAbsDiff = diff;
    }
    if (diff > tolerance) {
      mismatchCount += 1;
      if (!firstMismatch) {
        firstMismatch = { index: i, expected: e, actual: a, diff };
      }
    }
  }

  return {
    ok: mismatchCount === 0 && nonFiniteCount === 0,
    reason:
      mismatchCount === 0 && nonFiniteCount === 0
        ? 'Exact match within tolerance'
        : `${mismatchCount} mismatch(es), ${nonFiniteCount} non-finite value(s)`,
    maxAbsDiff,
    mismatchCount,
    nonFiniteCount,
    firstMismatch,
  };
}

/**
 * Normalize an FP32 matrix into RGBA8 bytes (0..255 in R channel, A=255) for
 * portable WebGL2 NEAREST sampling (avoids float-texture extension variance).
 */
export function normalizeMatrixToRgba(matrix) {
  let minVal = Infinity;
  let maxVal = -Infinity;
  for (let i = 0; i < matrix.length; i++) {
    const v = matrix[i];
    if (Number.isFinite(v)) {
      if (v < minVal) minVal = v;
      if (v > maxVal) maxVal = v;
    }
  }
  if (!Number.isFinite(minVal) || !Number.isFinite(maxVal)) {
    minVal = 0;
    maxVal = 1;
  }
  const span = maxVal - minVal > 0 ? maxVal - minVal : 1;
  const rgba = new Uint8Array(matrix.length * 4);
  for (let i = 0; i < matrix.length; i++) {
    const v = matrix[i];
    const norm = Number.isFinite(v) ? Math.min(1, Math.max(0, (v - minVal) / span)) : 0;
    const byte = Math.round(norm * 255);
    const o = i * 4;
    rgba[o] = byte;
    rgba[o + 1] = byte;
    rgba[o + 2] = byte;
    rgba[o + 3] = 255;
  }
  return { rgba, minVal, maxVal };
}

/**
 * Perceptual 5-stop color ramp matching our GLSL ES fragment shader for
 * CPU Canvas 2D fallback (explicitly labeled as CPU fallback).
 */
export function samplePalette(t) {
  const x = Math.min(1, Math.max(0, t));
  const stops = [
    [0.0, 15, 23, 58],
    [0.25, 34, 94, 168],
    [0.5, 42, 170, 160],
    [0.75, 166, 217, 106],
    [1.0, 253, 224, 71],
  ];
  for (let i = 0; i < stops.length - 1; i++) {
    const a = stops[i];
    const b = stops[i + 1];
    if (x >= a[0] && x <= b[0]) {
      const f = (x - a[0]) / (b[0] - a[0]);
      return [
        Math.round(a[1] + (b[1] - a[1]) * f),
        Math.round(a[2] + (b[2] - a[2]) * f),
        Math.round(a[3] + (b[3] - a[3]) * f),
      ];
    }
  }
  return [253, 224, 71];
}

/**
 * Build WGSL compute shader for padded shared-memory tiled matrix transpose.
 * Explicitly bounds-checks both loads and stores while keeping workgroupBarrier()
 * uniform across every thread in the workgroup.
 */
export function buildTransposeWgsl({ injectSyntaxError = false } = {}) {
  if (injectSyntaxError) {
    return `// Diagnostic invalid WGSL shader (TEST ONLY — deliberate syntax error)
@compute @workgroup_size(16, 16, 1)
fn main() {
  let broken: f32 = this_symbol_does_not_exist + ;
}`;
  }

  return `// KernelForge v1 — Tiled FP32 Matrix Transpose (WGSL Compute Shader)
// Input  : row-major matrix src[rows, cols]
// Output : row-major matrix dst[cols, rows] where dst[c * rows + r] = src[r * cols + c]
// The 16x16 tile has one padding column, as in the CUDA lab. WebGPU does not expose memory
// banks, so whether it helps on this adapter is unknown.

struct Params {
  rows : u32,
  cols : u32,
  _pad0 : u32,
  _pad1 : u32,
};

@group(0) @binding(0) var<uniform> params : Params;
@group(0) @binding(1) var<storage, read> src : array<f32>;
@group(0) @binding(2) var<storage, read_write> dst : array<f32>;

var<workgroup> tile : array<array<f32, 17>, 16>;

@compute @workgroup_size(16, 16, 1)
fn main(
  @builtin(workgroup_id) wg_id : vec3<u32>,
  @builtin(local_invocation_id) lid : vec3<u32>
) {
  let in_col = wg_id.x * 16u + lid.x;
  let in_row = wg_id.y * 16u + lid.y;

  // Explicit input bounds check for irregular rectangles (e.g. 31x37).
  if (in_row < params.rows && in_col < params.cols) {
    tile[lid.y][lid.x] = src[in_row * params.cols + in_col];
  }

  // Uniform barrier: executed by every invocation in the workgroup.
  workgroupBarrier();

  // Coalesced output coordinates: output shape is [cols, rows].
  let out_col = wg_id.y * 16u + lid.x;
  let out_row = wg_id.x * 16u + lid.y;

  // Explicit output bounds check before writing transposed tile entry.
  if (out_row < params.cols && out_col < params.rows) {
    dst[out_row * params.rows + out_col] = tile[lid.x][lid.y];
  }
}
`;
}

export const GLSL_VERTEX_SHADER = `#version 300 es
// KernelForge v1 — Matrix Heatmap Vertex Shader (GLSL ES 3.00)
in vec2 a_pos;
in vec2 a_uv;
out vec2 v_uv;

void main() {
  // Flip Y so row 0 renders at the top of the viewport.
  v_uv = vec2(a_uv.x, 1.0 - a_uv.y);
  gl_Position = vec4(a_pos, 0.0, 1.0);
}
`;

export function buildGlslFragmentShader({ injectSyntaxError = false } = {}) {
  if (injectSyntaxError) {
    return `#version 300 es
precision highp float;
out vec4 fragColor;
void main() {
  fragColor = undefined_glsl_symbol;
}`;
  }

  return `#version 300 es
// KernelForge v1 — Matrix Heatmap Fragment Shader (GLSL ES 3.00)
precision highp float;

in vec2 v_uv;
uniform sampler2D u_tex;
uniform vec2 u_dims; // (cols, rows)
out vec4 fragColor;

vec3 palette(float t) {
  float x = clamp(t, 0.0, 1.0);
  vec3 c0 = vec3(0.059, 0.090, 0.227);
  vec3 c1 = vec3(0.133, 0.369, 0.659);
  vec3 c2 = vec3(0.165, 0.667, 0.627);
  vec3 c3 = vec3(0.651, 0.851, 0.416);
  vec3 c4 = vec3(0.992, 0.878, 0.278);
  if (x < 0.25) return mix(c0, c1, x / 0.25);
  if (x < 0.50) return mix(c1, c2, (x - 0.25) / 0.25);
  if (x < 0.75) return mix(c2, c3, (x - 0.50) / 0.25);
  return mix(c3, c4, (x - 0.75) / 0.25);
}

void main() {
  vec2 uv = clamp(v_uv, 0.0, 1.0);
  float val = texture(u_tex, uv).r;
  vec3 color = palette(val);

  // Subtle cell grid only when cells are large enough to stay crisp.
  if (u_dims.x <= 64.0 && u_dims.y <= 64.0) {
    vec2 cell = fract(uv * u_dims);
    float edge = min(min(cell.x, 1.0 - cell.x), min(cell.y, 1.0 - cell.y));
    float grid = smoothstep(0.0, 0.06, edge);
    color = mix(color * 0.65, color, grid);
  }

  fragColor = vec4(color, 1.0);
}
`;
}

export const GLSL_FRAGMENT_SHADER = buildGlslFragmentShader({ injectSyntaxError: false });
