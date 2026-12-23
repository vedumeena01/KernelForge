# KernelForge v1 — Browser Tools Documentation

Offline-capable browser tools for KernelForge v1 built with plain HTML, CSS, ES modules, WebGPU (WGSL), WebGL2 (GLSL ES 3.00), and deterministic CPU references. Zero build step, zero remote fonts/CDNs, zero analytics, zero API keys.

## Layout

| Path (from assembled project root) | Purpose |
| --- | --- |
| `dashboard/index.html` | Offline benchmark explorer UI (local JSON/CSV import, filters, charts, tables, methodology) |
| `dashboard/metrics.mjs` | Pure ES module exporting `summarize(doc)`, `analyzeDocument(doc)`, `deriveMetrics(...)`, and validation helpers |
| `dashboard/importer.mjs` | Strict local JSON and RFC 4180 CSV parser/validator (refuses `fixture=true` in production mode) |
| `dashboard/charts.mjs` | Safe SVG bar chart builder (`createElementNS` + `textContent`, zero `innerHTML`) |
| `dashboard/styles.css` | Responsive dark technical styles (desktop & mobile) |
| `dashboard/tests/all.test.mjs` | Node 20+ unit, contract, CSV, shader-source, and static security test suite |
| `dashboard/tests/fixtures/` | `TEST ONLY` synthetic JSON/CSV fixtures (never loaded by normal dashboard views) |
| `webgpu/index.html` | Independent WebGPU compute transpose & WebGL2 heatmap lab |
| `webgpu/cpu-ref.mjs` | Deterministic FP32 matrix generator, CPU transpose reference, dispatch math, WGSL & GLSL ES 3.00 sources |
| `webgpu/app.mjs` | WebGPU/WebGL2 runtime controller with explicit fallback labeling and fault-injection toggles |
| `webgpu/styles.css` | Responsive styles for the browser compute lab |
| `docs/browser/HINGLISH_WALKTHROUGH.md` | Short Hinglish walkthrough of the shaders and dashboard math |

## Local Startup Commands

Run from the assembled project root (or from `work/` before packaging):

```powershell
# Python 3.10+
python -m http.server 8765 --bind 127.0.0.1
```

Then open in a Chromium-based or modern browser over `http://127.0.0.1`:

- Benchmark Explorer (normal production mode, refuses `fixture=true`):
  `http://127.0.0.1:8765/dashboard/index.html`
- Benchmark Explorer (explicit test mode for synthetic JSON and CSV, visibly stamped `TEST ONLY`):
  `http://127.0.0.1:8765/dashboard/index.html?testmode=1`
- WebGPU & WebGL2 Lab:
  `http://127.0.0.1:8765/webgpu/index.html`

Opening via `file://` is intentionally unsupported for ES modules because browsers enforce CORS on module imports.

## Supported Backends

### Benchmark Explorer (`dashboard/`)
Reads **native measurement files** matching KernelForge v1 (`benchmarks.json` or contract `benchmarks.csv`, plus optional `hardware.json` metadata):
- `cpu`: scopes `compute`, `end_to_end` (baseline variant: `reference`)
- `cuda`: scopes `kernel`, `end_to_end`, `h2d`, `d2h` (baselines: `naive` for `matmul`/`transpose`, `basic` for `reduce`, `unfused` for `vector`; transfer scopes have no speedup)
- Keeps CPU, CUDA, device, shape, dtype, scope, and `run_id` strictly separate.
- Does not require a local GPU to inspect CPU or CUDA measurement files.

### WebGPU & WebGL2 Lab (`webgpu/`)
Independent of native `kf_bench` output files:
- **Compute**: WebGPU (`WGSL` 16×16+1 padded tiled transpose) when `navigator.gpu` and an adapter are available, OR deterministic JavaScript CPU fallback (`ACTIVE COMPUTE: CPU FALLBACK (JS)`).
- **Rendering**: WebGL2 (`GLSL ES 3.00` vertex + fragment heatmap shaders) when available, OR CPU Canvas 2D fallback (`ACTIVE RENDERER: CPU CANVAS 2D FALLBACK`).
- **Timing separation**: When an adapter exposes `timestamp-query`, the pass duration is reported separately from `performance.now()` wall-clock encode/submit/readback time. Tiny demo matrices can fall below browser timestamp-query quantization resolution (`0.0000 ms`).

Diagnostic query flags for manual/automated failure testing:
- `?disableWebGPU=1`
- `?disableWebGL2=1`
- `?badWgsl=1`
- `?badGlsl=1`

## Test Instructions

From the assembled project root (Node 20+):

```powershell
node --test dashboard/tests/all.test.mjs
```

From the role workspace (`03_HELIUM/`):

```powershell
node --test acceptance.test.mjs
```

No extra npm packages are required.

## Limitations

- Browser WebGPU and WebGL2 executions are **browser-only demos** and cannot establish native CUDA kernel speedup or replace native `kf_bench --backend cuda` profiling.
- Integrated GPU adapters (such as Intel Gen12LP) and browser `timestamp-query` quantization can round microsecond-scale compute passes down to `0.0000 ms`.
- Large matrix sizes above `512 × 512` are capped in the interactive demo to keep browser readback and heatmap rendering responsive.
- `benchmarks.csv` carries no top-level `run_id` header; therefore CSV files containing more than one distinct `run_id` are rejected outright as ambiguous.
- `benchmarks.json` with foreign `run_id` rows keeps the top-level `run_id` authoritative, excludes foreign rows, and surfaces a mixed-run warning banner.
- Copy reference variants (such as `copy`, `copy_ref`, `memcpy`, `vector_add_ref`) intentionally report no speedup so copy bandwidth is never mislabeled as kernel speedup.
- `hardware.json` is optional metadata only and is never merged into numerical calculations.

### Importing benchmark runs

Select benchmarks.json or benchmarks.csv and the matching hardware.json from the same results folder. Run the Python validator on the entire folder first to check the underlying samples. The explorer cannot authenticate an individual timing file. A top-level fixture flag or reserved test-only- run ID requires test mode. Keep that prefix on synthetic CSV data because the CSV schema has no fixture column.
