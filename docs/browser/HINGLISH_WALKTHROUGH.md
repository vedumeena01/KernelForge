# KernelForge v1 — Shaders & Dashboard Math (Hinglish Walkthrough)

Yeh short guide explain karta hai ki `dashboard/metrics.mjs` ka calculation math aur `webgpu/cpu-ref.mjs` ke WGSL/GLSL shaders actual me kaise kaam karte hain.

## 1. Dashboard Math (`dashboard/metrics.mjs` & `importer.mjs`)

### Eligibility & Safe Keys
- Sabse pehle top-level document check hota hai: `schema_version` strictly integer `1` hona chahiye, `run_id` non-empty string, aur `rows` ek array.
- Production import layer (`analyzeDocument` / `importMeasurements`) **`fixture=true` synthetic data ko refuse karta hai**. Sirf explicit `?testmode=1` ya unit tests (`summarize`) hi synthetic data allow karte hain.
- Har eligible row ke liye exact checks:
  - `row.run_id === doc.run_id`
  - `status === "ok"` (exact lowercase)
  - `correct === true` (strict boolean — `"true"` string reject hoti hai)
  - `median_ms` positive finite number (`NaN`, `Infinity`, `0`, negative, string reject)
  - `iterations >= 1` integer aur `warmup >= 0` integer
  - `dtype === "fp32"`, valid `op`, valid lowercase-`x` `shape`, aur valid `(backend, scope)` pair (`cpu`: `compute` / `end_to_end`; `cuda`: `kernel` / `end_to_end` / `h2d` / `d2h`).
- **Duplicate detection** ke liye hum separator string (`a|b`) use nahi karte kyunki usse collision ho sakta hai. Hum `JSON.stringify([run_id, backend, device, op, shape, variant, dtype, scope])` tuple key use karte hain — zero collision!

### Baseline Pairing & Speedup
- Group key me `variant` ko chhod kar baaki 7 fields match honi chahiye (`run_id`, `backend`, `device`, `op`, `shape`, `dtype`, `scope`). Isse kabhi bhi CPU aur CUDA, alag devices, alag shapes, ya `kernel` aur `end_to_end` cross-compare nahi hote.
- Baseline names:
  - `cpu`: sabhi ops ke liye `reference`
  - `cuda`: `matmul` & `transpose` ke liye `naive`, `reduce` ke liye `basic`, `vector` ke liye `unfused`
- Speedup formula (full IEEE-754 precision, bina rounding):
  `speedup = baseline.median_ms / candidate.median_ms`
  - Agar candidate baseline se slow hai (e.g. `8 ms` vs `4 ms`), toh ratio `0.5` hi rehta hai — UI me usko hatched coral bar aur `SLOWER` badge se alag dikhate hain.
  - Baselines, transfer scopes (`h2d`/`d2h`), missing baseline, aur reference copy variants (`copy`, `memcpy`, `vector_add_ref`) ke liye speedup hamesha `null` rehta hai.

### Throughput & Bandwidth (`*` Derived Formulas)
- `matmul MxNxK`:
  - `GFLOP/s = (2 * M * N * K) / (median_ms * 1e6)` (har output cell ke liye `K` multiply-add = `2K` FLOPs)
  - Min cold-cache traffic assumption: `(M*K + K*N + M*N) * 4` bytes
- `transpose MxN`:
  - `Effective GB/s = (2 * M * N * 4) / (median_ms * 1e6)` (1 read + 1 write, FP32 = 4 bytes)
- `reduce N`: min traffic `(N + 1) * 4` bytes, approx `N - 1` additions.
- `vector N (2*x + y)`: min traffic `3 * N * 4` bytes (`x` read, `y` read, `out` write), `2 * N` FLOPs.
- Transfer scopes (`h2d`/`d2h`) par sirf directional byte throughput dikhate hain, compute GFLOP/s kabhi nahi.

## 2. WGSL Compute Transpose Shader (`webgpu/cpu-ref.mjs`)

- Humne `16 × 16` workgroup tiled transpose likha hai with **`+1` padding**:
  `var<workgroup> tile : array<array<f32, 17>, 16>;`
  NVIDIA CUDA par yeh extra column shared-memory bank conflicts kam kar sakta hai. WebGPU memory banks expose nahi karta, isliye yahan koi speed claim nahi hai.
- **Irregular shapes (jaise `31 × 37`)** ke liye:
  - Dispatch count hai `ceil(cols / 16) × ceil(rows / 16)` workgroups (e.g. `31 × 37` ke liye `3 × 2 × 1` = 1536 threads, jisme 1147 active hain).
  - Input read par explicit guard: `if (in_row < params.rows && in_col < params.cols)`.
  - `workgroupBarrier()` hamesha **`if` ke bahar (uniform)** rakha hai taaki WGSL uniformity rule satisfy ho aur saare threads sync hon.
  - Output write par coalesced indices flip karke write karte hain:
    `out_col = wg_id.y * 16u + lid.x`, `out_row = wg_id.x * 16u + lid.y`,
    aur guard: `if (out_row < params.cols && out_col < params.rows)` -> `dst[out_row * params.rows + out_col] = tile[lid.x][lid.y]`.
- Output GPU se `MAP_READ` staging buffer me readback karke exact deterministic CPU `transposeCpu` output se element-by-element verify hota hai (`maxAbsDiff`, `mismatchCount`, `nonFiniteCount`).

## 3. GLSL ES 3.00 Heatmap Shaders (`webgpu/cpu-ref.mjs`)

- **Vertex Shader**: fullscreen quad draw karta hai aur `v_uv.y = 1.0 - a_uv.y` karta hai taaki matrix row `0` canvas ke top par dikhe (CPU 2D fallback ke exact same orientation me).
- **Fragment Shader**: normalized `RGBA8` texture ko `NEAREST` filtering se sample karta hai (taki har driver aur software rasterizer par float-texture extension ke bina chale), 5-stop perceptual palette apply karta hai, aur chhote matrices (`<= 64×64`) par crisp cell grid borders draw karta hai.
- **Honest labeling**: Agar WebGPU fail ho toh UI explicitly `CPU FALLBACK (JS)` bolta hai; agar WebGL2 fail ho toh `CPU CANVAS 2D FALLBACK` bolta hai. Wall-clock roundtrip time aur GPU `timestamp-query` duration ko hamesha alag dikhaya jata hai.
