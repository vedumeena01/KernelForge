# KernelForge

[![native CI](https://github.com/vedumeena01/KernelForge/actions/workflows/native.yml/badge.svg)](https://github.com/vedumeena01/KernelForge/actions/workflows/native.yml)

CUDA C++ benchmark lab by Vedprakash Meena. Compare FP32 reduction, matrix transpose, vector fusion and matrix multiplication on a Tesla T4. Each operation has a CPU reference, baseline and independent numerical checks. A separate browser lab includes a WebGPU transpose and a WebGL2 heatmap.

**[Live Portfolio & Demos](https://vedumeena01.github.io/KernelForge/)** · [One-page case study](docs/KernelForge_T4_Profile.pdf) · [Measurements and profiler evidence](docs/T4_RESULTS.md) · [CUDA source](src/gpu.cu) · [All benchmark rows](evidence/t4/benchmark/report/report.md)

## What changed on the T4

| Experiment | GPU result | Impact on the full operation |
|---|---|---|
| Warp shuffles vs shared-memory reduction, 4,194,304 elements | 43% lower median kernel time in both case orders | 4.0% and 8.9% less total time. Input transfer dominated the trace. |
| Padded vs unpadded 32 × 32 transpose, 2,049 × 2,047 | 4,061,248 shared-memory bank conflicts fell to zero. Kernel speedup reached 1.92×. | Total time fell 2.4–2.5%. The naive kernel still won at this size. |
| Fused vs two-pass vector operation, 4,194,304 elements | 1.74–1.76× kernel speedup | Total time rose 1.6–3.4% in these runs. |

The CUDA suite passed **245 checks**. Four Compute Sanitizer tools reported zero findings across **52 small-input runs**. Nsight Compute and Nsight Systems each covered seven cases. The [results note](docs/T4_RESULTS.md) separates measured timings from instrumented traces and explains the limits of these comparisons.

## Screenshots

Captured from the local dashboard and browser shader lab (no synthetic placeholder charts):

- **Benchmark Explorer (`dashboard/`)** showing real archived Tesla T4 `full-cuda` `kernel` speedups (including slower `31×37×17` tiled variants in hatched coral and faster `256×256×256` tiled variants in green):

  ![KernelForge Benchmark Explorer displaying archived Tesla T4 kernel speedup charts](docs/assets/dashboard-t4-speedup.png)

- **WebGPU & WebGL2 Lab (`webgpu/`)** — separate browser-only demo (`intel gen-12lp` WebGPU WGSL `31×37` transpose checked against CPU with `maxAbsDiff=0`; WebGL2 GLSL ES 3.00 heatmap rendering below; not native CUDA):

  ![KernelForge WebGPU and WebGL2 Lab showing 31x37 input and 37x31 transposed output heatmaps](docs/assets/webgpu-webgl2-lab.png)

## Verify the archived results without a GPU

With Python 3.10 or newer, run the following command from the repository root.

```sh
python scripts/verify_t4.py
```

The script checks raw samples, case order, exported counters, trace totals, sanitizer summaries and file hashes. It prints the baseline and optimized timings for each comparison. To explore the results, serve this folder locally.

```sh
python -m http.server 8765 --bind 127.0.0.1
```

Open the [dashboard](http://127.0.0.1:8765/dashboard/) and import [benchmarks.json](evidence/t4/benchmark/results/full-cuda/benchmarks.json) and its matching [hardware.json](evidence/t4/benchmark/results/full-cuda/hardware.json). The [shader lab](http://127.0.0.1:8765/webgpu/) runs separately.

## Rerun on a GPU

1. Open the [benchmark notebook](notebooks/KernelForge_Colab.ipynb) in a CUDA runtime. Run all cells and save the resulting ZIP.
2. Open the [profiling notebook](notebooks/KernelForge_Profile.ipynb) on the same GPU model. Run all cells and check which tools completed.
3. Compare runs only after confirming device, shape, precision, variant and timing scope. Both notebooks contain the measured source ZIP and check its digest before building. [Notebook guide](docs/verification/colab.md)

The original [generic notebook](notebooks/KernelForge_GPU_Lab.ipynb) also supports a user-supplied archive. Local build instructions follow.

## Build and run

Use CMake 3.20+ and a C++17 compiler. On Windows open an x64 Visual Studio Developer PowerShell with the C++ workload. On Linux use a shell with GCC or Clang and a build tool. Both use these commands from the project root. Python 3.10+ enables the CLI integration test. CPU configuration needs no downloads.

```sh
cmake -S . -B build -DKF_ENABLE_CUDA=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
build/bin/kf_bench --help
build/bin/kf_bench --backend cpu --op all --suite smoke --out run-cpu
build/bin/kf_bench --backend cpu --op matmul --suite smoke --variant reference --shape 2x3x4 --dump-output --out run-example
```

Windows executables end in .exe even under multi-config generators. For CUDA install NVCC and a compatible host compiler. Set CMAKE_CUDA_ARCHITECTURES for your target if the compiler default is unsuitable. Run GPU tests only on hardware. Without a build type, single-config generators default to Release.

```sh
cmake -S . -B build-gpu -DKF_ENABLE_CUDA=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-gpu --config Release
ctest --test-dir build-gpu -C Release --output-on-failure
build-gpu/bin/kf_bench --backend cuda --op all --suite smoke --out run-gpu
compute-sanitizer --tool memcheck --error-exitcode 1 build-gpu/bin/kf_bench --backend cuda --op all --suite full --warmup 0 --iterations 1 --out run-mem
```

Repeat the last command with racecheck, initcheck and synccheck in separate fresh directories. Exclude instrumented timings from analysis.

## CLI reference

All runs require --backend cpu|cuda, --op all or one operation below, --suite smoke|full and --out DIR (fresh or empty). Defaults are --iterations 30 --warmup 5 --seed 1234. Counts are capped at 100000. Warmup and unsigned 32-bit seed can be zero. Dimensions are positive decimal integers through 2147483647 with lowercase x separators. Use --shape or --variant only with a single operation. Either overrides its suite selection. --reverse runs the cases in the opposite order, which exposes clock and thermal drift. CPU supports reference only.

|Operation|Shape and meaning|CUDA variants|
|---|---|---|
|matmul|MxNxK, A[M,K] times B[K,N]|naive, tiled (16), tiled32|
|transpose|MxN to NxM|naive (16), tiled and padded (32), tiled16, padded16, copy|
|reduce|N to one sum|basic, warp|
|vector|N, twice x plus y|unfused, fused|

`naive` against `tiled` changes the block size as well as the method. Compare naive with tiled16 to isolate tiling.

The transpose **copy** control preserves input order. Exclude it from transpose correctness comparisons and speedups. With explicit shape and variant, --dump-output adds case.json containing flattened row-major inputs and output including a one-element sum. Each array is limited to 65536 elements. Other files are hardware.json, benchmarks.json, benchmarks.csv and samples.json. See [methods and troubleshooting](docs/core/guide.md).

Exit 0 means at least one successful case and no failures. Check for skipped rows. Exit 1 signals execution or output failure, 2 invalid arguments, 3 unavailable backend or no runnable cases. A CUDA request never switches to CPU.

## Reproduce the checks

Run these commands at the source root with Python 3.10+ and Node 20+. Use fresh directories for new measurements. On Windows append .exe to the benchmark executable path.

```sh
python qa/check.py --exe build/bin/kf_bench --backend cpu --json-report check-cpu.json
python qa/verify_results.py run-cpu
python scripts/make_report.py --run run-cpu --check-report check-cpu.json --out report-cpu
python -m unittest discover -s qa/tests
node --test dashboard/tests/all.test.mjs dashboard/tests/audit.test.mjs
node --test tests/acceptance.test.mjs
node tests/check_import.mjs run-cpu
python -m http.server 8765 --bind 127.0.0.1
```

On Linux, two more checks cover the CUDA source without a GPU. CTest runs the first one.

```sh
python3 tests/emulator/test_emulator.py -v
sh tests/clang_cuda/compile.sh ptx-out
```

The [emulator](tests/emulator/) runs src/gpu.cu on CPU fibers. Its files are marked test-only- and every other tool rejects them. Its timings mean nothing.

For CUDA, add --all-variants to qa/check.py and profiling/kf_profile.py to include tiled32, tiled16, padded16 and copy. Pass a normal and a --reverse run to make_report.py to see which speedups depend on order.

The browser demo and CPU emulator have separate evidence. Neither measures native CUDA throughput.

- [Independent verification and profiling](docs/verification/README.md)
- [Browser controls and supported backends](docs/browser/README.md)
- [T4 results explained in Hinglish](learning/T4_WALKTHROUGH.md)
- [Hinglish practice and interview questions](learning/README.md)

## Project context

This is a personal learning project developed with AI assistance for implementation, review and documentation. Performance claims refer to the archived Tesla T4 runs. See [integration notes](docs/INTEGRATION.md) for the development history. Released under the [MIT License](LICENSE).
