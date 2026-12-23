# KernelForge integration notes

The project combines the C++/CUDA benchmark, independent Python verification, local dashboard and browser compute lab. This build requires no account credentials. Tooling for hardware profiling is optional.

## Changes after the three original submissions

- The browser reserves test-only- run IDs so the included synthetic CSV cannot appear as a normal measurement. The test mode banner is required for both bundled fixtures. Rejected imports reset the row counter and exclusion details.
- Native dimension parsing rejects leading zeros so shape keys match the Python verifier. New CLI cases cover both positions of a rectangle.
- The verifier checks the useful byte counts for vectors, reductions and directional transfers when rates are provided. These counts exclude intermediate buffers. A new negative test doubles each reported rate to make sure it is rejected.
- The notebook runs GPU correctness processes sequentially to avoid overlapping contexts. The options allow a strict CUDA-only run or an automatic CPU fallback. Read status.json in the output archive before interpreting any results.
- The external 16-case suite is included in tests/ with its import path adapted to the source root. The separate import test compares the original rows, device, run ID, scope and normalized speedups across CSV and JSON. CI commands for both are in the native workflow.

## Changes after the final audit

- Benchmarks: calibrated CPU batches, Release by default, skipped instead of discarded scopes, `--reverse`, `case_order` in hardware.json, no unused reduction scratch.
- Checks: `copy` is verified as an identity, `--all-variants` covers every CUDA variant, and unequal iteration counts or launch-dominated speedups are flagged.
- Browser: impossible statistics and rates that do not follow from the shape are excluded. The lab input has only distinct values, one run executes at a time and wrong output shows an error.
- Notebook: a detected nvcc is passed to CMake, the target follows the GPU, and CUDA runs are repeated in reverse order.
- New tests: the kernel emulator with 21 mutants, Clang PTX compilation, and one regression test for each correction.

## Evidence boundaries

The initial CPU smoke suite measures one shape for each of four operations. Full measures three shapes per operation. Use raw sample verification and independent numerical checks together. The browser imports the summary only and cannot detect all arbitrary fabricated files. Each complete hardware comparison requires a fresh native CUDA run on a supported NVIDIA device. Real profiler counters and sanitizer results require their respective tools and permissions.
