# What the evidence supports

## Status words

Use these separately: **passed**, **failed**, **unavailable** (tool or GPU missing), **not run**. An unavailable GPU is not a pass. A CPU run, a stub run and a browser run say nothing about CUDA.

## Which claim needs which evidence

| Claim | Minimum evidence |
| --- | --- |
| "The variant is correct" | `check.py` exit 0 on that backend, for the tested shapes |
| "The variant is N times faster" | a validated folder, matched baseline, same shape, scope and iteration count, repeated runs that agree in both case orders |
| "Padding removes bank conflicts" | ncu conflict counter for `tiled` and `padded`, same shape and GPU |
| "Tiling lowers memory traffic" | ncu memory section, bytes read and written for both variants |
| "Registers limit occupancy" | ncu `Occupancy` and `LaunchStats` |
| "The copy dominates" | nsys timeline, or `end_to_end` and transfer rows from the same run |
| "No race" | racecheck with zero findings, only for the shapes that ran |

Without the profiler row, write "faster in this run, cause not verified".

## Reading timings

- `kernel` is GPU event time. `end_to_end` includes copies and host work. Never mix them.
- Prefer the median. A p95 far above it means an unstable run.
- Kernel medians below 0.02 ms are mostly launch overhead. The verifier lists speedups that rest on them.
- `naive` transpose uses 16x16 blocks and `tiled` 32x32. Use `tiled16` when the claim is about tiling alone.
- A speedup below 1 is a slowdown and belongs in the report.
- GFLOP/s and effective GB/s come from formulas. They are not counters. Effective GB/s may differ from real DRAM traffic.
- Smoke shapes are tiny. Launch overhead and timer resolution dominate there, so do not base a performance claim on them.
- A result holds for one GPU, driver, compiler and shape.

## Proposed findings, not observed

These are hypotheses to test, each with what would refute it. No measurement backs them yet.

| Hypothesis | Refuted if |
| --- | --- |
| Tiled transpose beats naive on large matrices | medians match, or tiled is slower in repeated runs |
| Padding helps a 32-wide tile | the conflict counter does not fall, or time does not change |
| Tiled matmul gains from reuse in shared memory | bytes read from device memory do not fall |
| Warp shuffles reduce barrier waits in reduction | the stall breakdown does not change |
| Fusing the vector kernel removes a pass over memory | traffic does not fall |

## Observed results

None for CUDA. Add entries here only with a run ID, the GPU, the command and the validated folder.
