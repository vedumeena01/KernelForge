# Reproducing and checking a performance number

A number is reproducible when somebody else can repeat the run and recompute the result. Keep together:

- the source hash (`source_sha256` in the notebook bundle’s `status.json`)
- the full result folder: `hardware.json`, `benchmarks.json`, `benchmarks.csv`, `samples.json`
- the exact command, with `--seed`, `--iterations` and `--warmup`
- the output of `verify_results.py`

## Procedure

1. Use a Release build. Close other GPU programs. On a laptop, use mains power.
2. Check correctness first, for every variant you will talk about: `python qa/check.py --exe EXE --backend cuda`
3. Measure at least three times in new folders: `EXE --backend cuda --op all --suite full --out run-1`, then `run-2`, `run-3`
4. Validate each folder: `python qa/verify_results.py run-1`
5. Compare the speedups of the runs. If they disagree by more than the difference you want to report, you have no result yet.
6. Write the report: `python scripts/make_report.py --run run-1 --out report-1`

## What `verify_results.py` recomputes

- median (mean of the central pair for even counts), nearest-rank p95, min, max, mean, population standard deviation
- matmul GFLOP/s as `2*M*N*K/(median_ms*1e6)`
- transpose effective GB/s as `2*M*N*4/(median_ms*1e6)`
- speedup as matched baseline median divided by variant median, for one run, backend, device, operation, shape, type and scope

The allowance for a time `x` in ms is `1e-6 + 1e-5*x`, enough for files printed with six decimals or six significant digits. Rates add the matching relative error.

The integrated validator checks reported logical traffic. Reductions use 4(N+1) bytes and vectors use 12N bytes, excluding scratch accesses. Transfer rates count FP32 bytes only in the specified direction. Effective bandwidth measures useful work per unit time. Profiling is required to measure physical DRAM traffic.

To check a written claim, list it by row number and pass the file:

```json
[{"index": 1, "baseline_index": 0, "speedup": 1.8}]
```

```
python qa/verify_results.py run-1 --claims claims.json
```

`--fail-on-slowdown` turns any variant that is slower than its baseline into exit 1.
