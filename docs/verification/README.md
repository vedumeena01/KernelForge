# Verification guide

| Question | Tool | Guide |
| --- | --- | --- |
| Are the numbers right? | `qa/check.py` | [windows.md](windows.md), [linux.md](linux.md) |
| Are the timing files honest? | `qa/verify_results.py` | [reproducibility.md](reproducibility.md) |
| Is the kernel free of memory errors and races? | `profiling/kf_profile.py` with sanitizers | [sanitizers.md](sanitizers.md) |
| Why is a variant faster or slower? | `profiling/kf_profile.py` with ncu and nsys | [profiling.md](profiling.md) |
| What may I claim? | none, read this | [interpretation.md](interpretation.md) |
| No local GPU? | notebook | [colab.md](colab.md) |

Run commands from the merged project root. Python 3.10+ is enough; only plots need matplotlib.

## Exit codes

| Code | `check.py` | `verify_results.py` | `kf_profile.py run` | `make_report.py` |
| --- | --- | --- | --- | --- |
| 0 | every planned check passed | valid, with measured rows | every planned run passed | report written |
| 1 | wrong number or contract breach | invalid data or claim | sanitizer finding or failed run | input rejected |
| 2 | bad usage or no executable | bad usage or no folder | bad usage or no executable | bad usage |
| 3 | backend unavailable, nothing verified | nothing was measured | nothing could run | nothing was measured |
| 4 | partial coverage | not used | some runs skipped or timed out | not used |

Only 0 is a pass. 3 and 4 are never a pass.

## What `check.py` proves

It asks `kf_bench` for a dump of its inputs and output, then recomputes every element in Python from the definition of the operation with `math.fsum`. It ignores the program's own `correct` flag.

Error allowance, with `u = 2^-24`:

- transpose: none, the values must be equal
- vector: one rounding of `2x+y`. Doubling is exact in binary, so fused and unfused have the same bound. This operation cannot show an FMA rounding difference
- matmul: `g(K) * sum(|a*b|)` per element
- reduce: `g(N-1) * sum(|x|)`

`g(n)` is the smaller of the rigorous `n*u/(1-n*u)` and the statistical `6*sqrt(n)*u` (Higham and Mary, 2019). The rigorous bound holds for any summation order. The statistical one applies above 36 terms and is tighter, so it detects more.

Known limit: for a reduction of 65536 values the allowance is larger than one typical element, so a single omitted element can hide there. The same defect is visible at lengths 31, 32, 33 and 1003, which are always tested.

It does not prove anything about shapes that were not dumped, above 65536 elements in particular.

## Unit tests

```
python -m unittest discover -s qa/tests
```

They use synthetic data marked `fixture=true` and a stub named `stub_kf_bench.py`. A green run shows that the checkers detect defects. It is not evidence about any kernel.
