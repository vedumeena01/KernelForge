# Compute Sanitizer

On a Tesla T4, all 13 variants completed four checks on small inputs. See the [coverage and limits](../T4_RESULTS.md). Rerunning requires an NVIDIA GPU and the toolkit.

```
python profiling/kf_profile.py run --exe build-gpu/bin/kf_bench --out san-1 --tools sanitizer --all-variants
```

This runs four tools on all 13 variants with small, ragged shapes. To test a single variant, replace `--all-variants` with `--op reduce --variant warp`. Add `--dry-run` to print the commands only.

| Tool | Finds | Option used |
| --- | --- | --- |
| memcheck | out-of-bounds and misaligned access, leaked device memory | `--leak-check full` |
| racecheck | hazards on shared memory between threads | `--racecheck-report all` |
| synccheck | invalid use of barriers and similar primitives | none |
| initcheck | reads of device memory that was never written | `--track-unused-memory` |

By hand:

```
compute-sanitizer --tool racecheck --error-exitcode 99 --racecheck-report all build-gpu/bin/kf_bench --backend cuda --op transpose --suite smoke --variant tiled --shape 31x37 --iterations 1 --warmup 0 --out san-manual
```

`--error-exitcode` matters: by default the sanitizer returns 0 even when it finds errors.

A run counts as passed only with exit 0 **and** a summary line with zero findings. A racecheck warning also counts as a finding until somebody has explained it. `--track-unused-memory` can report allocations that are deliberately not filled; read those reports before calling them a bug.

Limits: a sanitizer sees only the executed code path. Racecheck covers shared memory, not races on global memory. Repeat with other shapes, for example `--op matmul --shape 1x37x5`. For source lines, the native build must be compiled with `-lineinfo`.
