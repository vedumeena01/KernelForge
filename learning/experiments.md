# Five predict, change, measure exercises

Copy the project before you change native code. For each exercise:

1. Write your prediction and what would prove it wrong, before running anything.
2. Change one thing.
3. Run `qa/check.py`. If it does not pass, stop; a wrong kernel has no speed.
4. Measure three times in new folders and validate each with `qa/verify_results.py`.
5. Record the GPU, the command, the medians and your verdict.

Exercises need an NVIDIA GPU, except the CPU part of 5. See the [Tesla T4 results](../docs/T4_RESULTS.md) for a measured example.

## 1. Padding and bank conflicts

- Predict: how do `tiled` and `padded` transpose compare, and by how much does the conflict counter differ?
- Change: nothing in the code. Use both variants at `4096x4096`, then at `4095x4097`.
- Measure: kernel medians, then `kf_profile.py run --tools ncu --op transpose --shape 4096x4096`.
- Wrong if: the counter is the same for both, or it falls and time does not follow.

## 2. Tile size

- Predict: which tile is best for matmul: 8, 16, 32 or 64? What limits the largest one?
- Change: the tile size only, using the documented variants or the native constant.
- Measure: medians at `512x512x512`, plus the `Occupancy` and `LaunchStats` sections.
- Wrong if: time does not follow the memory and occupancy figures you expected.

## 3. A ragged edge

- Predict: how does time change from `1024x1024` to `1025x1025` transpose, with 0.2 percent more data?
- Change: the shape only.
- Measure: medians for `naive`, `tiled` and `padded` at both shapes. Compare GB/s, since the sizes differ.
- Wrong if: the drop is larger than the extra partial blocks can explain.

## 4. Where reduction time goes

- Predict: at which length does `warp` pull ahead of `basic`: 1003, 65536 or 16777216?
- Change: the length only.
- Measure: medians at each length, then the warp state section at the largest one.
- Wrong if: the smallest length already shows a stable gain, or stalls on barriers do not differ.

## 5. Fusion and scope

- Predict: is the gain of `fused` over `unfused` larger in `kernel` or in `end_to_end` scope?
- Change: nothing; compare the two scopes, each only with its own baseline.
- Measure: vector rows at a large length, plus an nsys timeline to see the copies.
- Wrong if: the end-to-end gain equals the kernel gain although copies take visible time.
- CPU part: break one line of a copy of the CPU reference, for example skip the last element, and confirm that `check.py` exits with 1.
