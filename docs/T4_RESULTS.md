# CUDA profiling on a Tesla T4

[Case study](KernelForge_T4_Profile.pdf) · [Benchmark report](../evidence/t4/benchmark/report/report.md) · [Profiling jobs](../evidence/t4/profile/profile_summary.csv) · [Verification script](../scripts/verify_t4.py)

## Experiment

The benchmark and profiler archives identify the same source, Tesla T4, compute capability 7.5, NVCC 13.0.88, GNU C++ 13.3 and Release configuration. The full benchmark ran 39 cases in forward order and then reversed the order. Each case used five warm-up iterations followed by 30 timed iterations. The smoke run added 13 cases. Four timing scopes per case give 364 measurement rows and 10,920 timing samples. The profiler notebook ran a separate smoke check.

The GPU column measures CUDA events surrounding all kernel launches for a case. Total time uses a host clock around the transfers, GPU work and final synchronization. It excludes allocation and sentinel initialization. Speedup divides baseline median by variant median within each run. All ratios use unrounded timings. The experiments compare selected shapes on one GPU. Two case orders do not establish performance across other workloads, machines or sessions.

## Reduction of 4,194,304 FP32 elements

| Order | Tree GPU time | Shuffle GPU time | Kernel speedup | Tree total | Shuffle total | Time saved |
|---|---:|---:|---:|---:|---:|---:|
| Forward | 393.616 µs | 223.968 µs | 1.757× | 3.768 ms | 3.618 ms | 4.0% |
| Reverse | 392.080 µs | 222.384 µs | 1.763× | 3.942 ms | 3.591 ms | 8.9% |

Both variants launch three reduction stages. The first stage uses 16,384 blocks of 256 threads. The [tree implementation](../src/gpu.cu) synchronizes a block once after the initial store and eight more times during the reduction. The shuffle variant exchanges values within each warp and combines warp sums through shared memory using one block barrier.

Nsight Compute recorded 8,601,600 versus 3,850,240 executed instructions on the first launch, a 55.2% reduction in `smsp__inst_executed.sum`. Achieved occupancy also fell, from 88.41% to 70.63%. The shorter measured time makes occupancy alone a poor selection criterion here. These counters describe the first launch only.

Nsight Systems recorded ten host-to-device transfers taking 35,141,487 ns in the shuffle trace. The sum of durations for all kernel launches, transfers and memory sets was 37,433,190 ns. Host-to-device transfers therefore accounted for 93.9% of the recorded GPU activity durations. This denominator excludes host gaps. A follow-up test could keep input data on the GPU across successive operations.

[Tree counters](../evidence/t4/profile/profiles-3k831jk8/reduce/001-ncu-reduce-basic/details.csv) · [Shuffle counters](../evidence/t4/profile/profiles-3k831jk8/reduce/002-ncu-reduce-warp/details.csv) · [Shuffle trace](../evidence/t4/profile/profiles-3k831jk8/reduce/004-nsys-reduce-warp/stats_cuda_gpu_trace.csv)

## Transposing 2,049 × 2,047 values

| Variant | Block | Shared row stride | Shared-memory bank conflicts | Forward GPU time | Reverse GPU time |
|---|---|---|---:|---:|---:|
| Naive | 16 × 16 | No shared tile | 0 | 276.720 µs | 283.696 µs |
| Tiled | 32 × 32 | 32 floats | 4,061,248 | 553.344 µs | 553.328 µs |
| Padded | 32 × 32 | 33 floats | 0 | 288.112 µs | 288.848 µs |

The two tiled variants use identical block and grid dimensions. Adding a column changes how addresses for a column read map to shared-memory banks. Nsight Compute recorded the change in `l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum`. The matched comparison yielded a 1.92× kernel speedup in both orders and a 2.4–2.5% reduction in total time. The padded variant still took 1.8–4.1% more GPU time than naive. For this shape the naive kernel is the better choice among these three.

[Tiled counters](../evidence/t4/profile/profiles-3k831jk8/transpose/002-ncu-transpose-tiled/details.csv) · [Padded counters](../evidence/t4/profile/profiles-3k831jk8/transpose/003-ncu-transpose-padded/details.csv) · [Naive counters](../evidence/t4/profile/profiles-3k831jk8/transpose/001-ncu-transpose-naive/details.csv)

## Vector fusion on 4,194,304 elements

For `2a + b`, the original implementation launches scale and add separately. Fusion removes the intermediate buffer and one launch. The Systems traces show 20 launches for ten unfused iterations and ten for the fused version. The GPU sequence achieved 1.74–1.76× speedup. Total median time rose from 11.118 to 11.491 ms in forward order and from 11.247 to 11.427 ms in reverse. The end-to-end comparison provides no evidence of an application speedup. More repetitions would help quantify variability.

[Two-pass trace](../evidence/t4/profile/profiles-3k831jk8/vector/003-nsys-vector-unfused/stats_cuda_gpu_trace.csv) · [Fused trace](../evidence/t4/profile/profiles-3k831jk8/vector/004-nsys-vector-fused/stats_cuda_gpu_trace.csv)

## Verification and limitations

- The [CUDA suite](../evidence/t4/benchmark/check-cuda.json) passed 186 positive cases, 56 invalid-input checks and three behavior checks. The input distribution uses small multiples of 1/16. It covers only a subset of possible FP32 values.
- All [52 sanitizer jobs](../evidence/t4/profile/profiles-3k831jk8/all/summary.json) reported zero findings. Each of 13 variants was tested with memcheck, racecheck, synccheck and initcheck at one small shape. The matrix product used 33 × 17 × 65, transpose used 31 × 37, and reduction and vector operations used 1,003 elements. Larger benchmark shapes have separate numerical validation.
- Nsight Compute and Nsight Systems each covered seven cases across reduction, transpose and vector operations. Matrix multiplication was benchmarked and sanitizer-tested. It has no Nsight trace in this capture.
- The Compute text output warned that the detailed MemoryWorkloadAnalysis_Tables section had no metrics to display. The counters cited above were present in the exported CSVs. No missing counter was interpreted as zero. Binary profiler reports were retained on the original runtime and are outside this archive.
- Profiled timings are excluded from all benchmark speedups. The raw samples, exported CSVs and text logs are included. The benchmark report omits its generated chart images. Run `python scripts/verify_t4.py` from the root to recalculate comparisons without a GPU. This verifies file consistency and does not rerun the hardware.
- Source archive SHA-256 is `e673af7d480c25bf5c6faba1c6b6cfa05da5b74be88fd9e70e5d8325d4bb5be0`. It identifies the original ZIP embedded in the two self-contained notebooks. This portfolio edition adds documentation, evidence and verification code while preserving the measured kernels and harness.
