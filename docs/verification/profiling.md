# Nsight Compute and Nsight Systems

The [Tesla T4 evidence](../T4_RESULTS.md) includes seven cases each for Nsight Compute and Nsight Systems. The commands below require an NVIDIA GPU and the corresponding tools.

```
python profiling/kf_profile.py discover
python profiling/kf_profile.py run --exe build-gpu/bin/kf_bench --out prof-1 --tools ncu,nsys --op transpose --variant padded
```

Add `--all-variants` to include `tiled32`, `tiled16`, `padded16` and `copy`. `tiled16` has the same block size as `naive`, so that pair isolates tiling.

`discover` prints available tools and versions. `run` writes one folder per tool and variant with the report, the console text and a kf_bench folder marked `PROFILED_RUN.json`. `verify_results.py` rejects marked folders, because profiler overhead distorts their timings.

## What is collected

| Topic | Source |
| --- | --- |
| memory traffic, cache use | ncu `MemoryWorkloadAnalysis`, `MemoryWorkloadAnalysis_Tables`; metrics `dram__bytes_read`, `dram__bytes_write` |
| occupancy, registers, shared memory | ncu `Occupancy`, `LaunchStats` |
| execution, instruction mix | ncu `SpeedOfLight`, `ComputeWorkloadAnalysis`, `InstructionStats` |
| warp stalls, barrier waits | ncu `SchedulerStats`, `WarpStateStats` |
| bank conflicts | ncu metric `l1tex__data_bank_conflicts_pipe_lsu`, and the `_mem_shared` form if the tool offers it |
| copies, kernel timeline | nsys `--trace=cuda`, exported as `cuda_gpu_kern_sum`, `cuda_gpu_mem_time_sum`, `cuda_gpu_trace` |

Names change between GPUs and versions. The driver first asks `ncu --list-sections` and `ncu --query-metrics`, requests only listed names and prints a skip for the rest. The `_mem_shared` name could not be confirmed in NVIDIA's documentation, so treat it as optional.

The plain bank conflict metric also covers other local memory traffic. To attribute it to shared memory, compare `tiled` and `padded` at the same shape and check the source view.

Open `report.ncu-rep` in the Nsight Compute UI and `report.nsys-rep` in the Nsight Systems UI for the full view.

## Permission errors

If ncu reports `ERR_NVGPUCTRPERM`, your account may not read GPU counters. The driver records a skip and changes nothing. The machine's administrator decides whether to allow access; NVIDIA documents the options under that error name. On a hosted runtime, accept the skip. nsys traces and sanitizers may still work.
