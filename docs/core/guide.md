# Native implementation and measurement notes

## Data path

src/main.cpp validates all cases before creating files. Array products are checked in bytes. The four host arrays together may use 512 MiB. GEMM also caps reference work at one billion products. These limits keep all CUDA offsets and flattened grid counts within signed 32 bits. Device checks include scratch allocations. Budget skips have no samples. Allocation races can still cause skips.

Each case restarts MT19937 with the run seed. Successive words modulo 33 give signed sixteenth increments from -1 to 1 after centering and scaling. This small discrete distribution makes cross-language verification easy. It does not stress arbitrary FP32 exponents. src/core.hpp sums and accumulates products in double before FP32 conversion. CPU repeats this same algorithm, so independent coverage comes from hand calculations and Python dump checks. GPU verification uses the host result every iteration. Nonfinite values fail. Transpose, copy and vector require equality. The latter has exact power-of-two scaling on these inputs.

For sums and dots the acceptance threshold is 2e-5 + 2e-5 times absolute reference. The absolute term covers near-zero results. This is deliberately strict for these dyadic inputs. Products are multiples of 1/256, so even worst-case partial dots through K=65536 fit FP32 integer precision after scaling. Sums through N=1048576 have the same property at scale 16. Larger reductions change addition order, and long dots can round differently with FMA. The threshold is an empirical guard, not a general forward error bound. Investigate failures on larger custom shapes before accepting measurements.

## Kernel walkthrough and experiments

In src/gpu.cu the default stream orders copies and every launch. Each output is overwritten. The destination starts with a NaN sentinel. Buffers and events live through final synchronization. Every launch checks the last error and synchronization checks asynchronous work.

* GEMM maps one thread per output. The naive loop reads a row and column directly. Tiled blocks cooperatively load A and B panels, substituting zero at edges. All threads meet barriers before using and before overwriting shared data. Compare 16 and 32 on square and irregular shapes. Reuse should reduce global loads. Check DRAM reads, active warps and time. A 1024-thread block can constrain residency and lose to cache-friendly naive loads. No drop in reads or time would weaken the reuse argument.
* Transpose exchanges block coordinates and reads the shared tile with swapped indices. The output predicate guarantees its source was loaded. Coalesced stores should reduce store sectors versus naive. An extra column changes the shared stride from 32 to 33 words. With 32 banks, a column read at stride 32 hits one bank and at stride 33 hits all of them. At width 16 the unpadded stride hits two banks. Stride 17 reaches 16 distinct banks per tile row, yet a warp spans two rows, so padded16 can keep about one collision. Test the model against the counter. Compare padded against unpadded at equal widths. Unchanged conflicts or worse time argues against padding on that shape. The copy kernel estimates simple streaming cost with no permutation.
* Reduction uses 256 threads including zero-valued inactive data lanes. Basic halves a shared tree with uniform barriers. Warp uses full masks because all lanes participate, then all 32 lanes of warp zero reduce eight partials with zero fill. Successive launches alternate two buffers sized for the first and second partial arrays. Each is allocated only if a launch writes it (N above 256 and 65536). Even N=1 writes the scalar. Fewer barriers should reduce synchronization stalls. Similar stalls or launch-dominated small inputs may erase the gain.
* Unfused writes 2*x to scratch and adds y in a second launch. Fused writes the result directly. Compare launch count, traffic and time. Cache-resident scratch could hide most of the bandwidth cost. Check kernel and end-to-end results separately.

## Reading a run

Smoke uses 31x37x17, 31x37 and 1003. Full adds two shapes per operation, up to 511x513x257, 2049x2047 and 4194304. Overrides replace these lists. Generation, allocation, validation and output are outside timing. CPU uses steady clock around math. Each sample averages enough calls to last at least 0.05 ms, because the Windows clock advances in 0.0001 ms steps. The number of calls is chosen once per case, before warmup. A compiler fence separates repeated calls. Warmup counts batches. Very small timings include dispatch overhead.

CUDA events bracket input transfers, the complete kernel sequence and output transfer on stream zero. Kernel time therefore includes launch overhead of a few microseconds per launch. The verifier notes speedups where a median is below 0.02 ms. Pageable host memory can introduce staging and host scheduling gaps. End-to-end uses steady clock from before the first event through final event synchronization including submission overhead. It excludes allocation and sentinel initialization. These scopes overlap. Do not add them together. A zero or nonfinite sample turns that scope into a skipped row and leaves the other scopes intact. Variants run in a fixed order, so a GPU that is still raising its clock favours later variants. Measure once more with --reverse and keep only speedups that survive.

samples.json uses decimal zero-based row indices. Sort each array to compute median (average central pair) and p95 (rank ceil(0.95*n), starting at one). Mean and population standard deviation use all samples. Divide work by median milliseconds times 1e6. GEMM counts 2MNK FLOPs. Logical bytes are 8MN for transpose or copy, 4(N+1) for reduction and 12N for either vector variant. This excludes scratch traffic, including the extra 8N logical bytes in unfused. Transfer rows count only the bytes in that direction. End-to-end rates use the same useful work as kernels.

For speedup divide the successful baseline median by the successful candidate median within identical run ID, backend, device, op, shape, dtype and scope. Baselines are naive for both matrix ops, basic for reduction, unfused for vector and reference for CPU. Leave speedup empty for baselines, copy, transfers and missing or invalid matches.

## Troubleshooting

Use a fresh build tree when changing CUDA compilers. For missing toolkit errors check nvcc and the host compiler in the same shell. For exit 3 inspect stderr and skipped reasons, reduce dimensions or check device visibility. For invalid samples inspect timer resolution. For incorrect results reproduce with seed and small explicit shape, inspect case.json from a successful reference and run the README sanitizer sequence. Never import partial files after I/O failure.

## Hinglish

Pehle CPU par expected answer nikaalte hain. GPU mein tile ke saare threads milkar data shared memory mein laate hain. Edge par bhi har thread barrier tak pahunchta hai, warna block atak sakta hai. Reduction mein pehle har block ka sum banta hai, phir un sums ko jodte hain. Timing dekhne se pehle answer aur scope dono check karo.
