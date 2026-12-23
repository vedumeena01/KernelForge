# 50 interview questions with short answers

General CUDA knowledge. Exact limits depend on the GPU, so check the documentation for yours. Never quote a KernelForge speedup that you have not measured.

## Execution model

1. **Thread, warp, block, grid?** A thread runs the kernel code. A warp is 32 threads scheduled together. A block is a group of warps on one SM that can share memory and synchronise. A grid is all blocks of a launch.
2. **What is an SM?** A streaming multiprocessor: execution units, schedulers, register file, shared memory and L1 for the blocks resident on it.
3. **SIMT versus SIMD?** Both apply one instruction to many lanes. SIMT gives each lane its own registers and control flow, so code is written per thread.
4. **What is branch divergence?** Threads of one warp take different paths, and the paths run with some lanes inactive. It costs throughput, not correctness.
5. **Does divergence between warps matter?** Not in this way. Warps are scheduled independently.
6. **Why can blocks run in any order?** The model gives no ordering guarantee, so the same code scales over any number of SMs. Code that assumes an order is wrong.
7. **What is occupancy?** Resident warps divided by the maximum an SM supports.
8. **Is higher occupancy always better?** No. It helps hide latency. Once latency is hidden, more warps can add cache pressure or cost registers per thread.
9. **What limits occupancy?** Registers per thread, shared memory per block, block and warp slots, and the block size.
10. **What is latency hiding?** While one warp waits for memory, the scheduler issues from another that is ready.

## Memory

11. **Name the main memory spaces.** Registers, shared, local, global, constant and texture. Local memory is per thread but lives in device memory.
12. **What is coalescing?** The accesses of one warp are merged into as few cache lines or sectors as possible. Neighbouring addresses merge well.
13. **Why is a strided access slow?** Each lane touches a different line, so much data moves and little is used.
14. **Shared memory versus L1 on recent GPUs?** They share on-chip storage. Shared memory is managed by the program, L1 by hardware.
15. **What is a bank conflict?** Several lanes of a warp address different words in the same shared memory bank, so the access is replayed.
16. **When does a 32-wide float tile conflict?** With 32 banks of 4 bytes, elements of one column are 32 words apart, so they all map to one bank.
17. **How does padding help?** A row of 33 words shifts each row by one bank, so a column spreads over the banks.
18. **What does padding cost?** Some shared memory, and nothing gained if access was conflict-free already.
19. **What is register spilling?** Values that do not fit in registers go to local memory. It shows up as local memory traffic.
20. **Pinned host memory?** Page-locked memory that the device can access directly. Transfers are usually faster and can be asynchronous. Too much of it starves the host.
21. **AoS or SoA?** SoA usually coalesces better when a kernel uses few fields.

## Synchronisation

22. **What does `__syncthreads()` do?** All threads of the block wait there, and earlier shared and global writes become visible to the block.
23. **What if only some threads reach it?** Undefined behaviour, often a hang. It must be reached by all non-exited threads or by none.
24. **How do ragged edges cause barrier bugs?** An early `return` or an `if` around the barrier for out-of-range threads. Guard the memory access, not the barrier.
25. **What is a data race?** Two threads access one location without ordering and at least one writes.
26. **Atomic or barrier?** An atomic protects one update. A barrier orders a phase for the whole block.
27. **Can a block wait for another block?** There is no simple grid barrier inside a normal kernel. Use separate launches, or designs with atomics and care.
28. **What do warp shuffles offer?** Direct register exchange between the lanes of a warp, without shared memory or a block barrier.
29. **What is a common shuffle mistake?** Reading from an inactive lane, or ignoring a partial last warp. Give missing elements the identity value.

## Kernels in this project

30. **Index of A[i,p] in MxK row-major?** `i*K + p`. The stride is the number of columns.
31. **Why test 31x37x17?** Three different dimensions reveal swapped strides that a square matrix hides.
32. **Flop count of matmul?** The usual convention is `2*M*N*K`, one multiply and one add per step.
33. **Why tile matmul?** To load a tile of A and B once and use it many times from shared memory.
34. **Why is naive transpose hard on memory?** Row-wise reading means column-wise writing, so one side is always strided.
35. **Why count `2*M*N*4` bytes in transpose?** Each FP32 element is read once and written once. It is effective traffic, not a counter.
36. **How does a block reduction work?** Halve the number of partial sums with each step, then reduce the block results in a further stage.
37. **How do you handle a length that is not a power of two?** Treat missing elements as zero, the identity of addition.
38. **Why does kernel fusion help?** The intermediate result stays in a register, which saves a write and a read of global memory and a launch.
39. **When can fusion hurt?** When the merged kernel needs so many registers that it spills or occupancy drops too far.

## Floating point and testing

40. **Why can a parallel sum differ from a sequential one?** FP addition is not associative, so another order rounds differently.
41. **How do you choose a tolerance?** From an error bound that scales with the number of roundings and the sum of absolute values, not with a fixed epsilon.
42. **Why not compare relative to the result?** With cancellation the result can be near zero while the error is not.
43. **What does FMA change?** `a*b+c` is rounded once instead of twice, so results may differ slightly and are usually more accurate.
44. **Does FMA change `2*x+y`?** No, barring overflow. Doubling is exact, so there is one rounding either way.
45. **Why recompute from dumped inputs?** The check then shares neither the kernel nor the random generator with the code under test.

## Measurement and profiling

46. **Why not use a CPU timer around a launch?** Launches are asynchronous. Without synchronisation the timer sees only the submission.
47. **How do CUDA events measure?** Two events recorded in the same stream around the work; their difference is device time once both have completed.
48. **Why median and p95?** The median resists outliers, and p95 shows how bad the tail is.
49. **ncu or nsys?** nsys gives the timeline of the whole application. ncu gives counters for a single kernel. Start with nsys and look into a kernel with ncu.
50. **A variant is 1.5 times faster. What do you say about the cause?** Nothing certain from the time alone. Compare the relevant counter for both variants at the same shape, then name the cause.
