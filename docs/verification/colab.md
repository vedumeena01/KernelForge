# Colab and Kaggle

## Reproduce the archived Tesla T4 experiment

Use the [self-contained benchmark notebook](../../notebooks/KernelForge_Colab.ipynb) followed by the [profiling notebook](../../notebooks/KernelForge_Profile.ipynb). Each file embeds the same source archive and verifies its hash. No separate source upload is needed. Select an NVIDIA GPU runtime and run the cells in order. These notebooks require CUDA.

Save the benchmark and profiling ZIPs separately. Review `profile_summary.csv` and the underlying logs for tool findings and unavailable counters. Binary profiler reports stay on the host. Download them before disconnecting if you need to open them in Nsight.

## Generic notebook for a supplied archive

1. Keep the supplied `KernelForge_Final.zip` intact. Download the companion notebook or use the identical one inside the archive.
2. Open `notebooks/KernelForge_GPU_Lab.ipynb` in Colab or Kaggle.
3. Choose a GPU runtime if your account offers one. Free GPUs are not guaranteed.
4. Colab: run all cells and upload the ZIP when asked. Kaggle: attach the ZIP as a dataset first. If Kaggle unpacks it, the notebook repacks that folder and says so.
5. Take `KernelForge_Results.zip` at the end.

| Outcome | File | Meaning |
| --- | --- | --- |
| all stages passed | `KernelForge_Results.zip` | read `status.json` for the backends that really ran |
| a stage failed | `KernelForge_DIAGNOSTIC_FAILED.zip` | logs up to the failure, not a result |

- `BACKEND = "auto"` falls back to a CPU-only run when no GPU toolchain exists. The report then says that CUDA was not executed.
- `BACKEND = "cuda"` fails instead of falling back.
- Hosted machines are shared and their GPU model can change between sessions. Compare variants inside one run only.
- `CHECK_ORDER = True` measures CUDA again in reverse case order. The report marks speedups that depend on the order. Do not quote those.
- Counter access is often denied there. Profiling then records a skip.
- The notebook needs no account action, key or paid service, and it stores no environment variables.

The notebook is generated. Edit `scripts/build_notebook.py`, run it, then run the unit tests.
