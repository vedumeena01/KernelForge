# Profiling drivers

`kf_profile.py` finds the NVIDIA tools, builds the commands and records each outcome. `run_profile.ps1` and `run_profile.sh` find Python and forward every argument.

```
python profiling/kf_profile.py discover
python profiling/kf_profile.py run --exe build-gpu/bin/kf_bench --out prof-1 --dry-run
python profiling/kf_profile.py run --exe build-gpu/bin/kf_bench --out prof-1 --op transpose --variant padded
```

Guides: [profiling](../docs/verification/profiling.md), [sanitizers](../docs/verification/sanitizers.md).
