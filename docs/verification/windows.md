# Windows

Needs: CMake 3.20+, Visual Studio C++ tools, Python 3.10+. For CUDA also the CUDA Toolkit, whose supported Visual Studio versions are listed in NVIDIA's installation guide. Use an *x64 Native Tools* prompt if CMake cannot find the compiler.

## CPU

```powershell
cmake -S . -B build -DKF_ENABLE_CUDA=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
build\bin\kf_bench.exe --backend cpu --op all --suite smoke --out run-cpu
py -3 qa\check.py --exe build\bin\kf_bench --backend cpu
py -3 qa\verify_results.py run-cpu
```

## CUDA

```powershell
nvidia-smi
nvcc --version
cmake -S . -B build-gpu -DKF_ENABLE_CUDA=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-gpu --config Release
ctest --test-dir build-gpu -C Release --output-on-failure
build-gpu\bin\kf_bench.exe --backend cuda --op all --suite smoke --out run-cuda
py -3 qa\check.py --exe build-gpu\bin\kf_bench --backend cuda
py -3 qa\verify_results.py run-cuda
```

`--out` must be new or empty, so pick a new name for every run.

## Profiling

```powershell
.\profiling\run_profile.ps1 discover
.\profiling\run_profile.ps1 run --exe build-gpu\bin\kf_bench --out profile-1
```

If scripts are blocked on your machine, run `py -3 profiling\kf_profile.py` with the same arguments. Do not change the execution policy for this project.

`check.py` starts up to four processes at once. Add `--jobs 1` if GPU memory is short.
