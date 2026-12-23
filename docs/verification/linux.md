# Linux and WSL2

Needs: CMake 3.20+, a C++17 compiler, Python 3.10+. For CUDA also the toolkit and a driver. In WSL2 the driver belongs to Windows; do not install a Linux display driver inside WSL.

## CPU

```bash
cmake -S . -B build -DKF_ENABLE_CUDA=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
build/bin/kf_bench --backend cpu --op all --suite smoke --out run-cpu
python3 qa/check.py --exe build/bin/kf_bench --backend cpu
python3 qa/verify_results.py run-cpu
```

## CUDA

```bash
nvidia-smi && nvcc --version
cmake -S . -B build-gpu -DKF_ENABLE_CUDA=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-gpu --config Release
ctest --test-dir build-gpu -C Release --output-on-failure
build-gpu/bin/kf_bench --backend cuda --op all --suite smoke --out run-cuda
python3 qa/check.py --exe build-gpu/bin/kf_bench --backend cuda
python3 qa/verify_results.py run-cuda
bash profiling/run_profile.sh discover
bash profiling/run_profile.sh run --exe build-gpu/bin/kf_bench --out profile-1
```

If `nvcc` is installed but not found, add its folder (often `/usr/local/cuda/bin`) to `PATH` for the current shell.
