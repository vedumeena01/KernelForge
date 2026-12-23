#!/bin/sh
# TEST ONLY: compile src/gpu.cu with Clang's CUDA frontend. No NVIDIA toolkit needed.
#   sh tests/clang_cuda/compile.sh [OUTPUT_FOLDER]        (CLANG selects the compiler)
set -eu
here=$(cd "$(dirname "$0")" && pwd); root=$here/../..; out=${1:-$(mktemp -d)}
cxx=${CLANG:-clang++}
mkdir -p "$out"
common="-x cuda -nocudainc -nocudalib -std=c++17 -O3 -Wall -Wextra -DKF_GPU -I$here -I$root/src"
for pair in sm_60:60 sm_75:63 sm_80:70 sm_90:80; do
  arch=${pair%:*}
  # shellcheck disable=SC2086
  $cxx $common --cuda-device-only --cuda-gpu-arch=$arch --cuda-feature=+ptx${pair#*:} -S "$root/src/gpu.cu" -o "$out/gpu-$arch.ptx"
  echo "$arch: $(grep -c '^\.visible \.entry\|\.entry ' "$out/gpu-$arch.ptx") kernels"
done
# shellcheck disable=SC2086
$cxx $common --cuda-host-only -fsyntax-only "$root/src/gpu.cu"
echo "device PTX and host syntax accepted by $($cxx --version | head -1)"
