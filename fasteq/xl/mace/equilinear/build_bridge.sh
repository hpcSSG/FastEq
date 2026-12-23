#!/usr/bin/env bash
# Build only the optional MACE SGEMM bridge. The backends come from FastEq.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
cuda="${CUDA_HOME:-/usr/local/cuda}"
out="${FASTEQ_XL_BRIDGE:-$here/bridge.so}"
"${CXX:-g++}" -std=c++17 -O3 -shared -fPIC -I"$cuda/include" \
    -I"$here/../../../cuda/src/eqlinear/common" "$here/bridge.cpp" -o "$out" \
    -L"$cuda/lib64" -lcudart -lcublas -ldl
