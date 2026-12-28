#!/usr/bin/env bash
# Build an isolated XL development runtime from a patched 0.3.0 source tree.
set -euo pipefail

src=$(realpath "${1:?Pass the patched XL source tree}")
out=$(realpath -m "${2:?Pass a new external build directory}")
mp=$(dirname "$(realpath "$0")")
operators=$(realpath "$mp/../../../turbo/mace")
py=$("${PYTHON:-python}" -c 'import sys; print(sys.executable)')
if [[ "$out/" == "$src/"* || -e "$out/build" || -e "$out/backend" ]]; then
    echo "Use a new output directory outside the source tree" >&2
    exit 2
fi
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
export PATH="$CUDA_HOME/bin:$PATH"
export CUDACXX="$CUDA_HOME/bin/nvcc"
host_cxx=$(command -v "${CXX:-g++}")
export NVCC_WRAPPER_DEFAULT_COMPILER="$host_cxx"
test -x "$CUDACXX"
test -x "$src/libsymmetrix/external/kokkos/bin/nvcc_wrapper"
grep -q 'const bool cuda_residual' "$src/libsymmetrix/source/mace_kokkos_runtime.cpp"
grep -q 'MP-0 shared radial' "$src/libsymmetrix/source/mace_kokkos_factorized_lifecycle.cpp"
grep -q 'packed_coefficients' "$src/libsymmetrix/source/mace_jit_r0_arguments.hpp"
grep -q 'xl_r0_packed_forward' "$src/libsymmetrix/source/mace_standard_r0.hpp"

# Snapshot the exact headers for this build without modifying the XL checkout.
inc="$out/include/fasteq_mp0"
mkdir -p "$inc"
cp "$operators/conv_tile.cuh" "$operators/r0_warp.cuh" "$inc/"

tree_digest() (
    cd "$src"
    {
        find "$@" -name .git -prune -o -type f -print0 |
            LC_ALL=C sort -z | xargs -0 sha256sum
        (cd "$out/include" && sha256sum fasteq_mp0/{conv_tile,r0_warp}.cuh)
    } | sha256sum | cut -d' ' -f1
)
source_sha=$(tree_digest .)
native_sha=$(tree_digest libsymmetrix source/cpp CMakeLists.txt external)
cmake -DFETCHCONTENT_SOURCE_DIR_GPULITE="${FETCHCONTENT_SOURCE_DIR_GPULITE:-}" \
 -DCMAKE_CXX_FLAGS="${CXXFLAGS:-} -I\"$out/include\"" -DCMAKE_CUDA_FLAGS="${CUDAFLAGS:-} -I\"$out/include\"" \
 -DSYMMETRIX_BUILD_SOURCE_DIRTY=1 -DSYMMETRIX_BUILD_SOURCE_CONTENT_SHA256="$source_sha" \
 -DSYMMETRIX_BUILD_NATIVE_SOURCE_CONTENT_SHA256="$native_sha" -S "$src" -B "$out/build" -DCMAKE_BUILD_TYPE=Release \
 -DCMAKE_CXX_COMPILER="$src/libsymmetrix/external/kokkos/bin/nvcc_wrapper" \
 -DPython_EXECUTABLE="$py" -DCMAKE_CUDA_HOST_COMPILER="$host_cxx" \
 -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" -DCUDAToolkit_ROOT="$CUDA_HOME" -DCMAKE_CUDA_ARCHITECTURES=90 \
 -DSYMMETRIX_DEVICE_BACKEND=CUDA -DSYMMETRIX_DEVICE_COMPILER_TARGET=sm_90 \
 -DKokkos_ARCH_HOPPER90=ON -DKokkos_ENABLE_CUDA=ON -DKokkos_ENABLE_HIP=OFF -DKokkos_ARCH_NATIVE=OFF \
 -DKokkos_ENABLE_SERIAL=ON -DKokkos_ENABLE_OPENMP=OFF -DKokkosKernels_ENABLE_TPL_CUSPARSE=OFF -DKokkosKernels_ENABLE_TPL_CUSOLVER=OFF \
 -DSYMMETRIX_SPHERICART_CUDA=ON -DSPHERICART_ENABLE_CUDA=ON -DSYMMETRIX_PARTICLE_MESH=OFF \
 -DSYMMETRIX_PREBUILT_OPERATOR_ARTIFACTS=off -DSYMMETRIX_BACKEND_ARCHITECTURE=sm90 \
 -DSYMMETRIX_PYTHON_MODULE_NAME=_native_cuda12_sm90 -DSYMMETRIX_PYTHON_INSTALL_PACKAGE=symmetrix_backend_cuda12_sm90 \
 -DSYMMETRIX_DISTRIBUTION_NAME=symmetrix-xl-cuda12-sm90 -DSYMMETRIX_BACKEND_SELECTOR=cuda \
 -DSYMMETRIX_ENABLE_DEVELOPMENT_RUNTIME_COMPONENT=ON -DSYMMETRIX_DEVELOPMENT_BACKEND=cuda \
 -DSYMMETRIX_DEVELOPMENT_DESCRIPTOR_SELECTOR=cuda12-sm90 -DSYMMETRIX_DEVELOPMENT_TOOLKIT=cuda12 \
 -DSYMMETRIX_TARGET_MANIFEST_FINGERPRINT=8684f650a3b54496 -DSYMMETRIX_BUILD_SOURCE_COMMIT=4c4fda37c406146bd5fc12a046d1c023e5d39270 \
 -DBLA_VENDOR=OpenBLAS
cmake --build "$out/build" --target symmetrix_bindings -j "${JOBS:-4}"
cmake --install "$out/build" --prefix "$out/backend" --component symmetrix_development_runtime
# XL discovers backend.json relative to the entry point distribution.
# Register the isolated development build so an installed wheel cannot
# shadow the module or supply a mismatched source digest.
touch "$out/backend/symmetrix_backend_cuda12_sm90/__init__.py"
dist="$out/backend/symmetrix_xl_cuda12_sm90-0.3.0.dist-info"
mkdir -p "$dist"
printf 'Metadata-Version: 2.1\nName: symmetrix-xl-cuda12-sm90\nVersion: 0.3.0\n' >"$dist/METADATA"
printf '[symmetrix.backends]\ncuda12-sm90 = symmetrix_backend_cuda12_sm90\n' >"$dist/entry_points.txt"
sha256sum "$out/backend"/symmetrix_backend_cuda12_sm90/*.so
