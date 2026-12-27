# MACE-MP-0 medium on the XL whole-module runtime

This Tile32 profile targets frozen FP32 inference on H100 with Symmetrix-XL
0.3.0, CUDA 12.8 and NVRTC. Use a separate source checkout and an isolated
Python environment. The native extension is specialized for the 89-element,
128-channel MP-0 medium export with receiver-independent A0 weights. Keep
other models on their standard backend.

## Build

Start from Symmetrix-XL revision
`4c4fda37c406146bd5fc12a046d1c023e5d39270`, including the native build
dependencies and submodules. Install the matching XL Python package, ASE,
the CUDA toolkit, CMake, a CUDA-compatible C++ compiler and OpenBLAS
development files. Run the following from a FastEq source checkout with
`XL_SRC` pointing to that dedicated XL tree and `OUT` to a new external
directory. Use absolute paths.

```bash
mp="$PWD/fasteq/xl/mace/mp0"
git -C "$XL_SRC" apply --check "$mp/mp-r1.patch" "$mp/mp-shared.patch"
git -C "$XL_SRC" apply "$mp/mp-r1.patch" "$mp/mp-shared.patch"
# Build the P0/P1 baseline first in the patch stack.
git -C "$XL_SRC" apply --check "$mp/mp-kokkos.patch"
git -C "$XL_SRC" apply "$mp/mp-kokkos.patch"
# Direct CUDA inference.
git -C "$XL_SRC" apply --check "$mp/mp-cuda.patch"
git -C "$XL_SRC" apply "$mp/mp-cuda.patch"
# A1 GEMM with direct reads and writes on the MP-0 activation layout.
git -C "$XL_SRC" apply --check "$mp/mp-a1.patch"
git -C "$XL_SRC" apply "$mp/mp-a1.patch"
CUDA_HOME=/usr/local/cuda-12.8 bash "$mp/build_native.sh" "$XL_SRC" "$OUT"
python "$mp/prepare_frontend.py" --output "$OUT/frontend"
export PYTHONPATH="$OUT/frontend:$OUT/backend${PYTHONPATH:+:$PYTHONPATH}"
export SYMMETRIX_BACKEND=cuda12-sm90
```

Run the frontend and engine in the same isolated environment. The patch stack
includes XL integration and graph preparation required by the CUDA kernels.
Use a fresh process with the default settings. The calculator selects the
standard spline, CUDA operators, fused A1 and 32-edge R1 reverse tiles.
Conflicting environment overrides raise an error.

The R1 Horner helper uses the single shared pair from `mp-shared.patch`
and 1280 functions per coefficient (10 paths × 128 channels). Use the
patched backend above. The reverse kernel caches each channel's 40
receiver adjoints within a 32-edge tile. Consecutive active periodic
images of the same receiver reuse those values. Geometry, radial values
and force updates remain per edge. R0 keeps its sender-specific tables.

When upgrading an existing Tile32 installation with the same native
patches, rerun `prepare_frontend.py` with a fresh output directory and
put that directory first on `PYTHONPATH`. The new source digest selects
a separate JIT artifact.

    from symmetrix.calculator import FastEqSymmetrix
    calc = FastEqSymmetrix(model_file)
    atoms.calc = calc
    print(atoms.get_potential_energy(), atoms.get_forces(), atoms.get_stress())

Run test_direct.py with FASTEQ_MP0_NATIVE_SOURCE pointing to the original
direct module.cu to check the generated Tile32 CUDA source digest.
Run test_engine.py and test_model_cache.py from the parent directory.
