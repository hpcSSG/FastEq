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
directory. Use absolute paths. On nodes without access to the gpulite
repository, set `FETCHCONTENT_SOURCE_DIR_GPULITE` to a matching local
gpulite source checkout before running the build.

```bash
mp="$PWD/fasteq/xl/mace/mp0"
ops="$PWD/fasteq/turbo/mace"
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
# Matched scalar R1 producers and A1/M1 consumers.
git -C "$XL_SRC" apply --check "$ops/mp-zero.patch"
git -C "$XL_SRC" apply "$ops/mp-zero.patch"
# Tiled R0 coordinate reverse with the original edge16 fallback.
git -C "$XL_SRC" apply --check "$ops/mp-r0.patch"
git -C "$XL_SRC" apply "$ops/mp-r0.patch"
# Model-owned compact tables and native R0 warp dispatch.
git -C "$XL_SRC" apply --check "$ops/mp-pack.patch" "$ops/mp-warp.patch"
git -C "$XL_SRC" apply "$ops/mp-pack.patch" "$ops/mp-warp.patch"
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
receiver adjoints (two with pruning) within a 32-edge tile. Consecutive active periodic
images of the same receiver reuse those values. Geometry, radial values
and force updates remain per edge. R0 keeps its sender-specific tables.

## Shared CUDA template

[conv_tile.cuh](../../../turbo/mace/conv_tile.cuh) implements the paired Horner recurrence,
32-edge reverse loop, warp synchronization, fixed shuffle tree and
batched FP64 edge-force updates. One 128-thread block handles four
independent rows. Each lane processes adjacent FP32 values with `float4`.
The layer is a compile-time parameter, and each policy supplies its own
edge indexing, spherical harmonics and adjoints.

* [WarpTile<0>](../../../turbo/mace/r0_warp.cuh) owns receivers. The native build snapshots
  the two headers and includes them in its source identity. The R0
  forward kernel preserves the dense polynomial evaluation order and
  rewrites all 16 output rows, including skipped columns. Both directions
  can reuse coefficients for consecutive edges with the same sender
  species and interval. The cache resets at each tile boundary.
* [WarpTile<1>](../../../turbo/mace/r1_warp.cuh) owns sources. The Python overlay embeds the
  template and policy into the verified NVRTC packet. Its paired forward
  kernel caches the previous interval's coefficients per receiver and
  channel. The reverse kernel unrolls two edges at a time, accumulates
  source gradients in registers and reuses consecutive receiver adjoints.
  The aligned and scalar routes share one workspace. Unaligned pointers
  select the scalar route uniformly before any vector access.

The two kernels run separately because R1 consumes features produced
by M0 and H1 after R0. Rebuild the native extension and regenerate the
overlay together when the template changes. The JIT source digest is
pinned in the [renderer](../../../turbo/mace/fasteq_direct.py). Confirm the new generated source and update
the pin after intentional changes.

### Selection and fallback

Set these flags **before loading the model**. The engine backend argument
remains `horner`. Expect small FP32 rounding differences in force reduction.

| Flag | Default | 0 | 1 |
|---|---|---|---|
| `XL_R0_PACK` | `auto` checks the fused R0 table | Skip packing | Require a compatible table |
| `XL_R0_REVERSE_CACHE` | `1` for packed R0 reverse | Load each edge directly | Reuse coefficients within a tile |
| `XL_R1_PRUNE` | `auto` checks A1 | All ten paths | Require two scalar paths |
| `XL_R1_WARP` | `auto` enables the warp module for pruned R1 | Prior reverse module | Require pruned R1 and the warp module |

The R0 reverse cache switch only affects the packed reverse kernel. Both
variants are compiled into the native extension. After updating from a
previous build, reapply the full patch stack on a clean XL tree so that
the launch code in `mp-warp.patch` matches the new kernel signatures.

The engine reports the selected R1 module in `r1_warp` and pruning in
`r1_pruned`. The R0 packed kernels appear as `xl_r0_packed_forward` and
`xl_r0_packed_reverse` in CUDA profiles.

R0 scans all 89 species, 255 intervals and four coefficients per
polynomial after H0 and A0 fusion. Both signs of zero are accepted.
Any nonzero bit in the magnitude keeps the column. The layout preserves
128 scalar columns and allows up to 33, 37 and 35 columns for degrees
1, 2 and 3. The model holds a 256-column table padded for vector access
plus a channel map, about 88.65 MiB in addition to the original table.
Automatic selection retains the dense path for incompatible tables.

Packing requires an aligned, unsegmented R0 edge range. A batch of
multiple crystals can share that range. The packed reverse also needs
unit directions and recomputed harmonic gradients. The original Tile32
and edge16 kernels cover unsupported layouts. `XL_R0_TILE=0` selects
dense forward and edge16 reverse. To measure the prior two-warp Tile32
reverse, set `XL_R0_PACK=0` and leave `XL_R0_TILE` unset.

With PyTorch and CUDA profiling available, run
`python "$mp/check_r0.py" "$MODEL_JSON" "$CACHE_DIR"` to compare both
warp policies with their fallback paths on empty rows, tile boundaries,
cutoff padding and reactivated edges. The test checks both retained and
recomputed harmonic gradients.

## Zero-projection pruning

Rebuild the native backend with `mp-zero.patch` and rerun
`prepare_frontend.py` in a fresh directory. Set `XL_R1_PRUNE` before
creating a calculator. The default `auto` selects pruning when supported.
Use `0` for the original Tile32 implementation or `1` to require pruning.
Older backends lack the eligibility check and use full Tile32 in auto mode.
Inspect `calc.fasteq_r1_info["zero_projection"]` or the engine's
`r1_pruned` field. Each variant has a separate JIT source digest.

The loader checks the actual FP32 A1 projection blocks for l = 1, 2, 3
once. Every entry must be exactly zero, including under fast math. Both
signs of zero are accepted. Even a single nonzero subnormal disables
pruning. For fixed weights, a zero block also annihilates the upstream
gradient through its transpose. This inference specialization does not
compute parameter gradients.

Only the two scalar paths (0 × 0 → 0 and 1 × 1 → 0) survive. Both need
their radial derivatives. The second path still needs the vector input,
its gradient and the angular force. R1 evaluates four CG products per
channel. A1 applies a single 256 × 128 projection and its transpose.
Canonical M1 rows 0, 1 and 17 evaluate the remaining scalar polynomial
and its derivative. The spline table, buffer pitches and R0 stay unchanged.
Unused rows of internal buffers are unspecified. Only the matched direct
inference kernels may read these buffers.

## Example

    from symmetrix.calculator import FastEqSymmetrix
    calc = FastEqSymmetrix(model_file)
    atoms.calc = calc
    print(atoms.get_potential_energy(), atoms.get_forces(), atoms.get_stress())

Run test_direct.py with FASTEQ_MP0_NATIVE_SOURCE pointing to the original
direct module.cu to check the generated Tile32 CUDA source digest.
Run test_engine.py and test_model_cache.py from the parent directory.
