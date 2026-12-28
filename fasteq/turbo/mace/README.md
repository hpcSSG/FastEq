# MP-0 CUDA operators

FastEq keeps the MP-0 specializations here and runs them through the
[XL MACE entry point](../../xl/mace/README.md). The host runtime is
Symmetrix-XL 0.3.0. These kernels target frozen FP32 inference on sm90.
They require no TurboMACE installation.

## Operators

| Source | Responsibility |
| --- | --- |
| [conv_tile.cuh](conv_tile.cuh) | Shared `WarpTile<Layer>` with 32-edge tiles, vectorized cubic splines, warp reductions and FP64 force updates |
| [r0_warp.cuh](r0_warp.cuh) | Receiver-oriented R0 forward and reverse with compact per-species tables |
| [r1_warp.cuh](r1_warp.cuh) | Source-oriented R1 reverse with register accumulation and a scalar fallback for unaligned inputs |
| [fasteq_direct.py](fasteq_direct.py) | Render and check the full, scalar-pruned and warp-specialized R1 CUDA modules |
| [mp-zero.patch](mp-zero.patch) | Check exact zeros in A1 and activate matching R1, A1 and M1 paths |
| [mp-r0.patch](mp-r0.patch), [mp-pack.patch](mp-pack.patch), [mp-warp.patch](mp-warp.patch) | Integrate the R0 Tile32 fallback, model-owned packed tables and native CUDA dispatch |

R0 and R1 use distinct compile-time specializations. R1 consumes features
computed after R0. R1 pruning preserves both scalar-output paths, including
the vector input and its derivatives. The pruning rule follows the
[TurboMACE zero-projection approach](https://github.com/SMTG-Bham/TurboMACE/blob/c12e2a0acd13387debe151e3eed0849e09e5b6ef/python/turbomace/_zero_projection.py).

## Edge reuse

| Kernel | Strategy on the optimized path |
| --- | --- |
| R0 forward | Reuse the previous packed coefficient row within each 32-edge tile. The address includes sender species and spline interval. |
| R0 reverse | Use the same key and evaluate the value and derivative at the current edge's offset. Set `XL_R0_REVERSE_CACHE=0` to compare with direct loads. |
| R1 forward | Retain the two scalar paths' coefficients for consecutive edges in the same interval. The radial table is shared across species. |
| R1 reverse | Unroll the edge loop by two. Reuse consecutive receiver adjoints and keep the spline loads per edge. |

Each edge retains its own geometry, angular terms and cutoff check. The
cache stores polynomial coefficients only. Even an interval hit requires
evaluation at the current radius. The original edge accumulation order
is preserved.

## Build and use

Follow the [XL MP-0 build steps](../../xl/mace/mp0/README.md#build) from
the FastEq checkout. The XL base patches must precede the four patches
in this directory. Use a fresh XL source tree when updating the patch
stack, including `mp-warp.patch`. Rebuild the native extension and regenerate its
Python overlay together after changing the shared template. The overlay
copies the renderer and both R1 headers into the isolated runtime.

Set `XL_R0_PACK`, `XL_R1_PRUNE` and `XL_R1_WARP` before loading a model.
The default `auto` checks compatibility. See the
[selection rules and GPU checks](../../xl/mace/mp0/README.md#selection-and-fallback).
The calculator remains `symmetrix.calculator.FastEqSymmetrix`.
