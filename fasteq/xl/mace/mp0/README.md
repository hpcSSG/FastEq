# MACE-MP-0 medium on the XL whole-module runtime

This opt-in profile targets frozen FP32 inference on H100 with Symmetrix-XL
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
# Direct CUDA inference. Omit the next two commands for a P0/P1-only build.
git -C "$XL_SRC" apply --check "$mp/mp-cuda.patch"
git -C "$XL_SRC" apply "$mp/mp-cuda.patch"
# Optional A1 GEMM with direct reads and writes on the MP-0 activation layout.
git -C "$XL_SRC" apply --check "$mp/mp-a1.patch"
git -C "$XL_SRC" apply "$mp/mp-a1.patch"
# Optional direct R0 and R1 MLPs for SegmentedMACE. Apply after mp-a1.patch.
git -C "$XL_SRC" apply --check "$mp/mp-exact.patch"
git -C "$XL_SRC" apply "$mp/mp-exact.patch"
# Optional precision controls. Apply after mp-exact.patch.
git -C "$XL_SRC" apply --check "$mp/mp-precision.patch"
git -C "$XL_SRC" apply "$mp/mp-precision.patch"
CUDA_HOME=/usr/local/cuda-12.8 bash "$mp/build_native.sh" "$XL_SRC" "$OUT"
python "$mp/prepare_frontend.py" --output "$OUT/frontend"
export PYTHONPATH="$OUT/frontend:$OUT/backend${PYTHONPATH:+:$PYTHONPATH}"
export SYMMETRIX_BACKEND=cuda12-sm90
```

The build uses XL's development runtime component. The Python overlay
links to the installed package and writes a private calculator and direct
renderer. Keep the original install available. You can also pass
`--source /path/to/site-packages/symmetrix` to the preparation script.
An existing compatible MP-0 native backend can be reused for its original
features. The precision controls require rebuilding both the native backend
and frontend using the commands above. Earlier builds may silently ignore
the native flags even when the Python engine reports them as enabled.

## Run

Use an XL JSON export of the original MP-0 medium checkpoint.

```python
from symmetrix.calculator import FastEqSymmetrix

calc = FastEqSymmetrix("mp.json", fasteq_r1_mode="horner")
print(calc.fasteq_r1_info["source_sha"])
```

For a native R1 comparison use `symmetrix.Symmetrix` with
`execution_pipeline="whole-module"`, `streamed_edges="direct"`,
`dtype="float32"` and `execution_profile="speed"`. Both calculators
use the residual and shared radial patches.

## Direct CUDA inference

With `mp-cuda.patch`, the default `XL_MP_CUDA=1` routes the supported
MP-0 medium FP32 full graph through CUDA kernels on the XL stream. It
covers segmented geometry, both spherical harmonic plans, R0, M0, H1,
A1 packing and unpacking, M1, H2, readout, MLP, force and stress reduction.
The R1 FastEq renderer, cuBLAS and SpheriCart CUDA computation are retained.
Kokkos still manages the execution space and views. Other models, tiled
plans, weighted edges and unsupported shapes can use the fallback kernels.

R0 uses 16 lanes per edge and a fixed rounding order for the directional
norm in the recomputed spherical harmonic gradients. H1 reuses features
across channels. Stress accumulates all nine components in FP64 and uses
a second reduction for large edge lists. The force scatter uses FP64 atomics,
so the last bits of sums can vary between runs.

Set `XL_MP_CUDA=0` to benchmark the P0/P1 implementation below in the same
extension. Leave `XL_MP_CUDA_SKIP` unset outside operator diagnostics.
The following regression compares the two paths on the same graph and
checks for residual Kokkos launches. Use a full graph with the expected
MP-0 topology and an XL interpreter with PyTorch and CUPTI.

```bash
python "$mp/check_kokkos.py" /path/to/mp.json /path/to/coo.npz --cuda
```

## Evaluating R0 and R1 without radial interpolation

The default is `XL_RADIAL=spline`. To evaluate the two radial networks at
the current edge distances, rebuild the extension with `mp-exact.patch`
and refresh the frontend. Use the segmented engine in `../engine.py`.
The standalone ASE calculator shown above does not register this callback.
Set the variables before constructing the calculator in a dedicated process.

```bash
export XL_RADIAL=network XL_MP_CUDA=1 XL_R1_TILE=32 XL_A1_FUSED=1
export XL_NETWORK_IMPL=triton  # or torch for the plain PyTorch implementation
unset XL_MP_CUDA_SKIP
```

With the MACE directory on the Python path, use the same segmented API as
for a spline evaluation. The graph holds directed edges and integer periodic
offsets. Only reuse its topology while it is valid.

```python
import torch
from engine import SegmentedMACE, load_model

torch.backends.cuda.matmul.allow_tf32 = False
calc, info = load_model("mp.json", "horner", "cache")
assert info["radial_mode"] == "network"
engine = SegmentedMACE(calc)
energy, forces, stress = engine.evaluate(x, cells, (sizes, numbers, raw))
assert calc.fasteq_network.calls == 1
```

Both modes require the complete FP32 direct graph, at least one edge and
the original MP-0 medium export with compact radial weights. The network
mode requires CUDA PyTorch. The default implementation is `torch`. The
`triton` implementation also requires Triton and folds the R0 output
projection, H0 and A0 per species. Tested on H100 with PyTorch 2.7 and
Triton 3.3. Set TF32 off in the evaluator process for accuracy tests.

The native dispatcher borrows distances and sender types on the XL stream.
The Bessel basis and polynomial cutoff feed two MLPs. Each layer propagates
both values and their distance derivatives. The forward and reverse kernels
read these tensors in the original edge order. A scoped callback checks
the graph, stream and completion of all four stages on each call. The
loader may still construct the standard spline tables. Network evaluations
bypass their interpolation. The new R1 source uses a separate JIT key.

Allow at least 14,336 bytes per directed edge for FP32 values and derivatives
of 512 R0 and 1,280 R1 channels, plus temporary buffers and the XL working
set. Reduce the edge count per batch if memory is tight. This option targets
fixed-geometry accuracy checks. FP32 reductions and independent relaxation
trajectories can still differ from mace-torch.

## Fused direct radial kernels

Start with the same segmented CUDA engine and the `mp-exact.patch` build
above. An existing network-capable extension and frontend can be reused.
Run from a source checkout with PyTorch, a compatible host compiler and
`nvcc` on PATH. Set these variables before starting the worker.

```bash
export XL_RADIAL=network XL_MP_CUDA=1 XL_R1_TILE=32 XL_A1_FUSED=1
export XL_NETWORK_IMPL=cuda
unset XL_MP_CUDA_SKIP
```

| Setting | Behavior |
|---|---|
| `XL_NETWORK_IMPL=cuda` | Compile a fixed CUDA template with 32 edges per hidden block, 64 × 128 projection blocks and 4 × 8 thread tiles. |
| `XL_NETWORK_IMPL=uniform1d` | Generate the inner FMA sequences using FastEq LARS and select a tile per edge-count bucket. |
| `XL_RADIAL_TUNE=0` | Use Uniform1D with the same fixed tiles as CUDA. The default is 1. |
| `XL_RADIAL_REUSE=1` | Try exact, within-call sharing for repeated geometries on either fused backend. Off by default. |
| `XL_RADIAL_CACHE` | Private compiled kernels and tuning records, default `~/.cache/fasteq/mp0_radial`. |

The shared hidden kernel evaluates the FP64 Bessel basis and the cutoff
once per edge, then both FP32 MLPs with analytic distance derivatives.
Value and tangent pairs live in shared memory between layers. The final
kernel projects both networks on one grid. R0 groups by sender species
using GPU counts, offsets and row indices. R1 uses contiguous input rows.
Both results go back into XL's original directed-edge order on its stream.
Only the two final projection tensors and the last hidden activations
need GPU allocations of order edges times channels. Routing uses a small
integer workspace. There is no TF32, spline evaluation or gradient tape
in these radial kernels.

The generator calls `LARSUniform1DScheduler` for each outer product at
fixed reduction index, with the uniform scalar set to one. The dot-product
reduction order stays fixed. The activation, derivative, grouping, and
packing logic are CUDA templates. Uniform1D uses the project's
`select_best` and `benchmark_sizes` on six tile configurations. A bucket
is tuned on its first actual input, with upper bounds of 8192, 32768,
98304 and 262144 directed edges followed by the largest bucket. Tuning
includes routing, both fused kernels and temporary allocations. Cache
entries depend on the source, GPU, toolchain and configuration. If the
engine is copied outside this tree, set `FASTEQ_ROOT` to the directory
containing `ops/auto_schedule`. Cold compilation can dominate short runs.

For at least 8192 edges, the reuse option checks exact FP64 distances.
If no more than one quarter of the rows have distinct distances it also
checks sender types. At most one quarter distinct pairs triggers a compact
evaluation and a vectorized CUDA expansion to both full value/tangent
tensors. No distance binning or cross-step caching is involved. The unique
operations synchronize with the host. Keep this option disabled on ordinary
relaxation batches unless profiling shows frequent, exact repeats.

Test the generator and all six CUDA variants from the FastEq checkout.

```bash
python fasteq/xl/mace/mp0/test_radial_codegen.py
python fasteq/xl/mace/mp0/check_fused.py /path/to/mp.json
```

## Ordered reductions and mixed precision

The optional `mp-precision.patch` targets the same segmented MP-0 medium
engine. Use a newly built backend and a matching frontend. Run the four
combinations of the following two controls in separate worker processes.
Both default to 0, preserving the original network schedule and JIT key.

```bash
export XL_MP_CUDA=1 XL_RADIAL=network XL_R1_TILE=32 XL_A1_FUSED=1
export XL_NETWORK_IMPL=cuda XL_RADIAL_REUSE=0
export XL_DETERMINISTIC=1 XL_ACCUM64=1
unset XL_MP_CUDA_SKIP
```

* `XL_DETERMINISTIC=1` orders edges by receiver, sender, then integer
  periodic shift at graph bind time. R0 reverse uses 16 lanes per edge.
  The R1 fused reverse keeps its source-owned traversal and explicitly
  orders the warp and block sums. Atom forces use an FP64 warp gather
  over the two CSR lists. Periodic self-images cancel in this gather
  and still contribute to stress. Stress uses a fixed eight tiles per
  crystal and a second FP64 reduction, independent of the batch average.
* `XL_ACCUM64=1` retains FP32 products and accumulates the R0 coordinate
  gradient and R1 reverse contractions in FP64. Source adjoints are
  rounded back to FP32 on output. Forward activations, radial projections
  and cuBLAS precision stay unchanged. The JIT cache key incorporates the
  specialized reverse source.

Use the segmented network API above, with a complete directed graph.
Keep these settings fixed for the lifetime of the worker. Check repeated
energy, forces and stress on identical geometry and hardware, then measure
errors against a common reference. Changing graph membership, GPU targets,
batch shapes or optimizer trajectories can still change results.

## P0/P1 Kokkos baseline

`mp-kokkos.patch` changes the compiled XL extension for this MP-0 profile.
Rebuild the extension to use it. The R1 renderer, model weights, cutoff,
EqLinear setting and relaxation parameters are unchanged.

| Environment variable | Default | Alternatives |
|---|---|---|
| `XL_R0_FORWARD` | `fused` traverses all four angular orders together | `stock` |
| `XL_R0_REVERSE` | `auto` times `edge16` and `warp16` | `edge16`, `warp16`, `edge32`, `receiver`, `warp`, `auto_fast` |
| `XL_M1_REVERSE` | `channel` stages 16 inputs privately before writing gradients | `stock` |
| `XL_R0_LOG` | `0` | `1` prints the winner and median nanoseconds per edge |

On the eligible full FP32 graph, `warp16` assigns eight groups of 16 lanes
to each receiver. Each group owns one edge at a time and uses masked shuffles
to keep the original reduction order. `warp` uses four groups of 32.
The default probes each candidate three times over six ordinary evaluations
and synchronizes only the profiling stream during sampling. There is no
duplicate force evaluation. The thread-local cache keys include device,
atom count rounded down to a power of two, average degree band (boundaries
24, 48 and 80) and search mode. New processes tune independently. A cached
choice is reused on subsequent steps. Explicit evaluator overrides win.

`auto_fast` also considers `edge32`, `receiver` and `warp` over 15 evaluations.
These can change floating-point reduction order, including during sampling.
Check the force and stress differences for your inputs, especially when
forces are large. Log columns follow the order `edge16,warp16,edge32,receiver,warp`.
Zero entries denote candidates skipped by the default search.

For the previous paths set all three variables before launching the service.

```bash
export XL_MP_CUDA=0 XL_R0_FORWARD=stock XL_R0_REVERSE=edge16 XL_M1_REVERSE=stock
```

Run a GPU regression check with an exported model and a prepared COO file.
The test switches policies inside its own process, checks energies, forces
and stresses after coordinate perturbations and graph rebinds, and verifies
the three optimized kernel symbols using the CUDA profiler.

```bash
python "$mp/check_kokkos.py" /path/to/mp.json /path/to/coo.npz
```

The input archive contains positions `x[N,3]`, cells `h[B,3,3]`, atomic
numbers `z[N]`, and a flat integer `raw` array with all receiver indices,
all sender indices, then the flattened `[E,3]` periodic shifts. Include
`sizes[B]` for a multi-crystal graph. Use the existing MP-0 medium profile
with PyTorch and CUPTI in the XL interpreter.

## Tiled reverse and direct A1

For the FP32 MP-0 medium direct CUDA profile on H100, set these variables
before constructing the calculator or starting the RelaxOS pool.

```bash
export XL_MP_CUDA=1 XL_R1_TILE=32 XL_A1_FUSED=1
```

The original CUDA profile is available with `XL_R1_TILE=0 XL_A1_FUSED=0`.
Both options default to zero. Keep separate RelaxOS profile directories
when benchmarking them. The R1 module hash changes with the tile setting
and is checked on load. Build the A1 patch into the backend before
enabling the GEMM option. The frontend handles the R1 option.

* R1 processes up to 32 scheduled edges for one source at a time. Each
  participating lane computes one harmonic gradient, then all 128 channels
  visit the edges in the original order. Four warp partials per component
  are reduced in the original order at the end of each tile. Inactive edges,
  short final tiles and supplied gradients use the same source schedule.
* A1 uses the node pitch as the matrix leading dimension and the angular
  components as the batch. Each output component has disjoint storage.
  FP32 cuBLAS reads and writes the original tensors, avoiding flattening
  copies in both directions. The existing small-node path has no such
  copies and retains its own accumulation order. Value 2 is a diagnostic
  alternative that issues separate per-component GEMMs.

For an end-to-end comparison retain energy, forces and stress, the same
graph policy, and the same input order. The original and tiled R1
implementations must be loaded in separate calculator instances.

## Implementation and checks

- `mp-r1.patch` allows the first residual on the fixed-weight CUDA path.
  It combines the projected residual and the scalar skip update while
  retaining the separate scalar features needed by the readout.
- `mp-shared.patch` checks that the receiver-dependent projections agree.
  It keeps sender-specific H0 features while sharing radial coefficients.
- `fasteq_direct.py` extracts the 86 CG terms from the exact XL renderer and
  applies the measured FastEq LARS order, grouped reverse and paired Horner
  evaluation. The plan is pinned to FastEq revision
  `4ac2b55e4c6165bbcc7d68d20b0d4b50fa2d183c`. Both source digests are
  checked, and the build identity includes the selected mode and both
  hashes. Changes to the model topology or renderer require revalidation.

Run `python "$mp/test_direct.py"` for CPU tests. To include the source
reproduction check, set `FASTEQ_MP0_NATIVE_SOURCE` to the native direct
`module.cu` next to the baseline calculator's `jit_artifact_path`.
The test checks the complete rendered CUDA module against the validated
Horner digest. Model weights and generated CUDA modules are external
inputs and are not distributed with this adapter.
