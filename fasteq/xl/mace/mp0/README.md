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
# Optional high-accuracy radial path for both interactions.
git -C "$XL_SRC" apply --check "$mp/mp-spline4096.patch"
git -C "$XL_SRC" apply "$mp/mp-spline4096.patch"
CUDA_HOME=/usr/local/cuda-12.8 bash "$mp/build_native.sh" "$XL_SRC" "$OUT"
python "$mp/prepare_frontend.py" --output "$OUT/frontend"
export PYTHONPATH="$OUT/frontend:$OUT/backend${PYTHONPATH:+:$PYTHONPATH}"
export SYMMETRIX_BACKEND=cuda12-sm90
```

The build uses XL's development runtime component. The Python overlay
links to the installed package and writes a private calculator and direct
renderer. Keep the original install available. You can also pass
`--source /path/to/site-packages/symmetrix` to the preparation script.
With an existing compatible MP-0 native backend, only prepare the frontend
and use the existing backend directory on `PYTHONPATH`.

## High-accuracy segmented EFS

With the optional native patch and a newly prepared frontend, set
`XL_RADIAL=spline4096 XL_MP_CUDA=1 XL_A1_FUSED=1 XL_R1_TILE=0` and use
the **horner** backend of `fasteq/xl/mace/engine.py`. Unset
`XL_MP_CUDA_SKIP`. Leave XL_RADIAL unset for the original spline path.
The segmented runner installs the tables on first bind. A bare calculator
call outside that runner still uses XL's original tables. Call
`runner.close()` after the last evaluation when embedding the runner.

This profile targets the frozen 89-element medium export whose SHA-256
is pinned in `spline4096.py`. It requires NumPy, SciPy, CUDA PyTorch for
storage, and cuBLAS 12. Use one runner per worker with a complete graph on
one device and one host thread. Only first-order EFS is supported.
The prepared geometry must have positive edge lengths.

At initialization both distance MLPs are evaluated in FP64 on 4097 knots
over 0–6 Å. The native kernels evaluate the FP32 cubic and its derivative
from the same coefficients. R0 multiplies by the sender embedding before
aggregation. Receiver-independent A0 commutes with that sum, so four
strided batched GEMMs apply it per node and the reverse uses its transpose.
R1 shares a table across edge types. The two tables use 112 MiB, plus one
reusable workspace of 2048 FP32 values per node. No per-edge radial packet
or per-step CPU MLP is required.

Run each mode in a fresh process. Each input NPZ contains Cartesian
`x[N,3]`, cells `h[B,3,3]`, `sizes[B]`, atomic numbers `z[N]`, and
`raw[5*E]` (receivers, senders, then flattened integer shifts). Reference
arrays are `energy[B]`, `forces[N,3]`, and `stress[B,3,3]` in eV and Å units.

```bash
for mode in native horner spline4096; do
    python "$mp/check_spline4096.py" "$mode" "$MODEL" "$GRAPHS"/*.npz --cache "$OUT/cache"
done
```

On 1,000 crystals (36,300 nodes, 1,339,956 directed edges), the median
of three H100 runs with 30 timed evaluations per run was:

| Whole-module FP32 profile | R0 incl. A0 (ms) | R1 (ms) | EFS (ms) | Device peak (GiB) | Relative force L2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| XL direct, native R1 | 4.20 | 12.29 | 24.40 | 3.225 | 1.46e-3 |
| FastEq Horner | 4.20 | 12.20 | 24.29 | 3.225 | 1.46e-3 |
| FastEq 4096 | 5.37 | 13.73 | 27.11 | 3.676 | 1.44e-6 |

All three runs used the same direct CUDA backend with batched A1.
R0 and R1 are forward plus reverse kernel times from separate traces.
EFS includes geometry updates, reductions and host output on a prepared
graph. The peak is sampled whole-device NVML usage during warmup on an
otherwise idle device. The reference uses the original radial networks.
These measurements do not include startup or neighbor construction.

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
