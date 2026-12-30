# MatRIS 4M three-body inference

Standalone FP32 inference for energy, forces and stress (EFS) with frozen MatRIS 4M weights. The low-memory `optimized` path recomputes activations during backward. For repeated inference on large batches, the variants below keep more activations and reuse the fused CUTLASS projections. All retain both directions of attention probabilities.

## Shared atom-bond projections

Enable `shared_bonds=True` to share the atom graph projections across the two directions of each periodic bond. It is opt-in and works alongside the tiled three-body operators. For the frozen, short-range MatRIS 4M MatPES PBEv2 checkpoint (bd6307b), use FP32 with TF32 and autocast disabled.

```python
import torch
from compile_fusion import enable_compiled_fusion
from matris_stream import disable_streaming

torch.backends.cuda.matmul.allow_tf32 = False
model.eval().requires_grad_(False)
enable_compiled_fusion(
    model, tile_size=393216, variant="scatter_grad", compact=True,
    fold=True, prepack=True, derivative_cache=True, shared_bonds=True,
)
prediction = model(graphs, task="efs", mode="fast", tf32=False,
                   activation_checkpoint=False)
disable_streaming(model)
```

For eager fusion pass the same flag to `matris_fusion.enable_fusion`. The compiled dispatcher is `model._compiled_forward`. Calling `model.forward_core` directly bypasses the compiled settings. The original interaction blocks and state dictionary remain intact. Installation requires an FP32 CUDA model and nvcc. Run `python check_shared_bonds.py` with `MATRIS_CHECKPOINT` and `CUTLASS_INCLUDE_DIR` set to verify projections, gradients, both dispatchers, weight updates and restoration.

All four atom-attention and atom-refinement blocks evaluate one edge projection per undirected bond and two endpoint projections per atom. Per-element terms in the initial atom attention are folded once. All later features are computed at the current coordinates. The energy derivative combines reverse-edge contributions and reduces endpoint gradients using the graph CSR. The envelope projection is shared by each direction in atom refinement. Floating-point accumulation order differs from the baseline.

Use only paired graphs from the standard MatRIS converter. Every undirected ID must have exactly two opposite directed rows and a valid representative, including periodic self-images. Maps are rebuilt for each graph. The CUDA kernels trust those indices. Use one frozen model per worker, avoid writes through `.data`, and use normal versioned parameter updates. This path supports energy, forces and stress, with no training or higher derivatives.

## Frozen weights and cached derivatives

For repeated 768- and 1,500-atom EFS inference on the H100 setup in this section, use the two switches below. For the 12- and 96-atom batches, upstream fast remained quicker.

```python
from compile_fusion import enable_compiled_fusion
enable_compiled_fusion(model, tile_size=393216, variant="scatter_grad",
                       compact=True, fold=True, prepack=True, derivative_cache=True)
```

All cache switches default to false and require compiled `scatter_grad`. Use one frozen model per concurrent worker.

* `prepack` builds the gated MLP matrices and the joint attention backward projection once per layer. The packs take about 5.52 MiB of persistent FP32 storage per model. A parameter replacement, version change, device, dtype or stream change triggers repacking. Use normal PyTorch updates between calls and avoid writes through `.data`.
* `derivative_cache` stores the first gated MLP SiLU derivative in the original preactivation allocation. A matching CUTLASS backward kernel multiplies by this derivative. Both attention probabilities remain available. The separate refinement FFN keeps its preactivation.
* `norm_cache` stores two means and two reciprocal standard deviations per angle per layer operation. This added about 48 MiB at 1,500 atoms and gave no consistent benefit on the large batches.

**Median wall time in ms** for full FP32 EFS with prebuilt Si/Cu graphs. All FastEq columns include compaction and folding. Each variant had 4 warmups and 30 interleaved timed calls per size. All 840 timed calls passed the numerical checks. Both large batches beat the compact + fold baseline in all 30 paired rounds with prepacking and SiLU derivative caching enabled.

| Atoms | fast | compact + fold | + pack | + SiLU | + norm | + pack and SiLU | + all three |
|---|---:|---:|---:|---:|---:|---:|---:|
| 12 | **21.66** | 27.16 | 26.40 | 27.42 | 27.81 | 26.04 | 25.83 |
| 96 | **18.83** | 23.73 | 22.38 | 23.97 | 23.87 | 22.37 | 22.18 |
| 768 | 57.10 | 48.61 | 48.29 | 48.19 | 48.83 | **47.67** | 47.72 |
| 1,500 | 101.13 | 86.04 | 85.90 | 85.17 | 86.45 | **84.67** | 84.69 |

See [large results](results/cache_full.csv), [small results](results/cache_small.csv) and raw samples for [large](results/cache_full.json) and [small](results/cache_small.json) batches. At 1,500 atoms, the recommended combination reduced latency by 1.59% versus compact + fold and 16.27% versus fast. Its incremental peak was 13.73 GiB above resident allocations including prepacked weights. The first call took 17.04 s after dispatcher setup.

This comparison used H100 80 GB, Python 3.10.18, PyTorch 2.7.0+cu128, Triton 3.3 and CUDA 12.8 with TF32 off. The earlier PyTorch 2.11 installation became unavailable. Compare within each run. For 2.7 only, in a private copy of the pinned MatRIS source, skip the three unsupported assignments in `matris/model/compile.py` for `inductor_config.eager_numerics.division_rounding`, `inductor_config.triton.mix_order_reduction` and `inductor_config.quiesce_async_compile_pool`. All variants including upstream fast used this same copy. Use the setup below, then run each group on an idle GPU.

```bash
python check_line_maps.py
python cutlass_mlp.py
for group in full small; do
  sizes="5 4"
  if [ "$group" = small ]; then sizes="1 2"; fi
  python bench_compile.py --checkpoint "$MATRIS_CKPT" --tile 393216 --sizes $sizes \
    --warmup 4 --repeat 30 --phase-repeat 6 --variants compact_fold_compile \
    prepack_compile derivative_compile norm_compile prepack_derivative_compile \
    prepack_derivative_norm_compile --output "$run/cache_$group.json"
done
```

## Eliminating redundant work

For repeated 768- and 1,500-atom EFS calls, use the following configuration after the CUTLASS setup below. These optional flags apply to compiled inference. They leave both attention probability tensors intact. All are off by default.

```python
from compile_fusion import enable_compiled_fusion
enable_compiled_fusion(model, tile_size=393216, variant="scatter_grad", compact=True, fold=True)
```

The [second H100 FP32 run](results/embedding_fold.csv) compared folding with the other reductions on the same Si/Cu graphs. Each variant had four warmups and 30 interleaved timed calls per size. All 360 calls passed the EFS checks. Compare variants within a run. First calls include compilation and are excluded from the steady-state medians below. The recommended configuration took 26.84 s on its first 1,500-atom call.

| Atoms | fast (ms) | scatter_grad (ms) | compact + unique (ms) | fold (ms) | compact + fold (ms) | all three (ms) |
|---|---:|---:|---:|---:|---:|---:|
| 768 | 56.89 | 50.83 | 49.29 | 49.33 | **48.63** | 48.88 |
| 1,500 | 99.38 | 87.74 | 84.61 | 85.51 | **83.63** | 83.82 |

At 1,500 atoms, compaction plus folding reduced latency by 4.68% versus scatter_grad and 15.85% versus upstream. Incremental peak allocation was 13.52 GiB. Adding unique angles brought it to 13.43 GiB with a small latency increase. [Raw measurements](results/embedding_fold.json) include phase samples, errors and per-call timings.

* `compact=True` projects only bonds appearing in either role of the line graph. It removes empty softmax groups, preserves row order and scatters zero-filled reductions back before the original bond updates. The atom graph retains every bond.
* `unique=True` embeds each unordered pair of directed vector IDs once, then restores directed rows before attention. Autograd accumulates both directions into the same initial embedding and uses the saved forward intermediates. This path allocates the unique embedding for the whole batch.
* `fold=True` composes adjacent bias-free linear maps before applying them to the Fourier basis and radial features. It evaluates the initial bond transform once per undirected bond, assuming the standard MatRIS pair of opposite directed edges. With compaction it also restricts the three-body radial basis to active bonds. The changed FP32 evaluation order can affect rounding.

The [first H100 FP32 comparison](results/line_reductions.csv) used 4 warmups and 24 interleaved EFS calls per size and variant. Timings include rebuilding the maps from prebuilt graphs on every call. Data-dependent index discovery runs outside the compiled core and can synchronize CUDA. The two sizes share a compiled model. Every timed call passed the EFS checks.

| Atoms | fast (ms) | scatter_grad (ms) | compact (ms) | unique (ms) | compact + unique (ms) |
|---|---:|---:|---:|---:|---:|
| 768 | 55.38 | 48.62 | 47.80 | 47.83 | 47.04 |
| 1,500 | 99.19 | 87.50 | 85.63 | 86.22 | 84.34 |

Run [map and gradient checks](check_line_maps.py) on CPU and reproduce the [raw timings](results/line_reductions.json) on CUDA with the setup below.

```bash
python check_line_maps.py
python bench_compile.py --checkpoint "$MATRIS_CKPT" --tile 393216 --sizes 5 4 \
  --warmup 4 --repeat 24 --phase-repeat 6 --variants scatter_grad_compile \
  compact_compile unique_compile combined_compile --output "$run/line_reductions.json"
python bench_compile.py --checkpoint "$MATRIS_CKPT" --tile 393216 --sizes 5 4 \
  --warmup 4 --repeat 30 --phase-repeat 7 --variants scatter_grad_compile \
  combined_compile fold_compile compact_fold_compile combined_fold_compile \
  --output "$run/embedding_fold.json"
```

## Performance with cached activations

Use upstream `fast` for the 12- and 96-atom batches tested here. The larger batches above use [compiled scatter_grad](results/speed_final.csv) as their baseline. After setup, replace the eager installation in the usage example with the following lines. Keep the frozen model installed across calls.

```python
from compile_fusion import enable_compiled_fusion
enable_compiled_fusion(model, tile_size=393216, variant="scatter_grad")
```

**Full EFS median in ms** on one H100, with identical FP32 weights, TF32 off, and prebuilt graphs. All six variants compile the core. Each variant had 4 warmups per size, 36 interleaved timed calls and 9 additional phase samples. All 864 [timed calls](results/speed_final.json) passed the EFS checks. The largest graph fits in one tile. This configuration favors speed and allows the activation cache to grow with angle count.

| Atoms | Upstream fast | cached | speed | scatter_grad | gate_grad | first_grad |
|---:|---:|---:|---:|---:|---:|---:|
| 12 | 21.857 | 26.749 | 26.185 | 25.505 | 25.428 | 25.991 |
| 96 | 22.592 | 28.160 | 26.909 | 26.962 | 26.443 | 26.727 |
| 768 | 56.044 | 52.875 | 49.637 | 49.196 | 51.478 | 49.733 |
| 1,500 | 101.488 | 97.436 | 91.466 | 90.590 | 94.884 | 91.784 |

At 1,500 atoms, `scatter_grad` reduced latency by **10.74%** versus upstream and **7.03%** versus compiled `cached`. It beat both in 36 of 36 rounds. The force/stress head fell from 56.17 ms upstream to 45.01 ms, while forward went from 44.57 to 44.84 ms. Incremental peak allocations above the resident models were 15.416 GiB upstream, 13.796 GiB for `cached` and 13.607 GiB for `scatter_grad`. The latter's P90 latency was 91.52 ms.

These opt-in paths use `enable_compiled_fusion` with the CUTLASS setup below. The first projection writes the SiLU preactivation directly into a cache. Attention also saves the two second-layer projections and derives the gated message inside its backward kernel. Refinement saves the message and, when another interaction follows, the FFN preactivation. This avoids replaying both gated linear layers and the first FFN linear layer. The compiled operator namespace distinguishes cache layouts across processes.

| Variant | Backward implementation |
|---|---|
| `speed` | Cached projections, fused gate and attention derivatives, CUTLASS residual projection |
| `scatter_grad` | [CUTLASS](cutlass_grad.cu) computes the second linear input gradient and fuses the first SiLU derivative with bond and atom accumulation |
| `gate_grad` | Also computes the refinement LayerNorm and gate derivatives in the same CUDA kernel as the second projection and scatter |
| `first_grad` | A [CUTLASS input iterator](cutlass_first_grad.cu) computes the refinement SiLU derivative and projected atom and bond contributions as the first projection reads them |

For all three gradient experiments the shared feature transposes run once per layer after the tile contributions are accumulated. This preserves repeated bond and atom indices. The `gate_grad` and `first_grad` variants test different fusion boundaries.

In the [tile sweep](results/speedtiles.csv), the 1,500-atom `speed` median fell from 94.13 ms at 65,536 angles per tile to 89.12 ms at 393,216. Incremental peak allocation rose from 12.67 to 13.61 GiB. At 393,216 the largest test graph fits in one tile. An [earlier 131,072-angle comparison](results/grad1.csv) measured 92.88 ms for `scatter_grad` versus 101.31 ms for upstream. Compare results within each run.

To reproduce the tuning runs after setup, set `CUTLASS_INCLUDE_DIR` to the CUTLASS 4.8 include directory.

```bash
python check_fusion.py --checkpoint "$MATRIS_CKPT" --variants cached speed scatter_grad gate_grad first_grad
python bench_compile.py --checkpoint "$MATRIS_CKPT" --tile 131072 --repeat 32 --phase-repeat 9 \
  --variants cached_compile speed_compile scatter_grad_compile gate_grad_compile --output "$run/grad1.json"
python bench_compile.py --checkpoint "$MATRIS_CKPT" --sizes 4 5 --tile 131072 --repeat 32 \
  --variants cached_compile --speed-tiles 65536 131072 196608 393216 --output "$run/speedtiles.json"
python bench_compile.py --checkpoint "$MATRIS_CKPT" --tile 393216 --repeat 36 --phase-repeat 9 \
  --variants cached_compile speed_compile scatter_grad_compile gate_grad_compile first_grad_compile \
  --output "$run/speed_final.json"
python summarize.py "$run/speed_final.json"
```

## Earlier H100 measurements with eager FastEq dispatch

The largest batch contained 1,500 atoms, 85,000 directed edges and 393,000 directed angles. All tiled runs below used 65,536 angles per tile. Times are medians in milliseconds.

| Variant | Forward | Force/stress head | Full EFS | EFS P90 | Peak GiB | CUDA kernels |
|---|---:|---:|---:|---:|---:|---:|
| Upstream `fast` | 44.18 | 56.12 | 99.52 | 99.91 | 15.509 | 1,028 |
| Tiled `stream` | 92.53 | 140.89 | 231.64 | 232.05 | 7.453 | 4,564 |
| Forward fusion `fused` | 67.14 | 140.90 | 206.28 | 206.47 | 7.453 | 3,970 |
| Backward fusion `backward` | 92.48 | 114.45 | 205.24 | 205.59 | 7.234 | 3,858 |
| Combined fusion `both` | 67.11 | 114.45 | 179.84 | 179.98 | 7.234 | 3,264 |
| Split projections `optimized` | 49.23 | 75.28 | 122.78 | 122.93 | 7.254 | 2,544 |
| Saved activations `cached` | 50.23 | 55.98 | 104.42 | 104.58 | 13.205 | 2,340 |

Relative to the initial tiled implementation, `optimized` achieved **1.89×** throughput and `cached` achieved **2.22×**. For the two smallest batches, all angles fit in a single tile and splitting projections gave little benefit over `both`.

The four implementation columns below give **median ms per EFS call / peak GiB**.

The last two columns show **relative throughput / peak memory saved** against MatRIS 4M `fast` at each size. Throughput is the baseline median divided by the variant median. A ratio below 1× means the variant is slower. Both comparisons use unrounded values.

| Atoms | Directed angles | MatRIS `fast` | `stream` | `optimized` | `cached` | `optimized` vs baseline | `cached` vs baseline |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 12 | 3,144 | 18.24 / 0.206 | 30.49 / 0.161 | 28.02 / 0.152 | 27.17 / 0.192 | 0.65× / 26.1% | 0.67× / 6.7% |
| 96 | 25,152 | 18.44 / 1.109 | 30.58 / 0.743 | 28.59 / 0.666 | 27.52 / 0.987 | 0.64× / 40.0% | 0.67× / 11.0% |
| 768 | 201,216 | 56.96 / 8.059 | 126.44 / 4.207 | 69.65 / 3.938 | 60.00 / 6.820 | 0.82× / 51.1% | 0.95× / 15.4% |
| 1,500 | 393,000 | 99.52 / 15.509 | 231.64 / 7.453 | 122.78 / 7.254 | 104.42 / 13.205 | 0.81× / 53.2% | 0.95× / 14.9% |

[Seven-variant CSV](results/fusion_full.csv) · [Individual timings and errors](results/fusion_full.json) · [Kernel counts](results/kernel_counts.json) · [Earlier six-variant run](results/fusion.csv) · [Tile-size sweep](results/h100.csv)

## Optional torch.compile for the fused core

In [MatRIS fast inference](https://github.com/HPC-AI-Team/MatRIS/blob/bd6307bd1d37dbf741ed586f44ae41a3a52ced19/matris/model/model.py#L299-L319), the first fast call installs `torch.compile(self.forward_core, dynamic=True)`. FastEq's `enable_fusion` installs an eager dispatcher in that slot. To compile the fused model, replace the `enable_fusion(...)` line in the example below with the following code before the first EFS call.

```python
from compile_fusion import enable_compiled_fusion
enable_compiled_fusion(model, tile_size=65536, variant="optimized")  # or "cached"
```

[The adapter](compile_fusion.py) uses Inductor with `dynamic=True, fullgraph=True` for the core. The tiled embedding, attention and refinement operations and their input derivatives are registered as opaque CUDA operators. Inductor sees the surrounding tensor operations. Graph preparation and the outer force/stress head run outside the compiled core. Both variants keep the two softmax probability tensors. In `cached`, each layer writes its tile activations directly to a packed buffer so the operator returns a fixed number of tensors across tile counts.

The following **separate H100 run** compares all five paths with identical weights and prebuilt graphs. Each cell gives **median EFS ms / incremental peak GiB**. Since five model instances stay resident, memory here is the maximum allocation above each call's starting level. The earlier table reports total peak allocation. After four warmups per size, the benchmark interleaves 20 timed calls per variant and collects five additional phase samples.

| Atoms | Upstream `fast` | `optimized` | `optimized` + compile | `cached` | `cached` + compile |
|---:|---:|---:|---:|---:|---:|
| 12 | 21.990 / 0.126 | 35.727 / 0.072 | 27.163 / 0.073 | 34.142 / 0.112 | 26.131 / 0.111 |
| 96 | 21.919 / 1.028 | 35.071 / 0.585 | 28.107 / 0.596 | 34.802 / 0.907 | 26.875 / 0.902 |
| 768 | 55.286 / 7.972 | 67.230 / 3.851 | 64.976 / 3.820 | 57.603 / 6.737 | 55.443 / 6.697 |
| 1,500 | 99.650 / 15.417 | 122.974 / 7.165 | 119.268 / 7.098 | 104.833 / 13.117 | 100.885 / 12.859 |

At 1,500 atoms, compilation reduced FastEq latency by 3.0% for `optimized` and 3.8% for `cached`. Relative to upstream `fast`, compiled `optimized` saved 54.0% of incremental peak memory at 19.7% higher latency. Compiled `cached` saved 16.6% at 1.2% higher latency.

Each compiled path captured one Dynamo graph across all four sizes with zero recorded graph breaks. The initial 12-atom call took 33.55 s for upstream, 13.63 s for compiled `optimized` and 7.81 s for compiled `cached`. These times include lazy setup and may benefit from shared caches. Reuse the installed model across calls. All 400 timed calls passed the EFS tolerances below. Across initial and timed calls, maximum absolute errors for the compiled FastEq paths were 7.16e-7 eV/atom, 8.50e-7 eV/Å and 5.25e-6 GPa.

[Per-call measurements](results/compile.json) · [CSV summary](results/compile.csv) · [Benchmark](bench_compile.py)

## Fused attention and gating

Use `variant="gate"` with `enable_compiled_fusion` or `enable_fusion` to opt in. [SplitMLP](split_mlp.py) computes the two LayerNorms, SiLU and sigmoid gates, both attention reductions and the residual in one Triton kernel. The reverse kernel uses the saved probabilities and consumes the recomputed message and its gradient locally. A single matrix multiplication projects the packed MLP and two logit gradients into angle space. Refinement still uses the low-memory `optimized` path.

In a [separate H100 run](results/gate.csv) at 65,536 angles per tile, the two compiled FastEq variants shared the same input graphs and weights. Each median uses 20 interleaved, synchronized EFS calls after four warmups. All 400 timed calls across five variants passed the numerical checks.

| Atoms | Compiled optimized (ms) | Compiled gate (ms) | Gate incremental peak (GiB) |
|---:|---:|---:|---:|
| 12 | 30.385 | 30.192 | 0.072 |
| 96 | 30.185 | 30.092 | 0.585 |
| 768 | 66.260 | 63.571 | 3.827 |
| 1,500 | 119.985 | 114.752 | 7.098 |

At 1,500 atoms, latency fell by **4.36%** while incremental peak allocation stayed at 7.098 GiB. The force/stress head, including backward, fell from 72.69 to 68.58 ms. Upstream fast took 100.11 ms and 15.419 GiB in this run. [Per-call data](results/gate.json) include cold calls and separate phase measurements.

[Nsight Compute hardware counters](results/gate_dram.csv) cover one warmed forward and input backward of the **first line-graph attention block** with real inputs and seeded random upstream gradients. The isolated block uses the eager dispatcher to expose the same tiled kernels. DRAM traffic fell from 18.309 to 15.898 GB (−13.17%, decimal GB). The block's incremental peak fell by 31.75 MiB. These counters cover only that block.

An [interleaved tile sweep](results/gate_tiles.csv) with 28 repeats per variant compared 32,768 to 131,072 angles per tile on the two largest batches. At 1,500 atoms, 32,768 gave 119.80 ms / 6.929 GiB, 65,536 gave 114.97 ms / 7.098 GiB and 131,072 gave 111.53 ms / 7.442 GiB. The low-memory compiled baseline at 65,536 took 120.34 ms / 7.098 GiB. [Raw timings](results/gate_tiles.json) include the upstream baseline.

## Optional CUTLASS angle projection

`variant="cutlass"` uses a [CUTLASS FP32 SIMT kernel](cutlass_angle.cu) for the attention input gradient. Its epilogue computes `packed @ weights + dnext * scale` with a separate scale per channel. The projection has shape [N, 512] × [512, 128]. The `gate` baseline uses PyTorch GEMM and a separate addcmul here. Both paths use the same Triton normalization, gating and reduction kernels. TF32 stays disabled.

The [warp sweep](results/cutlass_warps.csv) used a 128 × 128 × 8 threadblock. With the selected 64 × 64 × 8 warp, the 65,536-row projection took 0.206 ms versus 0.231 ms with the separate residual. At 3,144 rows the fused kernel was slower (0.054 versus 0.028 ms). Each latency is the median of 30 CUDA event samples with ten calls each. The [initial full-model run](results/cutlass.csv) and [initial hardware counters](results/cutlass_dram.csv) used a 64 × 32 × 8 warp.

The [final run](results/cutlass64.csv) used the selected warp and 65,536 angles per tile. All four paths compiled their model core and ran on the same H100. Each cell gives median EFS latency in ms over 32 interleaved runs. All 512 [timed calls](results/cutlass64.json) passed EFS validation.

| Atoms | Upstream fast | Optimized | Gate + cuBLAS | Gate + CUTLASS |
|---:|---:|---:|---:|---:|
| 12 | 23.340 | 29.556 | 29.529 | 28.903 |
| 96 | 23.246 | 29.992 | 29.482 | 29.720 |
| 768 | 56.436 | 66.419 | 63.636 | 63.351 |
| 1,500 | 100.672 | 120.669 | 115.502 | 114.739 |

At 1,500 atoms, the CUTLASS path reduced latency by 0.66% versus gate and 4.91% versus optimized. All three FastEq paths had a 7.098 GiB incremental peak versus 15.419 GiB upstream. CUTLASS was faster than gate in 31 of 32 rounds. [First-block DRAM counters](results/cutlass64_dram.csv) collected separately on two H100s measured 15.900 GB for gate and 15.518 GB for CUTLASS. The gain varies with shape, so CUTLASS remains opt-in.

The experiment used CUTLASS 4.8.0 headers and CUDA Toolkit 12.8. Use the setup below, then run the following commands with the include path adjusted for the local checkout. The profiling loop requires access to GPU performance counters through Nsight Compute.

```bash
export CUTLASS_INCLUDE_DIR=/path/to/cutlass/include
python cutlass_angle.py
python check_fusion.py --checkpoint "$MATRIS_CKPT" --variants gate cutlass cutlass_compile
python bench_compile.py --checkpoint "$MATRIS_CKPT" --variants optimized_compile gate_compile cutlass_compile \
  --repeat 32 --output "$run/cutlass64.json"
python summarize.py "$run/cutlass64.json"
for variant in gate cutlass; do
  ncu --replay-mode range --cache-control none --clock-control none \
    --metrics dram__bytes_read.sum,dram__bytes_write.sum --csv --page raw --print-units base \
    python profile_gate.py --checkpoint "$MATRIS_CKPT" --variant "$variant"
done
```

## CUTLASS first-layer MLP epilogue

The [first projection](cutlass_mlp.cu) uses a CUTLASS FP32 SIMT main loop with a 64 × 128 × 8 threadblock and 32 × 32 × 8 warp. The epilogue stages each accumulator tile in padded shared memory so a warp can read one angle's features in contiguous vectors. It adds the projected center atom (refinement only), target and source bonds, and bias before applying SiLU. Vectorized stores produce the contiguous [2, angles, 128] input for the next batched GEMM. This removes the [angles, 256] global projection workspace in forward. The hidden tensor and second GEMM remain.

Both new variants retain the CUTLASS angle-gradient projection and the two saved attention probabilities. Set `variant="epilogue"` to fuse the first MLP in attention and refinement forward. Set `variant="epilogue_replay"` to use it in local backward replay as well. Replay writes a tile-local preactivation for the SiLU derivative. Neither variant saves these activations across the full network.

The [forward-only Nsight Compute measurements](results/epilogue_shared_dram.csv) isolate the first attention block on the same H100 with 393,000 angles. The fused epilogue reduced DRAM traffic from 6.305 to 5.515 GB (−12.54%) and peak incremental allocation from 894 to 830 MiB. The 64 MiB difference matches 65,536 × 256 FP32 elements. The full EFS peak at this size remained 7.098 GiB.

[Full EFS latency](results/epilogue.csv) in ms on one H100, with 4 warmups and 32 interleaved calls per variant at 65,536 angles per tile. All 512 [timed calls](results/epilogue.json) passed the EFS checks. Times exclude compilation and neighbor construction.

| Atoms | Upstream fast | CUTLASS angle projection | + forward epilogue | + forward and replay epilogue |
|---:|---:|---:|---:|---:|
| 12 | 18.592 | 23.508 | 22.956 | 22.910 |
| 96 | 14.089 | 18.225 | 18.006 | 17.813 |
| 768 | 55.538 | 62.499 | 62.124 | 61.414 |
| 1,500 | 99.546 | 113.699 | 113.015 | 111.591 |

At 1,500 atoms the forward-only variant reduced latency by 0.60%. Fusing replay too reduced latency by 1.85% and beat the original CUTLASS path in all 32 rounds. A [separate 131,072-angle run](results/epilogue_large.csv) showed a 1.60% reduction with replay at 7.442 GiB. Compare medians within a run since upstream timing also varied between runs. The default dispatcher is unchanged.

The [isolated operator benchmark](results/epilogue_kernels.csv) uses random indices and preallocated buffers. At 65,536 rows the attention projection with gathers and SiLU took 0.203 ms using separate kernels and 0.179 ms with the shared-memory epilogue. Earlier experiments wrote directly from accumulator fragments with [64 × 32 warps](results/epi.csv) and [64 × 64 warps](results/epi64.csv). The shared-memory implementation was selected for its isolated operator results. The direct 64 × 64 variant recorded 110.29 ms with replay in a separate full-model run.

To reproduce with the CUTLASS setup above, run the following commands.

```bash
python cutlass_mlp.py
python bench_epilogue.py
python check_fusion.py --checkpoint "$MATRIS_CKPT" \
  --variants cutlass epilogue epilogue_replay epilogue_compile epilogue_replay_compile
python bench_compile.py --checkpoint "$MATRIS_CKPT" --repeat 32 --output "$run/epilogue.json" \
  --variants cutlass_compile epilogue_compile epilogue_replay_compile
python summarize.py "$run/epilogue.json"
python bench_compile.py --checkpoint "$MATRIS_CKPT" --repeat 32 --output "$run/epilogue_large.json" \
  --variants cutlass_compile epilogue_compile epilogue_replay_compile --tile 131072 --sizes 4 5
python summarize.py "$run/epilogue_large.json"
for variant in cutlass epilogue; do
  ncu --replay-mode range --cache-control none --clock-control none \
    --metrics dram__bytes_read.sum,dram__bytes_write.sum --csv --page raw --print-units base \
    python profile_gate.py --checkpoint "$MATRIS_CKPT" --variant "$variant" --forward-only
done
```

## Second projection and comparison with upstream fast

The optional `tail` variant extends `epilogue_replay`. During refinement forward, the [CUTLASS prototype](cutlass_tail.cu) runs the two 128-channel GEMMs in one threadblock, applies the two biases and LayerNorms, and multiplies SiLU by the sigmoid gate. A padded shared tile is reused between branches. This avoids writing and rereading a [2, rows, 128] FP32 tensor, 64 MiB at 65,536 rows. Attention still uses its dedicated fused reduction. Backward still reads both stored probabilities and replays the local MLP.

In the [isolated output projection test](results/tail.json), 65,536 rows took 0.175 ms with batched GEMM and the existing Triton tail, 0.173 ms with 32 rows per CTA and 0.161 ms with 64. At 25,152 rows the separate path won, 0.074 versus 0.082 ms for 64 rows per CTA. The experiment uses the 64-row implementation on tiles of at least 32,768 rows. That threshold is a heuristic. Smaller tiles retain the separate path.

The [same-GPU comparison](results/gap.json) used the H100, 1,500 atoms, 393,000 angles, 65,536 angles per tile, FP32, TF32 off, identical frozen weights and compiled model cores. EFS times are medians of 32 interleaved calls per variant. Phase medians use 15 separate CUDA event samples. The head includes differentiation and stress processing. Peak allocation is incremental. Three additional CUPTI traces per variant measure kernel counts and durations.

| Variant | Forward ms | Force/stress head ms | Full EFS ms | Incremental GiB | Kernels |
|---|---:|---:|---:|---:|---:|
| Upstream fast | 43.07 | 56.10 | 99.29 | 15.440 | 1,028 |
| FastEq cached | 47.00 | 53.29 | 100.35 | 12.879 | 2,042 |
| FastEq epilogue_replay | 44.53 | 66.69 | 111.27 | 7.117 | 2,010 |
| FastEq tail | 44.02 | 66.68 | 110.78 | 7.117 | 1,986 |

The new path won 30 of 32 rounds against `epilogue_replay` and removed 24 launches. Full EFS latency fell by 0.45%. The remaining difference from upstream is concentrated in the head. In the streamed backward, the first fused projection and the following GEMM together used about 14.4 ms of GPU kernel time across attention and refinement. This is measured work, and eliminating it would require storing or reconstructing activations elsewhere. The 48 `_combine_vjp` kernels took another 5.5 ms. The next experiment should measure a partial activation cache or a fused projection-gradient reduction against the same memory budget. Keep the default unchanged.

Reproduce the measurements with the CUTLASS setup above and CUPTI enabled. The profiler groups the first projection by its CUDA kernel name and the second by the immediately following GEMM. Per-kernel names are included for checking these groupings. The fused refinement kernel appears under `::tail<64>` in the names list.

```bash
python bench_tail.py --output "$run/tail.json"
python profile_gap.py --checkpoint "$MATRIS_CKPT" --sizes 5 --tile 65536 \
  --variants cached_compile epilogue_replay_compile tail_compile \
  --warmup 4 --repeat 32 --phase-repeat 15 --output "$run/gap.json"
```

## How the operators work

[The tiled scheduler](matris_stream.py) processes angle embeddings, line-graph attention, refinement and their derivatives in tiles. It completes each bond reduction before updating the dependent atom features. Both source and target softmax groups span all angles with the same undirected bond ID, including groups crossing tile boundaries. **Backward reads both saved probability tensors**. Their storage and the angle states still grow with the number of angles.

[CUDA kernels](fusion_kernels.cu) normalize scores in place and fuse weighted reductions with residual updates. [The backward pass](matris_fusion.py) combines the probability, pooled message and incoming gradient to compute the logit and message gradients. [SplitMLP](split_mlp.py) projects each shared atom and bond feature once per pass and uses Triton for gating, normalization and gradient accumulation. The `optimized` variant recomputes tile-local MLP features in backward. The `cached` variant stores the messages and intermediate activations.

## Setup and use

Run from this directory on Linux. The reference environment used Python 3.12.16, PyTorch 2.11.0+cu128 with Triton, CUDA Toolkit 12.8 including nvcc, a C++ compiler and one NVIDIA H100 80 GB HBM3. Install the CUDA build of PyTorch first. Pick an idle GPU before running. Each example run creates its own directory.

```bash
export CUDA_VISIBLE_DEVICES=0 TORCH_CUDA_ARCH_LIST=9.0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pip install ase pymatgen ninja
mkdir -p runs
run=$(mktemp -d "$PWD/runs/matris.XXXXXXXX")
git clone https://github.com/HPC-AI-Team/MatRIS.git "$run/upstream"
git -C "$run/upstream" checkout bd6307bd1d37dbf741ed586f44ae41a3a52ced19
export PYTHONPATH="$run/upstream${PYTHONPATH:+:$PYTHONPATH}"
export MATRIS_CKPT="$run/MatRIS_4M_MatPES_PBEv2.pth.tar"
curl -fL "https://github.com/HPC-AI-Team/MatRIS/releases/download/v1.0.0/MatRIS_4M_MatPES_PBEv2.pth.tar" -o "$MATRIS_CKPT"
echo "73b264015338db52ed26a299371803c068b4ae0ae9789036cb870e2b097b72be  $MATRIS_CKPT" | sha256sum -c -
```

The extension compiles on first use. The fusion path targets the 128-channel short-range model in FP32 with autocast, TF32 and activation checkpointing disabled. Keep autograd enabled for first-order geometry derivatives. Training and higher derivatives are unsupported.

```python
import os
import torch
from matris.model import MatRIS
from benchmark import build_graphs
from matris_fusion import enable_fusion
from matris_stream import disable_streaming

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
model = MatRIS.load(os.environ["MATRIS_CKPT"], device="cuda").eval().requires_grad_(False)
graphs = build_graphs(model, 5, "cuda")
enable_fusion(model, tile_size=65536, variant="optimized")
try:
    result = model(graphs, task="efs", mode="fast", tf32=False, activation_checkpoint=False)
finally:
    disable_streaming(model)
```

## Reproduce the measurements

Use the same shell as in setup. The optional profiler requires CUPTI.

```bash
python -m unittest -v check_matris_stream
python check_tile_kernels.py
python check_fusion.py --checkpoint "$MATRIS_CKPT" \
  --variants fused backward both optimized cached optimized_compile cached_compile gate gate_compile
python bench_compile.py --checkpoint "$MATRIS_CKPT" --variants optimized optimized_compile gate gate_compile \
  --output "$run/gate.json"
python summarize.py "$run/gate.json"
python bench_compile.py --checkpoint "$MATRIS_CKPT" --variants optimized_compile --sizes 4 5 \
  --gate-tiles 32768 49152 65536 98304 131072 --repeat 28 --output "$run/gate_tiles.json"
python summarize.py "$run/gate_tiles.json"
for variant in optimized gate; do
  ncu --replay-mode range --cache-control none --clock-control none \
    --metrics dram__bytes_read.sum,dram__bytes_write.sum --csv --page raw --print-units base \
    python profile_gate.py --checkpoint "$MATRIS_CKPT" --variant "$variant"
done
python bench_compile.py --checkpoint "$MATRIS_CKPT" --sizes 1 2 4 5 --tile 65536 \
  --warmup 4 --repeat 20 --phase-repeat 5 --output "$run/compile.json"
python summarize.py "$run/compile.json"
python bench_fusion.py --checkpoint "$MATRIS_CKPT" --sizes 1 2 4 5 --tile 65536 \
  --variants fast stream fused backward both optimized cached \
  --warmup 5 --repeat 24 --phase-repeat 9 --output "$run/fusion_full.json"
python summarize.py "$run/fusion_full.json"
python profile_fusion.py --checkpoint "$MATRIS_CKPT" --scale 5 --tile 65536 \
  --output "$run/kernel_counts.json"
python benchmark.py --checkpoint "$MATRIS_CKPT" --device cuda --mode fast --include-torch \
  --sizes 1 2 4 5 --tiles 2048 8192 32768 65536 --threads 1 --warmup 5 --repeat 24 \
  --output "$run/h100.json"
python summarize.py "$run/h100.json"
```

Each batch combines diamond Si and fcc Cu cubic supercells with lattice constants 5.43 and 3.61 Å, respectively. Each cell repeats equally along all axes. Gaussian displacements use a 0.015 Å standard deviation and seeds 0 and 1. All variants share prebuilt graphs. Upstream `fast` uses a compiled model core. In the seven-variant run all tiled variants use the eager dispatcher.

The benchmark interleaves synchronized wall-clock measurements after warmup. It includes batching, geometry and EFS evaluation and excludes neighbor construction, compilation, validation and transfers of results to the CPU. Peak memory is the maximum of PyTorch's `max_memory_allocated` over timed calls. Nine extra CUDA event samples measure the phases at the force/stress head boundary, so medians need not sum to full latency. Kernel counts come from one separately profiled call per variant.

All 672 timed calls in the seven-variant run passed componentwise comparisons to upstream `fast`. Maximum absolute differences were 9.54e-7 eV/atom, 1.103e-6 eV/Å and 5.01e-6 GPa, respectively. The relative tolerance was 1e-4 and the absolute tolerances were 1e-5, 5e-4 and 2e-3 in the same units.

Upstream resources from the HPC+AI Team include the [pinned MatRIS source](https://github.com/HPC-AI-Team/MatRIS/tree/bd6307bd1d37dbf741ed586f44ae41a3a52ced19), its [BSD 3-Clause license](https://github.com/HPC-AI-Team/MatRIS/blob/bd6307bd1d37dbf741ed586f44ae41a3a52ced19/LICENSE) and the [4M MatPES PBEv2 checkpoint](https://github.com/HPC-AI-Team/MatRIS/releases/download/v1.0.0/MatRIS_4M_MatPES_PBEv2.pth.tar).
