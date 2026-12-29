# MatRIS 4M three-body inference

Use these standalone operators to reduce peak GPU memory when evaluating energy, forces and stress (EFS) with frozen MatRIS 4M weights. On the H100, upstream `fast` had the lowest latency at all four sizes tested. At 1,500 atoms, `optimized` saved **53.2%** of peak tensor memory at a **23.4%** latency cost relative to `fast`. With additional activation storage, `cached` saved **14.9%** of memory at a **4.9%** latency cost.

## H100 measurements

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
python check_fusion.py --checkpoint "$MATRIS_CKPT"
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

Each batch combines diamond Si and fcc Cu cubic supercells with lattice constants 5.43 and 3.61 Å, respectively. Each cell repeats equally along all axes. Gaussian displacements use a 0.015 Å standard deviation and seeds 0 and 1. All variants share prebuilt graphs. Upstream `fast` uses a compiled model core. Python schedules the tiled variants.

The benchmark interleaves synchronized wall-clock measurements after warmup. It includes batching, geometry and EFS evaluation and excludes neighbor construction, compilation, validation and transfers of results to the CPU. Peak memory is the maximum of PyTorch's `max_memory_allocated` over timed calls. Nine extra CUDA event samples measure the phases at the force/stress head boundary, so medians need not sum to full latency. Kernel counts come from one separately profiled call per variant.

All 672 timed calls in the seven-variant run passed componentwise comparisons to upstream `fast`. Maximum absolute differences were 9.54e-7 eV/atom, 1.103e-6 eV/Å and 5.01e-6 GPa, respectively. The relative tolerance was 1e-4 and the absolute tolerances were 1e-5, 5e-4 and 2e-3 in the same units.

Upstream resources from the HPC+AI Team include the [pinned MatRIS source](https://github.com/HPC-AI-Team/MatRIS/tree/bd6307bd1d37dbf741ed586f44ae41a3a52ced19), its [BSD 3-Clause license](https://github.com/HPC-AI-Team/MatRIS/blob/bd6307bd1d37dbf741ed586f44ae41a3a52ced19/LICENSE) and the [4M MatPES PBEv2 checkpoint](https://github.com/HPC-AI-Team/MatRIS/releases/download/v1.0.0/MatRIS_4M_MatPES_PBEv2.pth.tar).
