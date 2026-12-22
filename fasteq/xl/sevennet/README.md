# SevenNet-0 convolution adapter

The adapter replaces all five SevenNet-0 convolutions with generated CUDA
kernels. The first input uses 128 scalar channels. The following inputs
use 128 scalar, 64 vector and 32 rank-two channels. Each warp processes
32 channels of one input irrep. Forward accumulates by receiver. Backward
uses transposed CSR for node gradients and warp reductions followed by
atomic additions for distance and harmonic gradients. SevenNet computes
forces and stress from these gradients.

## Environment

Use the [SevenNet source revision tested here](https://github.com/MDIL-SNU/SevenNet/tree/d44db6a0a7c56321a4589adc470ea555b9e8739d)
with its radial table support and the 11 July 2024 SevenNet-0 checkpoint.
Tested with Python 3.10, PyTorch 2.8.0+cu128, CuPy 13.6, e3nn 0.5.8 and
CUDA 12.8 on H100. The optional comparison backends used cuEquivariance
0.8.0 and LunaEquivariance 0.3.0. A source checkout of FastEq works with
the environment settings in the [parent README](../README.md).

```python
from sevenn.calculator import SevenNetCalculator
from fasteq.xl.sevennet import install

calc = SevenNetCalculator(
    model="7net-0", device="cuda", radial_table=True, fused=False,
    cuda_graph=False, enable_cueq=False, enable_lunatp=False,
)
install(calc)
```

Use a frozen, serial e3nn model. The input graph must use receiver-first
indices sorted by receiver with zero-based node IDs. Keep all aligned edge
fields in this order. Caching uses edge tensor identity and PyTorch's
mutation version. Use a new edge tensor if changing topology outside
PyTorch. The kernels use FP32 features and 32-bit indices. The default
table uses 0.002 angstrom spacing. Distances and spherical harmonics
remain differentiable. No gradient is produced for the table parameters.

## Verification and timing

From the FastEq repository root, compare each layer to the standard e3nn
implementation with matching edge data and upstream gradients.

```sh
python -m fasteq.xl.sevennet.check --n 320 --mlp --limit 1e-5 --out check.json
python -m fasteq.xl.sevennet.benchmark --backend fasteq --matched --sizes 320 --reps 1 --iters 2 --out smoke
```

Run the following on an otherwise idle GPU with sufficient memory. Use
separate output directories for each choice of non-convolution modules.

```sh
for backend in cueq luna fasteq; do
    extra=""
    if [ "$backend" = cueq ]; then extra="--cueq-table"; fi
    python -m fasteq.xl.sevennet.benchmark --backend "$backend" $extra --matched --out common
    python -m fasteq.xl.sevennet.benchmark --backend "$backend" $extra --luna-rest --model-only --out luna-rest
done
```

The first run keeps the same e3nn layers outside each convolution. The
second uses Luna's geometry, linear and gate implementations. The
benchmark defaults to periodic, slightly perturbed SrTiO3 with 10000,
20000, 40000 and 60000 atoms. It excludes graph construction and JIT.
Layer times come from isolated CUDA-event replays. The synchronized model
time includes energy, forces, stress and output transfer. The first
convolution omits the frozen input gradient during timed replay.
`FE7_DUMP` optionally names a directory for generated CUDA source, and
`FE7_PACK=1` enables an experimental upstream-gradient layout conversion.
