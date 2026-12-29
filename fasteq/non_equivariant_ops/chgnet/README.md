# Tiled CHGNet inference

[stream_efs.py](stream_efs.py) computes energy, forces and stress (EFS) with frozen [CHGNet](https://github.com/CederGroupHub/chgnet) 0.3.0 weights. It differentiates energy with respect to positions and strain in one backward pass. The implementation targets the 64-channel model in FP32 on CUDA and supports first derivatives only.

Choose `stream` for lower peak memory or `cached` to save intermediate activations and reduce backward work. On the 8,748-atom H100 workload, `stream` used **79.7% less memory** than FastCHGNet with the same weights. `cached` delivered **2.00× throughput** with 43.3% less memory.

## H100 results

The four implementation columns report **median ms per EFS call / peak GiB**. Each batch contains two independent perturbed periodic crystals, diamond Si and fcc Cu. The tile size was 65,536 directed edges or angles. The benchmark checked that the official and FastCHGNet 0.3.0 state tensors matched exactly.

The last two columns show **relative throughput / peak memory saved** against FastCHGNet 0.3.0 at each size. Throughput is the baseline median divided by the variant median. A ratio below 1× means the variant is slower. Both comparisons use unrounded values.

| Atoms | Directed angles | Official CHGNet | FastCHGNet 0.3.0 | `stream` | `cached` | `stream` vs baseline | `cached` vs baseline |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 12 | 624 | 26.91 / 0.150 | 14.25 / 0.083 | 17.07 / 0.074 | 15.78 / 0.077 | 0.83× / 10.9% | 0.90× / 6.5% |
| 96 | 4,992 | 20.71 / 0.738 | 12.41 / 0.165 | 13.61 / 0.098 | 12.90 / 0.127 | 0.91× / 40.4% | 0.96× / 22.8% |
| 768 | 39,936 | 24.26 / 5.236 | 12.29 / 0.807 | 14.45 / 0.287 | 13.85 / 0.526 | 0.85× / 64.5% | 0.89× / 34.8% |
| 1,500 | 78,000 | 36.63 / 10.217 | 14.28 / 1.525 | 16.21 / 0.464 | 15.84 / 0.936 | 0.88× / 69.6% | 0.90× / 38.6% |
| 2,592 | 134,784 | 54.42 / 17.384 | 20.01 / 2.547 | 19.83 / 0.648 | 17.21 / 1.520 | 1.01× / 74.5% | 1.16× / 40.3% |
| 4,116 | 214,032 | 80.45 / 27.524 | 29.82 / 3.998 | 20.16 / 0.914 | 16.63 / 2.331 | 1.48× / 77.1% | 1.79× / 41.7% |
| 6,144 | 319,488 | 116.34 / 41.043 | 43.36 / 5.934 | 30.56 / 1.269 | 25.06 / 3.416 | 1.42× / 78.6% | 1.73× / 42.4% |
| 8,748 | 454,896 | 158.56 / 58.582 | 59.92 / 8.460 | 37.21 / 1.720 | 29.90 / 4.798 | 1.61× / 79.7% | 2.00× / 43.3% |

FastCHGNet 0.3.0 had the lowest latency among the conservative implementations at all tested sizes through 1,500 atoms. The crossover depends on graph density. With 131,072-row tiles, `cached` achieved 1.28× the throughput of FastCHGNet 0.3.0 on [4,096 Si atoms](results/Si.json) and 2.03× on [4,000 Cu atoms](results/Cu.json). These graphs had 49,152 and 528,000 directed angles respectively.

**Separate direct predictor.** The [FastCHGNet](https://github.com/HPC-AI-Team/FastCHGNet/tree/d89a5a2b0ef1044e9d5e320dfc06cd01c478fc85) `fast` checkpoint uses different weights and independent force and stress heads. It took 29.06 ms and 1.612 GiB at 8,748 atoms. Its forces can differ from the negative energy gradient. The `direct` rows check repeatability against its own output. Only the 0.3.0 paths use official CHGNet as the numerical reference.

## What the variants measure

- `official` uses the original CHGNet forward with separate derivative calls. `joint` combines both derivatives and disables higher-order graph construction.
- `triples` adds tiled Fourier projection, [BondConv and AngleUpdate](chg_ops.py). All contributions to a bond are reduced before angles consume the updated bonds. The last angle update has no downstream consumer and is skipped.
- `stream` also tiles [AtomConv](atom_ops.py). Shared atom and bond projections avoid repeating the first linear transform for every message. Triton kernels fuse indexing, gating, reductions and gradient accumulation. Backward recomputes local activations. Graph indices and layer states still grow with graph size.
- `cached` retains additional activations. [fast_adapter.py](fast_adapter.py) runs the upstream `fast03` and `direct` comparisons on the same graph tensors.

## Run inference

Run from this directory in a CUDA environment with PyTorch, Triton and `chgnet==0.4.2`. The model checkpoint version is 0.3.0. Keep autograd enabled for the energy derivatives.

```python
import torch
from chgnet.model.model import CHGNet
from pymatgen.core import Lattice, Structure
from stream_efs import stream_efs

torch.backends.cuda.matmul.allow_tf32 = False
model = CHGNet.load(model_name="0.3.0", use_device="cuda").eval().requires_grad_(False)
si = Structure.from_spacegroup("Fd-3m", Lattice.cubic(5.43), ["Si"], [[0, 0, 0]])
graphs = [model.graph_converter(si).to("cuda")]
out = stream_efs(model, graphs, variant="stream", tile=65536)
print(out["e"], out["f"], out["s"])  # eV/atom, eV/Å, GPa
```

## Reproduce the comparison

The recorded runs used Linux, Python 3.12.16, PyTorch 2.11.0+cu128, Triton 3.6.0 and one NVIDIA H100 80GB HBM3. Select an idle GPU with `CUDA_VISIBLE_DEVICES`. The scripts use `nvidia-smi` to check for competing processes. FastCHGNet's optional neighbor graph extension is unnecessary because all variants share prebuilt CHGNet graphs.

```bash
python -m pip install chgnet==0.4.2 ase pymatgen pyyaml
mkdir -p runs
git clone https://github.com/HPC-AI-Team/FastCHGNet.git runs/FastCHGNet
git -C runs/FastCHGNet checkout d89a5a2b0ef1044e9d5e320dfc06cd01c478fc85
export PYTHONPATH="$PWD/runs/FastCHGNet:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

python check_ops.py
python check_efs.py
python bench.py --sizes 1 2 4 5 8 --output runs/chgnet.json
python bench.py --sizes 6 7 9 --output runs/extra.json
for k in 131072 262144; do
    python bench.py --sizes 5 8 --tile "$k" --variants stream cached fast03 direct \
        --repeat 20 --phase-repeat 5 --output "runs/tile_$k.json"
done
python bench.py --elements Si --sizes 8 --tile 131072 --variants stream cached fast03 direct \
    --repeat 20 --phase-repeat 5 --output runs/Si.json
python bench.py --elements Cu --sizes 10 --tile 131072 --variants stream cached fast03 direct \
    --repeat 20 --phase-repeat 5 --output runs/Cu.json
python summarize.py runs/{chgnet,extra,tile_131072,tile_262144,Si,Cu}.json --output runs/results.csv
```

[bench.py](bench.py) interleaves variants after five warmups. Synchronized wall time includes batching, geometry and prediction. It excludes neighbor graph construction, compilation, validation and host transfers. The main runs use 21 repetitions per configuration. Tile and single-material runs use 20. CUDA event samples around energy pooling are collected separately. Peak memory uses PyTorch's maximum allocated bytes, including resident models and graphs. The [full CSV](results/results.csv) also gives the incremental allocation.

All 576 measured `stream` and `cached` calls passed componentwise checks against CHGNet with relative tolerance 1e-4 and absolute tolerances 1e-5 eV/atom, 5e-4 eV/Å and 2e-3 GPa. [check_ops.py](check_ops.py) checks input gradients. [check_efs.py](check_efs.py) covers shuffled angles, empty angle graphs, mixed batches and CPU/GPU agreement for the direct model.

Run `python summarize.py` to regenerate the published CSV from the included JSON. [profile_ops.py](profile_ops.py) uses CUPTI for independent [kernel counts](results/kernel_counts.json).

## Attribution

The benchmarks use [CHGNet by Deng et al.](https://doi.org/10.1038/s42256-023-00716-3) and [FastCHGNet by Zhou et al.](https://doi.org/10.1109/IPDPS64566.2025.00029). See the [CHGNet license](../notices/CHGNet.LICENSE) and [FastCHGNet license](../notices/FastCHGNet.LICENSE).
