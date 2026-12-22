# Allegro tensor track

This experimental adapter targets the frozen eager Allegro-OAM-M 0.2 model.
FastEq schedules the sparse Clebsch–Gordan contractions. CuPy compiles CUDA
kernels that build the weighted local environment and contract it with each
edge tensor. The scalar networks and readout stay in PyTorch. The reverse
kernel computes first derivatives for the tensor features, basis and dynamic
environment weights.

## Environment and weights

The tested configuration used Python 3.10, PyTorch 2.8.0+cu128, CUDA 12.8,
CuPy 13.6.0 (`cupy-cuda12x`), NequIP 0.16.1, `nequip-allegro` 0.8.0 and
e3nn 0.5.9 on an NVIDIA H100. The benchmark also uses NumPy, SciPy and
PyYAML. The optional cuEq comparison used cuEquivariance 0.8.0 with its
matching PyTorch and CUDA 12 extensions.

Download [Allegro-OAM-M-0.2.nequip.zip from Zenodo](https://zenodo.org/records/23472045)
and keep the archive intact. The benchmark loader checks its SHA-256 digest
before reading the version-specific tensor storage layout. Run the commands
from the FastEq repository root with the archive in the working directory,
or pass its location with `--package`.

```sh
export FASTEQ_BACKEND=cpu
export CUDA_VISIBLE_DEVICES=0
```

The backend setting skips prebuilt extensions during FastEq import.
CuPy still compiles and runs the kernels on the GPU.

## Install on a frozen model

```python
from nequip.utils.global_state import set_global_state
from fasteq.xl.allegro import install
from fasteq.xl.allegro.oam_medium import load

set_global_state()
model, type_names = load("Allegro-OAM-M-0.2.nequip.zip")
model = model.eval().requires_grad_(False).cuda()
install(model)
```

Installation patches one eager `Allegro_Module` in place. Install after
loading the weights and choosing the final CUDA device. Supply FP32 model
features, fixed normalization and a `[2, E]` integer edge index sorted by
the center atom in row zero. Apply the same permutation to every edge
field. The adapter reuses CSR offsets for unchanged edge tensors. Use a
new edge index when the graph changes. Keep autograd enabled for forces
and stress. Training, higher derivatives, compiled deployment and
multi-device execution are outside the tested scope.

## Benchmark

```sh
python -m fasteq.xl.allegro.benchmark --n 320 --backends eager xl --out allegro320.json
python -m fasteq.xl.allegro.benchmark --n 320 --backends eager cueq xl --out allegro320-cueq.json
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python -m fasteq.xl.allegro.benchmark --n 10000 --backends cueq xl --out allegro10000.json
```

The benchmark builds a fixed periodic SrTiO3 graph with a 6 Å cutoff.
The first backend supplies reference values for the remaining backends.
Each run checks energy, per-atom energy, forces and stress. Module timings
cover the five-layer Allegro block including the scalar networks, using
the same inputs and output gradient for all backends. The JSON contains
individual samples, medians, errors and peak PyTorch allocations. Use
`--model-only` to skip the module replay, or `--warmup 1 --repeat 1` for a
quick correctness check.
