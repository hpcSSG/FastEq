# NequIP local interactions

The NequIP adapter replaces the local interaction blocks of a frozen
NequIP-OAM-M 0.2 model. For each block it tabulates the Bessel basis, cutoff,
normalization factor and radial MLP as a function of normalized distance.
Values and slopes at the knots are computed in FP64. CUDA kernels evaluate
the resulting FP32 cubic Hermite table and apply the weighted channelwise
tensor product. The forward pass aggregates by receiver. The backward pass
uses a second CSR index to accumulate node gradients by sender.

## Environment

The tested environment used Python 3.10, CUDA 12.8, PyTorch 2.8.0+cu128,
CuPy 13.6.0 (`cupy-cuda12x`), NequIP 0.19.2, e3nn 0.6.0, NumPy and SciPy.
The optional cuEq comparison used cuEquivariance 0.8.0 with matching
PyTorch and CUDA 12 extensions.

Download [NequIP-OAM-M-0.2.nequip.zip](https://zenodo.org/records/23472045)
and keep the archive intact. The benchmark checks its SHA-256 before
loading the packaged model. Run from the repository root with the archive
in the working directory or supply its path with `--package`.

```sh
export FASTEQ_BACKEND=cpu
export CUDA_VISIBLE_DEVICES=0
```

## Use with a frozen model

```python
from nequip.model import ModelFromPackage
from nequip.utils.global_state import set_global_state
from fasteq.xl.nequip import install

set_global_state(allow_tf32=False)
model = ModelFromPackage("NequIP-OAM-M-0.2.nequip.zip")["sole_model"]
model.cuda().eval().requires_grad_(False)
install(model, spacing=0.002)
```

The spacing is in the model's distance units (Å for OAM-M). The number of
intervals is rounded to cover the full cutoff. Rebuild from the original
model after changing weights. Keep autograd enabled for forces and stress.

Use a local graph with a common cutoff and integer `[2, E]` edge indices
sorted by receiver in row zero. Apply the same permutation to all edge
fields. The adapter caches the integer topology across blocks. Pass a new
edge index when changing the graph. Each weighted `uvu` path needs a
distinct output irrep and a multiplicity divisible by 32. The adapter
supports FP32 features and a single CUDA device. Domain decomposition
and ghost atoms are unsupported.

## Check the model and each convolution

```sh
python -m fasteq.xl.nequip.benchmark --warmup 1 --repeat 1 --output nequip320.json
python -m fasteq.xl.nequip.benchmark --cueq --reps 10 10 20 --output nequip10000.json
```

The default graph contains 320 atoms of periodic SrTiO3. The script checks
energy, forces and stress against the eager model. It also replays each
convolution with the same upstream gradient to compare the output and
derivatives with respect to features, spherical harmonics and normalized
lengths. Use `--model-only` to skip the per-layer replay. The `--cueq` option
selects the packaged cuEquivariance modifier for the reference.
