# Optional EquiLinear adapter for MACE-XL

Use this adapter with [the R1 installer](../README.md) on a single H100,
Linux, CUDA 12 and Symmetrix-XL 0.3.0. The supported models are frozen
OFF23 medium and OMAT-0 medium in standard FP32 staged sessions. H1 stays
in XL. The adapter does not support tiled execution, training or double
backward.

## Build

Build the CUDA backends using the [FastEq installation instructions](../../../../README.md).
The bridge needs the matching ABI 2 libraries `libfasteq_eqlinear_fp32.so`
and `libfasteq_eqlinear_tf32.so` in `fasteq/cuda`. Set `EQLINEAR_LIB_DIR`
if the libraries are elsewhere. From the repository root run

```sh
export CUDA_HOME=/usr/local/cuda-12.8
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES=0
export FASTEQ_BACKEND=cpu
bash fasteq/xl/mace/equilinear/build_bridge.sh
```

The script builds `bridge.so` next to the adapter. Set `FASTEQ_XL_BRIDGE`
to a writable absolute output file before building and keep that variable
set during inference to use a different location. The CPU import setting
skips the normal PyTorch extension import. The adapter loads the two
CUDA libraries directly.

## Inference

Start a fresh Python process. Call `load_bridge()` before importing
Symmetrix or loading its CUDA backend. This exposes a process-local
cuBLAS SGEMM wrapper. It forwards calls to cuBLAS outside the bound
thread's evaluation. Use one session and one inference thread per process.

```python
from fasteq.xl.mace import install_grouped
from fasteq.xl.mace.equilinear import A1_DX, MaceEquiLinear, load_bridge

load_bridge()
from symmetrix.pipeline import Pipeline

# atoms is an ASE Atoms object for the exported checkpoint.
pipeline = Pipeline("off.json", target="sm_90", precision="float32")
session = pipeline.prepare(atoms, neighbor_backend="automatic")
try:
    install_grouped(session, "off")
    session.evaluate(atoms)
    with MaceEquiLinear(session, atoms) as linear:
        result = linear.evaluate(A1_DX)
        print(linear.metrics()["hits"])
finally:
    session.close()
    pipeline.close()
```

Binding runs a reference evaluation to validate the call sequence and
matrix sizes. Rebind if the session, weights, CUDA stream, device, graph
size or species counts change. A route selects A0 forward, A1 forward,
A1 input gradient and A0 input gradient in that order. Zero keeps the XL
implementation. `A1_DX` selects TF32×3 only for the A1 input gradient.
`BASE` keeps all four stages in XL. Check the accuracy of forces, energies
and stress on your own inputs before adopting mixed precision.

## Validation and calibration

Run from the folder containing the exported `off.json` or `omat.json`.
The benchmark uses ASE, NumPy, SciPy, PyTorch and the XL environment.

```sh
python -m fasteq.xl.mace.equilinear.benchmark off off-results.jsonl 10080
python -m fasteq.xl.mace.equilinear.benchmark omat omat-results.jsonl 10000
```

Omit the atom count to run all four benchmark sizes up to 60,000 atoms.
Sizes up to 10,100 atoms compare each selected operation against cuBLAS
on the same input. The benchmark records per-stage CUDA events, synchronized
whole-model latencies and errors relative to XL with the same R1 kernels.
Use `REPS` for the number of model measurements and `CONFIRM=0` to
include alternative wide-input mappings in the initial sweep.

`measured_route("off", 10080)` and the other entries in
[profiles.py](profiles.py) reproduce the measured H100 choices for the
specific periodic water and SrTiO₃ graphs in [geometry.py](geometry.py).
The lookup checks only model name and atom count. Recalibrate for other
compositions. The multi-path A1 forward backend may copy activations
internally even when the adapter can pass the original input directly.
