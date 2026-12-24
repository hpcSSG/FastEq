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
