# FastEq-XL inference

These experimental adapters use the FastEq LARS scheduler to order sparse
coupling paths. Each adapter generates CUDA kernels for its model's tensor
layout. Choose the adapter that matches the checkpoint and import it directly.

| Model | Entry point | Fused work |
| --- | --- | --- |
| [MACE-OFF23 / OMAT-0 medium](mace/README.md) | `fasteq.xl.mace.install_grouped(session, "off")` or `"omat"` | Symmetrix-XL R1 radial splines, channelwise tensor product and receiver aggregation |
| [SevenNet-0](sevennet/README.md) | `fasteq.xl.sevennet.install(calc)` | Five convolutions with radial tables, channelwise tensor products and receiver aggregation |
| [Prophet-OAME-MBD](prophet/README.md) | `fasteq.xl.prophet.install(model)` | Channelwise tensor product with dynamic edge weights and message aggregation on both cutoff branches |
| [NequIP-OAM-M 0.2](nequip/README.md) | `fasteq.xl.nequip.install(model)` | Cubic radial interpolation, channelwise tensor product and message aggregation |
| [Allegro-OAM-M 0.2](allegro/README.md) | `fasteq.xl.allegro.install(model)` | Dynamic environment weighting, center reduction, normalization and edge tensor product |

MACE replaces two stages of a prepared Symmetrix-XL session. Its optional
[EquiLinear adapter](mace/equilinear/README.md) also dispatches A0 and A1
matrix products. SevenNet takes a calculator. Prophet returns the number of
replaced convolutions. NequIP and Allegro return the model. Import only the
adapter you need. The model dependencies differ.
The linked instructions cover model setup, graph layout and numerical checks.
The repository does not include the pretrained weights.

For a source checkout, start in the repository root and install the dependencies
listed in the relevant model guide.

```sh
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export FASTEQ_BACKEND=cpu
export CUDA_VISIBLE_DEVICES=0
```

This setting skips prebuilt extensions during FastEq import. MACE uses
Symmetrix-XL for GPU compilation and execution. The other adapters use
CuPy and the current PyTorch CUDA stream. The benchmarks warm up before
timing, build the input graph outside the timed region and check first
derivatives against the reference model.

Use frozen FP32 weights on one NVIDIA GPU. Keep autograd enabled when
computing forces and stress. The kernels implement first derivatives only.
Training and higher-order derivatives are unsupported.
