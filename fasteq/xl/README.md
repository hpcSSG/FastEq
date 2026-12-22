# FastEq-XL inference

These experimental adapters use the FastEq LARS scheduler to order sparse
coupling paths. Each adapter generates CUDA kernels for its model's tensor
layout. Choose the adapter that matches the checkpoint and import it directly.

| Model | Entry point | Fused work |
| --- | --- | --- |
| [Prophet-OAME-MBD](prophet/README.md) | `fasteq.xl.prophet.install(model)` | Channelwise tensor product with dynamic edge weights and message aggregation on both cutoff branches |
| [NequIP-OAM-M 0.2](nequip/README.md) | `fasteq.xl.nequip.install(model)` | Cubic radial interpolation, channelwise tensor product and message aggregation |
| [Allegro-OAM-M 0.2](allegro/README.md) | `fasteq.xl.allegro.install(model)` | Dynamic environment weighting, center reduction, normalization and edge tensor product |

Each installer modifies an eager model in place. Prophet returns the number of
replaced convolutions. NequIP and Allegro return the model. Use a separate
environment for each model family because the tested dependencies differ.
The linked instructions cover model setup, graph layout and numerical checks.
The repository does not include the pretrained weights.

For a source checkout, run from the repository root with the model dependencies
and a CUDA-compatible CuPy installation available.

```sh
export FASTEQ_BACKEND=cpu
export CUDA_VISIBLE_DEVICES=0
```

This setting skips prebuilt extensions during FastEq import. CuPy compiles
the generated kernels with NVRTC and runs them on the current PyTorch CUDA
stream. The first call includes compilation. The benchmarks warm up before
timing, build the input graph outside the timed region and check first
derivatives against the reference model.

Use frozen FP32 weights on one NVIDIA GPU. Keep autograd enabled when
computing forces and stress. The kernels implement first derivatives only.
Training and higher-order derivatives are unsupported.
