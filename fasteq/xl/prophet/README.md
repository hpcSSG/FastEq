# Prophet dynamic tensor product convolution

Prophet builds edge weights from both endpoint environments and radial
features. This adapter keeps the original weight MLP and replaces the
weighted channelwise tensor product and message sum in each convolution.
FastEq schedules the coupling paths. The CUDA kernels accumulate by receiver
in the forward pass and by sender in the backward pass. They return gradients
for node features, spherical harmonics and edge weights so that Prophet can
differentiate through its MLP to compute forces and stress.

## Environment

Use the [tested Prophet revision](https://github.com/kairosmaterial/prophet/tree/62bc2769fa83214fd564c7df263ee254e73fc6e9)
and, for pretrained inference, download the official
[Prophet-OAME-MBD checkpoint](https://huggingface.co/kairosmaterial/prophet/blob/e22a79d16726484b7b635221cfe2b84a7bdf8a33/prophet-oame-mbd.pt).
The benchmark verifies the checkpoint SHA-256 before loading it. The
checkpoint is distributed separately.

The tested environment used PyTorch 2.8.0+cu128, CUDA 12.8, CuPy 13.6.0,
e3nn 0.6.0, ASE 3.29.0 and PyTorch Geometric 2.7.0 on an H100. Make the
upstream `prophet` package importable and run the examples from the FastEq
repository root. To use a FastEq source checkout without a compiled extension,
set `FASTEQ_BACKEND=cpu`. CuPy still compiles the generated kernels with NVRTC
and launches them on the current PyTorch CUDA stream.

## Inference

```python
from prophet.model import load_model
from fasteq.xl.prophet import install

model, config = load_model("prophet-oame-mbd.pt", use_kernel=False)
model.cuda().eval().requires_grad_(False)
count = install(model)
assert count == 20  # Two cutoff branches per layer in Prophet-OAME-MBD.
```

`install` modifies the model in place. Keep autograd enabled for forces and
stress. The adapter supports frozen FP32 models on one CUDA device and
first derivatives only. It expects weighted `uvu` paths with one spherical
harmonic copy per input irrep and a distinct output irrep per path. Graph
indices must be zero-based, and flattened tensor offsets must fit in signed
32-bit integers. The adapter sorts the edges for both graph directions on
each call. Dynamic edge weights and MLP activations still occupy GPU memory.

## Verification and timing

Run a three-layer model with random weights for a quick check. No checkpoint
is required.

```sh
export FASTEQ_BACKEND=cpu
python -m fasteq.xl.prophet.benchmark --size 2 2 2 --warmup 1 --iters 1 --reps 1 --out smoke.json
```

For the pretrained model, run the following command with the downloaded
checkpoint in the working directory.

```sh
python -m fasteq.xl.prophet.benchmark --checkpoint prophet-oame-mbd.pt --size 4 4 4 --warmup 5 --iters 4 --reps 3 --out prophet.json
```

The benchmark builds a perturbed periodic SrTiO3 graph and compares the
original e3nn model with the adapted model on that same graph. It checks
the first, middle and last convolutions on unsorted edges with an isolated
node, comparing outputs and all three input gradients. Synchronized timings
include energy, forces and stress. They exclude neighbor graph construction,
compilation and transfer of results to the host. The JSON report includes
the individual samples, median of round medians, PyTorch peak allocated
memory and errors against e3nn.
