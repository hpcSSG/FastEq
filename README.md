# FastEq

**High-performance GPU operators for equivariant neural networks.**

FastEq accelerates the geometric and equivariant computations at the core of atomistic machine learning. It brings together optimized tensor products, spherical harmonics, rotations, linear maps, and fused neural network operations for energy prediction, force evaluation, and model training.

The project combines structure-aware kernel generation with Triton-based operator fusion. Its integration effort targets PyTorch workflows and interfaces used by e3nn and cuEquivariance, with cross-platform development.


## Highlights

- **Structure-aware tensor products.** Exploit Clebsch–Gordan selection rules, specialize nonzero computation paths, and reuse intermediate values across paths.
- **Fused GPU execution.** Combine compatible operations to reduce kernel launches and intermediate memory traffic, including activation and gating, graph softmax, and rotation-related data movement.
- **Second-order derivative operators for training.** Support forward, backward, and double-backward computation for selected operators, enabling model training with force-based losses.
- **Model integration.** Adapt core operators to the layouts and conventions used in equivariant message-passing networks and transformers.
- **[FastEq-XL inference](fasteq/xl/README.md).** Fuse tensor products and graph reductions for frozen MACE, SevenNet, Prophet, NequIP and Allegro models on CUDA.
- **Hardware-aware optimization.** Tune tiling, scheduling, accumulation, and register/shared-memory placement for each workload and backend.

## Operator Catalog

Model associations below follow the project operator inventory. Exact usage depends on the model variant and implementation. Operator names are descriptive catalog names and do not imply a stable Python import path.

| Category | Operator | Function | Relevant model families | Feature | 
| --- | --- | --- | --- | --- |
| Geometric encoding | `SphericalHarmonics` | Encode directions as spherical harmonic features. | Allegro, EquFlash, EquFlashV2, MACE, NequIP, SevenNet, TACE/TECE | Fused SphericalHarmonics |
| Rotations and representation transforms | `FusedSO3Rotation` | Apply SO(3) rotations using Wigner-D matrices, with fusion of compatible surrounding operations. | EquiformerV3, EquiformerV2 | Fused pattern: Gather + Merge + SO3_Rotate |
| Rotations and representation transforms | `FusedSO3Grid` | Transform between spherical harmonic coefficients and spherical grid signals. | EquiformerV3, EquiformerV2, eSEN | Fused pattern:  so3_grid.to_grid + activation + so3_grid.from_grid |
| Tensor products and higher-order coupling | `ChannelwiseTensorProduct` | Couple equivariant representations through channelwise Clebsch–Gordan tensor products. | EquFlash, MACE, NequIP, SevenNet, TACE/TECE | Register optimization and path scheduling by JIT |
| Tensor products and higher-order coupling | `FullyConnectedTensorProduct` | Mix channels across allowed irreducible-representation coupling paths. | MACE, NequIP, SevenNet | Fused Gather + BatchGEMM + CG sparse  |
| Tensor products and higher-order coupling | `SymmetricContraction` | Construct higher-order equivariant features through symmetric contractions. | MACE, TACE, TECE | Similar to ChannelwiseTensorProduct |
| Equivariant linear maps | `SO3Linear` | Apply channel mixing between matching irreducible representations. | EquFlash, MACE, NequIP, SevenNet, TACE/TECE, EquiformerV3, EquiformerV2, eSEN | Highly optimized fused TF32 GEMM and Triton FP32/FP64 fused GEMM | 
| Equivariant linear maps | `SO2Linear` | Apply SO(2)-equivariant channel mixing in local coordinate frames. | EquiformerV3, TACE/TECE | Triton FP32/FP64 fused GEMM  |
| Graph Softmax | [`FusedGraphSoftmax`](doc/graph_softmax.md), [`FusedGraphSoftmaxIndex`](doc/graph_softmax_index.md) | Normalize attention logits over graph neighborhoods, with optional soft capping and exponential rescaling or dropout. | EquiformerV3; TACE/TECE attention integration targets | CSR and raw-index fusion; Triton first-order backward |
| Graph attention | [`FusedAttenAlpha`](doc/attention_alpha.md) | Fuse normalization, activation, dropout, and weighted reduction in graph attention; Triton first-order backward | EquiformerV3; TACE/TECE attention integration targets | Fused Norm + Act + Dropout + Reduce |
| Equivariant Gate| [`FusedEquivariantGate`](doc/equivariant_gate.md) | Fuse scalar activations with broadcast gating of higher-order features. | EquFlash, SevenNet, NequIP; EquiformerV3 gate variants | Fused e3nn.nn.Gate |
| Equivariant normalization | [`FusedEquivariantLayerNorm`](doc/layernorm.md) | Normalize features while preserving the required SO(3) representation structure. | EquiformerV3, EquiformerV2 | Fused statistics and affine transformation; first-order backward |
| Equivariant dropout | [`FusedEquivariantDropout`](doc/equivariant_dropout.md) | Apply dropout with masks shared across components as required to preserve equivariance. | EquiformerV3 | Fused Dropout |

Graph softmax operates on attention weights; it supports equivariant attention but does not itself perform a representation rotation or tensor-product coupling.

GraphSoftmax keeps two explicit interfaces: the [CSR route](doc/graph_softmax.md)
can reuse topology and contiguous node order, while the
[raw-index route](doc/graph_softmax_index.md) avoids CSR construction and feature
sorting when topology changes. Both are validated on H100 and Hygon; choose
using the measured full-call cost for the intended graph distribution.

### Equivariant LayerNorm

CUDA/HIP FP32 normalization with first-order gradients for EquiformerV3 and
EquiformerV2 layers. See [Equivariant LayerNorm](doc/layernorm.md) for supported
layers, fused operations, usage, and validation coverage.

See the [EQv3 validation index](doc/eqv3_validation.md) for current-source
accuracy, performance, tested hardware, and remaining limits across five
operator families.

## How FastEq Optimizes Equivariant Computation

### Sparse path specialization

Clebsch–Gordan tensor products contain structured zeros imposed by selection rules. FastEq's tensor-product development builds on the FastTP approach: represent nonzero paths explicitly, specialize indices and coefficients at compilation time, and expose reuse across paths.

Scheduling balances reuse against register pressure and occupancy. Depending on the workload, implementations can use register storage, shared-memory staging, or separate kernels to manage live intermediate values.

### Operator fusion

Many equivariant layers combine small transformations with elementwise operations and irregular data movement. FastEq targets these sequences with fused implementations, including:

- Scalar activation and higher-order feature gating.
- Neighborhood softmax and compatible attention-weight transformations.
- Node-feature gathering, source/target merging, radial weighting, and rotation where layouts permit.
- Spherical-grid transforms and compatible nonlinear operations.

Fusion is selected by measurement: its benefit depends on tensor shape, memory layout, reuse, and the efficiency of the unfused baseline.

### Second-order derivative operators for training

FastEq supports the second-order derivatives required during training through specialized backward and double-backward implementations for selected operators. These implementations enable gradients to propagate through force predictions when optimizing energy-and-force losses. Gradient computation can be restricted to inputs that require it, avoiding unnecessary work and temporary storage.

For atomistic models, energy inference, force inference, and force training have different differentiation requirements. Verify the complete operator path before using an inference-oriented implementation for training. Force evaluation requires coordinate gradients even when model parameters are not being optimized.

## Backends

FastEq combines Triton-based kernels with generated tensor-product implementations. Backend development includes CUDA/HIP paths and adaptation toward domestic AI accelerators through FlagOS. Support is operator-specific; cross-platform execution and performance must be validated on the target hardware.

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/malixian/FastEq.git
git clone -b fasteq https://github.com/malixian/cuEquivariance_torch.git
```


### 2. Create an isolated environment

Using Conda:

```bash
conda create -n fasteq python=3.10 -y
conda activate fasteq
```

Install the Python dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Build FastEq

For an NVIDIA H100 (`sm_90a`):

```bash
TORCH_CUDA_ARCH_LIST="9.0a" \
pip install -e . --no-build-isolation
```

For another NVIDIA GPU, replace `9.0a` with the compute capability of the
target device.

To perform a non-editable installation:

```bash
TORCH_CUDA_ARCH_LIST="9.0a" \
pip install . --no-build-isolation
```

Do not run both editable and non-editable installation commands in the same
environment unless intentionally reinstalling the package.

### 4. Install the patched cuEquivariance interface

Install the required cuEquivariance packages:

```bash
pip install \
  cuequivariance==0.8.0 \
  cuequivariance-torch==0.8.0 \
```

Install the patched Python interface:

```bash
cd 3rdparty/cuequivariance_torch/cuequivariance_torch
pip install hatchling twine editables
pip install -e . --no-build-isolation
cd ../../..
```

### 5. Testing


Run the MACE batch benchmark with the `medium` model in FP32 precision.

```bash
cd test
```

#### CUDA Code Generation Backend

```bash
python3 mace_batch.py medium float32
```

#### Triton Code Generation Backend

```bash
FASTEQ_CODEGEN_BACKEND=triton python3 mace_batch.py medium float32
```


## CHGNet and MatRIS performance on one H100

The [tiled operators](fasteq/non_equivariant_ops/README.md) compute energy, forces and stress on prebuilt Si and Cu graphs in FP32. Each pair gives **median latency (ms) / peak GPU memory (GiB)**. Relative throughput is baseline latency divided by FastEq latency. We report ratios and memory savings only for models with identical weights.

| Baseline | Atoms | Baseline ms / GiB | FastEq variant | FastEq ms / GiB | Throughput | Peak memory saved |
|---|---:|---:|---|---:|---:|---:|
| [FastCHGNet 0.3.0](fasteq/non_equivariant_ops/chgnet/README.md) | 8,748 | 59.92 / 8.460 | Recompute | 37.21 / 1.720 | 1.61× | 79.7% |
| FastCHGNet 0.3.0 | 8,748 | 59.92 / 8.460 | Cache | 29.90 / 4.798 | 2.00× | 43.3% |
| FastCHGNet `fast` (direct) | 8,748 | 29.06 / 1.612 | Cache | 29.90 / 4.798 | — | — |
| [MatRIS 4M `fast`](fasteq/non_equivariant_ops/matris/README.md) | 1,500 | 99.52 / 15.509 | Recompute | 122.78 / 7.254 | 0.81× | 53.2% |
| MatRIS 4M `fast` | 1,500 | 99.52 / 15.509 | Cache | 104.42 / 13.205 | 0.95× | 14.9% |

FastCHGNet 0.3.0 was faster on the tested batches up to 1,500 atoms. MatRIS `fast` had the lowest latency at every tested size. The separate FastCHGNet `fast` checkpoint uses different weights and predicts forces and stress directly. Its [results are listed separately](fasteq/non_equivariant_ops/chgnet/README.md#h100-results).

# FastEq Performance on a Hygon DCU

## Significant Single-Accelerator Speedup with Performance Comparable to an A800 with CuEq

In single-accelerator benchmarks using FP64 precision over 100 steps, FastEq achieved speedups of approximately **16.2×**, **16.5×**, and **13.4×** for aluminum, silicon, and magnesium oxide systems, respectively, compared with runs without FastEq.

Compared with an NVIDIA A800 using CuEq, the domestic heterogeneous accelerator running FastEq delivered relative performance of approximately **1.47×**, **0.84×**, and **0.89×** for the three systems. These results demonstrate that FastEq provides substantial acceleration. Through joint optimization of domestic hardware and the operator library, the solution achieves application performance broadly comparable to the NVIDIA A800 and CuEq software ecosystem.

![FastEq single-accelerator speedup and cross-platform performance comparison](pics/dcu/single_accelerator_performance.png)

*Figure 1. FastEq single-accelerator speedup and performance comparison between the domestic heterogeneous accelerator and the A800-based solution.*

## Compute and Interconnect Scaling for High-Accuracy Simulations with Over 100,000 Atoms

Multi-accelerator tests demonstrate how the compute capability of each domestic heterogeneous accelerator and efficient inter-accelerator communication work together to support large-scale simulations. In the weak-scaling tests, increasing the accelerator count from 1 to 8 expanded the aluminum, silicon, and magnesium oxide systems to approximately **187,000**, **111,000**, and **97,000 atoms**, respectively. The corresponding eight-accelerator weak-scaling efficiencies were **88.4%**, **91.7%**, and **96.8%**.

In the strong-scaling tests, increasing the accelerator count from 4 to 8 improved the simulation speed of the three fixed-size systems by approximately **1.55–1.61×**, corresponding to parallel efficiencies of approximately **77.4%–80.7%**. On eight accelerators, the aluminum system containing 108,000 atoms and the silicon system containing approximately 157,000 atoms achieved **0.194 ns/day** and **0.165 ns/day**, respectively.

These results show that the compute and interconnect capabilities of the domestic heterogeneous accelerator platform can support high-accuracy molecular dynamics simulations involving more than 100,000 atoms on a single server, with simulation speeds on the order of **0.1–0.2 ns/day**.

![Weak- and strong-scaling performance on domestic heterogeneous accelerators](pics/dcu/multi_accelerator_scaling.png)

*Figure 2. Weak-scaling throughput and strong-scaling simulation speed on domestic heterogeneous accelerators.*
