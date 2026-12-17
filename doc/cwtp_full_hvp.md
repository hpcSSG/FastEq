# Full CWTP Hessian-vector product

For a saved forward `F = CWTP(w, x, y)` and the loss `L = 0.5 * sum(F**2)`,
the exact Hessian-vector product is

    T = J v
    M = sum_i F_i (Hessian(F_i) v)
    H_L v = M + J^T T

Here J is the Jacobian of F and v contains directions for all three inputs.
The forward output supplies the cotangent directly. The first VJP values
are unused, so the explicit plan skips computing them and building their
autograd graph. Both terms above are required.

```python
from fasteq.ops.cwtp_hvp import prepare_cwtp_hvp

plan = prepare_cwtp_hvp(w, x, y, output, src, dst, meta, implementation="triton")
hw, hx, hy = plan(a, b, d)
```

Use FP32 CUDA tensors with per-edge weights, node features gathered by
`src`, scalar-per-segment edge features and output scattered by `dst`.
See [the benchmark](../test/bench_cwtp_full_hvp.py) for metadata and shapes.
Keep inputs and metadata unchanged while reusing the plan. Rebuild it
after each new forward. The result is detached. For other objectives or
higher derivatives use the regular autograd interface.

* `native` reuses the CUDA JIT double backward for T and M, then runs
  backward for the correction and adds it to M.
* `triton` (default, 256 channels per tile and 8 warps) generates two kernels. The first shares the directional product
  `a*x + w*b` between T and M. The second accumulates the correction
  directly into M. It updates per-edge weight channels with a single
  writer and uses atomic additions for shared reductions.

## Reproduce

Use a CUDA build of PyTorch, Triton and cuequivariance / cuequivariance-torch
0.8.0. From the repository root run

```sh
PYTHONPATH=. FASTEQ_BACKEND=cpu FASTEQ_CODEGEN_BACKEND=cuda FASTEQ_JIT_TUNE_SIZES=256,4096,65536 \
  FASTEQ_JIT_TUNE_SAMPLES=2 python test/bench_cwtp_full_hvp.py --output hvp.jsonl
```

Here FASTEQ_BACKEND=cpu skips loading the package-level CUDA extension.
The benchmark explicitly creates CUDA tensors and uses CUDA JIT for the
reference and native cases.

The benchmark uses the MACE-OFF23 large interaction layout (215 paths,
224 channels) with synthetic random edges and inputs. It checks every
component against two FastEq CUDA autograd calls at rtol and atol 3e-4.
cuEquivariance supplies the descriptor. Each median uses 20 synchronized
wall-clock samples in alternating order with two warmups per group.
Forward, plan preparation, compilation and validation are excluded.
The JSONL includes individual times in ms and maximum absolute errors.

## H100 80 GB HBM3 results

Median milliseconds on a shared GPU with PyTorch 2.7.0+cu128 and Triton
3.3.0. GPU load varied during the run. Compare methods within a row.
The Triton columns use block size / warp count.

| Atoms | Edges | CUDA autograd | Native direct | 64 / 2 | 128 / 4 | 256 / 8 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 256 | 13798 | 6.68 | 6.17 | 4.10 | 4.22 | 3.56 |
| 4096 | 220758 | 132.08 | 122.23 | 77.61 | 80.12 | 67.82 |
| 8192 | 441515 | 270.40 | 250.50 | 157.70 | 161.93 | 136.53 |
| 12288 | 662272 | 410.68 | 380.13 | 195.97 | 205.67 | 211.45 |

The default Triton plan measured 1.88–1.98x versus CUDA autograd.
For the largest case, pass `block=64, warps=2` to reproduce the fastest
configuration (2.10x). Maximum absolute error across all three outputs
and all configurations was below 1.15e-5. These are operator timings.
They do not predict end-to-end model speedups.
