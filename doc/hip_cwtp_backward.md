# HIP CWTP first backward

The native Uniform1D scheduler can compile an extra FP32 candidate,
`wave_edge`, alongside the existing LARS kernels. It uses the path
columns and requested input gradients. It has no model, species, path
count or graph-size dispatch table.

One wave owns all channels of one edge. For a path (i,j,k,v,c) with
source s and destination r, the generated code groups paths sharing
(i,j,k) and computes

    q = sum_v c * grad_out[r,v]
    dw[e,i] += q * y[e,k] * x[s,j]
    dx[s,j] += q * y[e,k] * w[e,i]
    dy[e,k] += sum_channels(q * w[e,i] * x[s,j])

The channel loop is unrolled in 64-lane tiles. The wave reduces each
scalar dy with shuffles and one lane writes the final value. Each dw
channel has a single writer. Both buffers are fully initialized,
including holes in sparse layouts. When dx is needed, paths accumulate
in registers before one atomic add per touched source segment per edge
and channel. Otherwise the generator omits dx allocation and updates.
Offsets use 64-bit arithmetic.

## Dispatch

* Requires native HIP, Wave64, FP32, indexed X, scattered output,
  per-edge W and scalar Y, and requests for both dw and dy.
* Eligibility is conservative. One to four whole waves of channels are
  supported per edge. The combined W/X/Y segment count is capped at 48,
  output segments at 128, and paths times channel tiles at 256 to limit
  unrolled code and register pressure.
* With JIT candidates and backward tuning enabled, the existing size
  policy benchmarks old and new candidates. The winner is cached under
  a separate key. Compilation and tuning add cold-start cost.
* Set `FASTEQ_HIP_CWTP_BWD=0` to disable the candidate. Shared weights,
  channel tails, other gradient masks, FP64, CUDA, Triton and double
  backward keep their existing routes.

## Reproduction

Use the FastEq MACE adapter with a trusted MACE-MP-0 medium checkpoint
compatible with the installed e3nn version. Run from the repository root.

```sh
FASTEQ_BACKEND=hip FASTEQ_CODEGEN_BACKEND=native PYTHONPATH=. \
  python test/bench_hip_cwtp_backward.py /path/to/mp.model --output hip-cwtp.jsonl
```

This benchmark requires the two indexed 128-channel CWTP layers in the
medium model. It toggles the candidate off and on in the same process.
It measures energy and forces with synchronized wall time and individual
backward calls with GPU events in a separate pass. Each median uses
10 iterations in alternating order after warmup. Graph construction,
initial compilation and tuning are excluded. Check the selected tags
because the scheduler can retain a generic implementation.

## SCNet BW results

MACE 0.3.16, FP32, HIP 6.3.26093, PyTorch 2.7.1. The same adapter,
forward path, and graph were used for both runs. The only toggle was
`FASTEQ_HIP_CWTP_BWD` on the FastEq backward implementation. Each cell
shows median milliseconds with the candidate disabled / enabled.

| System | Atoms | Edges | 16 paths | 86 paths | Energy + forces |
| --- | ---: | ---: | ---: | ---: | ---: |
| FCC Al | 19652 | 1061208 | 10.865 / 6.096 | 30.610 / 14.870 | 201.256 / 180.515 |
| Diamond Si | 21952 | 1009792 | 10.338 / 5.660 | 29.099 / 14.105 | 203.488 / 183.757 |
| Rock salt MgO | 10648 | 979616 | 10.063 / 5.317 | 28.138 / 13.574 | 162.685 / 143.327 |

Both layers selected `wave_edge_w1`. The maximum absolute change in force
components was 1.87e-6 eV/angstrom. Ideal crystals have small forces.
Additional tests use random inputs and upstream gradients, duplicated
indices, missing segments and repeated paths at 64, 128, 192 and 256
channels. These tests cover both gradient masks across the suite.
