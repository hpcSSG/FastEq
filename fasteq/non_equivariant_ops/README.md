# Non-equivariant operators

Standalone GPU experiments for invariant message passing in **CHGNet** and **MatRIS**. Both implementations compute energy, forces and stress (EFS) from frozen weights. They tile three-body messages, reuse projections across neighbors and fuse forward and backward operations. The force and stress calculations differentiate the energy once with respect to positions and strain.

| Model | Implementation and instructions | H100 results |
|---|---|---|
| CHGNet 0.3.0 | [Tiled atom and bond graphs, analytic input gradients](chgnet/README.md) | [80 configurations](chgnet/results/results.csv) |
| MatRIS 4M MatPES PBEv2 | [Segmented attention, CUDA reductions and tiled gradients](matris/README.md) | [Fusion and backward ablations](matris/results/fusion_full.csv) · [Block size sweep](matris/results/h100.csv) |

## Single H100 results

Each row measures a full EFS call on a batch of two perturbed periodic crystals, Si and Cu. Timings are synchronized wall-clock medians in FP32 with TF32 disabled. Peak memory is the maximum allocated by PyTorch. The timer includes batching and geometry and excludes neighbor construction, compilation and warmup. The models use different cutoffs and problem sizes. Compare rows within each model.

The baselines are **FastCHGNet 0.3.0** and **MatRIS 4M `fast`** with the same weights as their respective FastEq variants. Relative throughput is baseline latency divided by variant latency. Values below 1× indicate a slower call. Peak memory saved is the percentage reduction from the baseline. Both ratios use unrounded measurements.

| Model | Atoms | Implementation | Median (ms) | Peak (GiB) | Relative throughput | Peak memory saved |
|---|---:|---|---:|---:|---:|---:|
| CHGNet | 8,748 | FastCHGNet 0.3.0 | 59.92 | 8.460 | 1.00× | 0.0% |
| CHGNet | 8,748 | FastEq `stream` | 37.21 | 1.720 | 1.61× | 79.7% |
| CHGNet | 8,748 | FastEq `cached` | 29.90 | 4.798 | 2.00× | 43.3% |
| CHGNet | 8,748 | FastCHGNet `fast` (direct) | 29.06 | 1.612 | — | — |
| MatRIS | 1,500 | MatRIS 4M `fast` (`torch.compile`) | 99.52 | 15.509 | 1.00× | 0.0% |
| MatRIS | 1,500 | Initial tiled `stream` | 231.64 | 7.453 | 0.43× | 51.9% |
| MatRIS | 1,500 | FastEq `optimized` | 122.78 | 7.254 | 0.81× | 53.2% |
| MatRIS | 1,500 | FastEq `cached` | 104.42 | 13.205 | 0.95× | 14.9% |

**CHGNet.** Caching doubled throughput relative to the same-weight FastCHGNet implementation on the largest batch. Recomputing activations reduced peak allocation by 79.7%. FastCHGNet 0.3.0 was faster on the tested batches of up to 1,500 atoms. Its separate `fast` checkpoint predicts forces and stress directly with different weights. The [CHGNet report](chgnet/README.md) treats that comparison separately.

**MatRIS.** In the earlier comparison above, the fused implementation with recomputation saved 53.2% of peak memory at 1,500 atoms and ran 1.89× as fast as the initial tiled version. A [newer H100 test with cached activations and fused gradients](matris/README.md#performance-with-cached-activations) measured 90.59 ms for FastEq `scatter_grad` versus 101.49 ms for upstream `fast` on the same 1,500-atom batch. Both directions of attention probabilities are saved for backward.

In this table only upstream MatRIS compiles `forward_core`. A [separate H100 comparison](matris/README.md#optional-torchcompile-for-the-fused-core) measures FastEq `optimized` and `cached` with and without `torch.compile` against a fresh upstream baseline. Further experiments cover [fused gating](matris/README.md#fused-attention-and-gating) and the [CUTLASS projection](matris/README.md#optional-cutlass-angle-projection).

## Reproduction

Run each model from its own directory using the pinned dependencies in its README. These scripts run independently of the FastEq extension build. The repository includes benchmark inputs generated in code, correctness checks, per-call measurements, CSV summaries and GPU kernel counts. Download the upstream models separately as described in each guide. See [upstream notices](notices/).

To verify the archived tables and kernel totals from this directory, run the following command with Python 3.10 or newer. It uses the standard library and writes temporary outputs outside the result folders.

```bash
python verify_results.py
```

The public measurement files omit device UUIDs and process IDs. Each timing case records whether the benchmark was the only GPU client at the beginning and end of sampling. The measurements cover first-order inference on prebuilt graphs. Training, trajectory integration and structure relaxation are outside the benchmark.
