# Non-equivariant operators

Standalone GPU experiments for invariant message passing in **CHGNet** and **MatRIS**. Both implementations compute energy, forces and stress (EFS) from frozen weights. They tile three-body messages, reuse projections across neighbors and fuse forward and backward operations. The force and stress calculations differentiate the energy once with respect to positions and strain.

| Model | Implementation and instructions | H100 results |
|---|---|---|
| CHGNet 0.3.0 | [Tiled atom and bond graphs, analytic input gradients](chgnet/README.md) | [80 configurations](chgnet/results/results.csv) |
| MatRIS 4M MatPES PBEv2 | [Segmented attention, CUDA reductions and tiled gradients](matris/README.md) | [Fusion and backward ablations](matris/results/fusion_full.csv) · [Block size sweep](matris/results/h100.csv) |

## Single H100 results

Each row measures a full EFS call on a batch of two perturbed periodic crystals, Si and Cu. Timings are synchronized wall-clock medians in FP32 with TF32 disabled. Peak memory is the maximum allocated by PyTorch. The timer includes batching and geometry and excludes neighbor construction, compilation and warmup. The models use different cutoffs and problem sizes. Compare rows within each model.

| Model | Atoms | Implementation | Median (ms) | Peak (GiB) |
|---|---:|---|---:|---:|
| CHGNet | 8,748 | FastCHGNet 0.3.0, same weights | 59.92 | 8.460 |
| CHGNet | 8,748 | Tiled, recompute activations | 37.21 | 1.720 |
| CHGNet | 8,748 | Tiled, cache activations | 29.90 | 4.798 |
| MatRIS | 1,500 | Upstream compiled fast path | 99.52 | 15.509 |
| MatRIS | 1,500 | Initial tiled implementation | 231.64 | 7.453 |
| MatRIS | 1,500 | Fused, recompute activations | 122.78 | 7.254 |
| MatRIS | 1,500 | Fused, cache activations | 104.42 | 13.205 |

**CHGNet.** Caching doubled throughput relative to the same-weight FastCHGNet implementation on the largest batch. Recomputing activations reduced peak allocation by 79.7%. FastCHGNet 0.3.0 was faster on the tested batches of up to 1,500 atoms. Its separate `fast` checkpoint predicts forces and stress directly with different weights. The [CHGNet report](chgnet/README.md) treats that comparison separately.

**MatRIS.** The upstream fast path had the lowest latency at every tested size. The fused implementation with recomputation saved 53.2% of peak memory at 1,500 atoms and ran 1.89× as fast as the initial tiled version. Both optimized variants retain the two attention probability tensors for backward.

## Reproduction

Run each model from its own directory using the pinned dependencies in its README. These scripts run independently of the FastEq extension build. The repository includes benchmark inputs generated in code, correctness checks, per-call measurements, CSV summaries and GPU kernel counts. Download the upstream models separately as described in each guide. See [upstream notices](notices/).

To verify the archived tables and kernel totals from this directory, run the following command with Python 3.10 or newer. It uses the standard library and writes temporary outputs outside the result folders.

```bash
python verify_results.py
```

The public measurement files omit device UUIDs and process IDs. Each timing case records whether the benchmark was the only GPU client at the beginning and end of sampling. The measurements cover first-order inference on prebuilt graphs. Training, trajectory integration and structure relaxation are outside the benchmark.
