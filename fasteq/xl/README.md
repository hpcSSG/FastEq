# FastEq-XL inference adapters

This package uses FastEq's LARS path scheduling for two frozen FP32
inference workloads. Both adapters evaluate radial splines inside a
channelwise tensor product and aggregate messages by receiver. Their
tensor layouts and reverse passes differ.

| Adapter | Entry point | Scope |
| --- | --- | --- |
| [MACE](mace/README.md) | `fasteq.xl.mace.install_grouped(session, "off")` | Symmetrix-XL 0.3.0, standard sm_90 session, OFF23 or OMAT-0 medium R1 |
| [SevenNet](sevennet/README.md) | `fasteq.xl.sevennet.install(calc)` | SevenNet-0, five table-backed e3nn convolutions, single GPU |

`_schedule.py` builds forward and reverse plans using the existing
`fasteq.ops.auto_schedule` implementation. Import only the adapter needed.
The MACE generator does not import SevenNet or CuPy. The SevenNet adapter
does not require a Symmetrix-XL installation.

For source-only use, run from the FastEq repository root with PyTorch
installed and the adapter's dependencies available.

```sh
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export FASTEQ_BACKEND=cpu
```

The backend setting skips imports of prebuilt FastEq extensions. Runtime
compilation and GPU execution are handled by Symmetrix-XL or CuPy. The
adapters were checked on an NVIDIA H100. Force inference needs first
derivatives. The adapters do not implement training or double backward.
Neither adapter is installed into a model automatically.
