# FastEq R1 for Symmetrix-XL

This adapter targets the standard staged FP32 renderer in Symmetrix-XL 0.3.0
on sm_90. It replaces the second interaction's R1 forward and reverse
kernels. It keeps XL's packed-edge ABI, uses radial spline tables and
generates the tensor-product schedule with FastEq's LARS schedulers.
By default XL retains its linear layers, symmetric contractions and readout.
The optional [EquiLinear adapter](equilinear/README.md) can also replace A0
and A1 forward and input-gradient calls. Load its bridge before loading XL.

With the repository on PYTHONPATH and a fresh prepared session on the
current device, use the following code.

```python
from fasteq.xl.mace import install_grouped

# pipeline is an XL Pipeline targeting sm_90 and float32.
session = pipeline.prepare(atoms, neighbor_backend="automatic")
install_grouped(session, "off")  # use "omat" for MACE-OMAT-0 medium
result = session.evaluate(atoms)
```

When using the generator directly from a source checkout without FastEq's
compiled extensions, set `FASTEQ_BACKEND=cpu` before importing FastEq to
skip importing those extensions. XL still executes the generated code on CUDA.
The adapter accepts the stock baseline forward and packed_edge reverse
sources for the supported two-layer, 128-channel models. It does not convert
other layouts. Install only once per fresh session.

On H100 the matched source pair selects the measured profile. OFF23 medium
uses warp-private receiver stages, stable spline ordering and joint cubic
value/derivative evaluation in reverse. OMAT-0 medium reorders full receiver
windows in forward and changes load caching and cubic evaluation in reverse.
These are FP32 optimizations. Summation order and rounding may change.
The specialized pass leaves other grouped source pairs unchanged. To reproduce
the preceding grouped version on a fresh session, pass `plan="both"` for OFF23
or `plan="reverse_only"` for OMAT-0.

To verify both directions against the profiled source digests, get the two
stock module.cu files next to the artifacts returned by session.artifact_info
for r1_forward and r1_reverse before installation, then run from the repo root.

```sh
FASTEQ_BACKEND=cpu PYTHONPATH=. python -m fasteq.xl.mace.check off /path/to/forward/module.cu /path/to/reverse/module.cu
```

Use `omat` with its own stock source pair for the second model. This checks
code generation and fallback behavior. GPU performance requires XL and
the matching model weights.

## MP-0 medium and segmented batches

Follow the [MP-0 build instructions](mp0/README.md) for the residual
whole-module backend and direct Horner renderer. The optional
[direct CUDA kernels](mp0/README.md#direct-cuda-inference) cover both
interactions, readout, forces and stress for the FP32 MP-0 medium profile.
Apply `mp-cuda.patch` after `mp-kokkos.patch` and rebuild XL. Set
`XL_MP_CUDA=0` to run the optimized Kokkos baseline in the same build.

For persistent inference
install `msgpack>=1.0.2` in the XL environment. Run
`python fasteq/xl/mace/engine.py --describe` to check the runtime identity.

On Linux, a client such as RelaxOS can pass a duplex
`multiprocessing.Pipe` endpoint via `pass_fds` to the script with
`--fd FD --model mp.json --backend horner --cache-dir DIR`. Choose
`native` for the XL R1 implementation on the same patched backend.
Use a private cache directory (mode 0700). The checksummed model cache
stores the parsed JSON, metadata and canonical fingerprint. Workers keep
their own CUDA contexts, native weights and calculators.

Protocol 1 uses one `send_bytes` message per record in native byte order.
Read the JSON handshake first. For each step send an int32 header
`[rebuild, atom_count, crystal_count]` and a float32 record containing
flattened positions followed by row-major cells. For a rebuild, send three
extra int32 records containing crystal sizes, atomic numbers and the directed
COO graph (all centers, all neighbors, then flattened periodic shift triples).
Use zero-based atom indices with contiguous crystals. The client must
rebuild when the topology changes or its neighbor skin expires. The response
contains float64 crystal energies, atomic forces and symmetric 3x3 crystal
stresses in that order. Send an empty header to stop the service.

Run `python -m unittest test_engine test_model_cache` from this directory
for the protocol and cache tests.
