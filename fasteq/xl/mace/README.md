# FastEq XL MACE

The [MP-0 CUDA operators](../../turbo/mace/README.md) live in
`fasteq/turbo/mace`. This directory provides the XL build, model cache
and inference entry points.

[Build the MP-0 medium Tile32 profile](mp0/README.md) before running the segmented EFS engine.
The `horner` backend selects [two CUDA specializations](mp0/README.md#shared-cuda-template)
for supported frozen models. R0 packs exactly zero spline columns out of
the active table. R1 skips exactly zero projection blocks. Both reverse
kernels use one warp per atom, 32-edge tiles and four FP32 channels per
vector. Rebuild the native backend and prepare a fresh Python overlay
together. Set `XL_R0_PACK=0` and `XL_R1_WARP=0` before loading the model
to compare with the previous Tile32 implementation, keeping R1 pruning.

Run engine.py --help in the isolated XL environment for the service interface.
Use engine.load_model(model_path, "horner", cache_dir) with pathlib.Path arguments
and pass the returned calculator to engine.SegmentedMACE.
