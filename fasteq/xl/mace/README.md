# FastEq XL MACE

[Build the MP-0 medium Tile32 profile](mp0/README.md) before running the segmented EFS engine.
The engine uses the Horner spline renderer, 32-edge R1 reverse tiles and fused A1 GEMM.
The existing backend argument remains "horner". Tile32 is always enabled.

Run engine.py --help in the isolated XL environment for the service interface.
Use engine.load_model(model_path, "horner", cache_dir) with pathlib.Path arguments
and pass the returned calculator to engine.SegmentedMACE.
