"""Benchmark optional EquiLinear stages of a frozen H100 MACE-XL session."""
import argparse
import gc
import json
import os
from pathlib import Path

from .. import install_grouped
from .adapter import BASE, MaceEquiLinear, load_bridge
from .geometry import CELLS, WATER, geometry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("off", "omat"))
    parser.add_argument("output", type=Path, help="New JSONL results file")
    parser.add_argument("sizes", type=int, nargs="*", help="Atom counts, default 10k to 60k")
    args = parser.parse_args()
    nm = args.model
    out = args.output.resolve()
    if out.exists():
        parser.error(f"Output already exists: {out}")
    if not __debug__:
        parser.error("Run with assertions enabled for numerical checks")
    if not os.getenv("CUDA_VISIBLE_DEVICES") or "," in os.environ["CUDA_VISIBLE_DEVICES"]:
        parser.error("Set CUDA_VISIBLE_DEVICES to one H100 index")
    sizes = args.sizes or (
        [10080, 20160, 40320, 60000] if nm == "off" else [10000, 20000, 40000, 60000]
    )
    cells = WATER if nm == "off" else CELLS
    if any(n not in cells for n in sizes):
        parser.error(f"Available {nm} atom counts: {sorted(cells)}")
    if not Path(nm + ".json").is_file():
        parser.error(f"Run from the directory containing {nm}.json")

    load_bridge()
    import typing

    if not hasattr(typing, "Self"):
        from typing_extensions import Self

        typing.Self = Self
    import torch
    import symmetrix
    from ase import Atoms
    from symmetrix.pipeline import Pipeline
    from .experiment import compare

    torch.cuda.set_device(0)
    symmetrix.load_backend()
    pipe = Pipeline(
        nm + ".json",
        target="sm_90",
        precision="float32",
        neighbor_skin=0.5,
        cache_root=Path(os.getenv("XL_CACHE", "inference/cache")).resolve(),
    )
    se = None
    try:
        for size in sizes:
            z, x, c = geometry(size, nm == "off")
            atoms = Atoms(numbers=z, positions=x, cell=c, pbc=True)
            if se is None:
                se = pipe.prepare(atoms, neighbor_backend="automatic")
                install_grouped(se, nm)
                print("XL ready", nm, flush=True)
            for i in range(3):
                se.evaluate(atoms)
            torch.cuda.synchronize()
            with MaceEquiLinear(se, atoms) as ctx:
                print(
                    nm,
                    size,
                    "bound",
                    [(r["phase"], r["rows"], r["alpha"]) for r in ctx.describe()],
                    flush=True,
                )
                ctx.evaluate(BASE, timing=True)
                torch.cuda.synchronize()
                print("baseline", ctx.metrics(True), flush=True)

                result = compare(ctx, nm)
                with out.open("a", encoding="utf-8") as f:
                    print(json.dumps(result), file=f)
    finally:
        if se is not None:
            se.close()
        pipe.close()
        gc.collect()
        if symmetrix.symmetrix._kokkos_live_object_count() == 0:
            symmetrix.symmetrix._finalize_kokkos()


if __name__ == "__main__":
    main()
