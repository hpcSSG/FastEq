"""Measure indexed HIP CWTP backward and MACE energy + forces, with and without wave tuning.

Run with a trusted MACE-MP-0 medium checkpoint and the FastEq MACE adapter.
"""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import statistics
import time

from ase.build import bulk
from mace.calculators import MACECalculator
import torch
from fasteq.ops import uniform1d_jit as jit


def case(model, calc, sha, output, sym, kind, a, n, count):
    sync = torch.cuda.synchronize
    atoms = bulk(sym, kind, a=a, cubic=True).repeat((n, n, n))
    assert len(atoms) == count
    data = calc._atoms_to_batch(atoms).to_dict()
    data = {
        k: v.to(device="cuda", dtype=torch.float32 if v.is_floating_point() else v.dtype)
        if torch.is_tensor(v)
        else v
        for k, v in data.items()
    }
    edges = data["edge_index"].size(1)
    print("graph", sym, count, edges)
    original = jit._run_bwd
    recording = False
    spans = {}
    tags = {}
    select = jit._select_best_bwd_module

    def trace_select(**kw):
        best = select(**kw)
        tags[(flag, len(kw["candidates"]), kw["w"].size(1))] = best[0]
        return best

    def wrapped(**kw):
        if not recording:
            return original(**kw)
        pair = events[len(kw["i_list"])]
        pair[0].record()
        outputs = original(**kw)
        pair[1].record()
        spans[len(kw["i_list"])] = pair
        return outputs

    def run():
        d = dict(data)
        d["positions"] = data["positions"].detach()
        result = model(
            d, training=False, compute_force=True, compute_virials=False, compute_stress=False
        )
        return result["energy"].detach(), result["forces"].detach()

    events = {
        n: (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
        for n in (16, 86)
    }
    samples = {f: {k: [] for k in ("ef", "16", "86")} for f in ("0", "1")}
    previous = os.environ.get("FASTEQ_HIP_CWTP_BWD")
    try:
        jit._run_bwd = wrapped
        jit._select_best_bwd_module = trace_select
        for flag in ("0", "1"):
            os.environ["FASTEQ_HIP_CWTP_BWD"] = flag
            if flag == "0":
                base = run()
            else:
                actual = run()
        torch.testing.assert_close(actual, base, atol=5e-5, rtol=1e-4)
        diff = (base[1] - actual[1]).abs().max().item()
        print("tags", sym, tags)
        jit._select_best_bwd_module = select
        for recording in (False, True):
            for flag in ("0", "1", "1", "0"):
                os.environ["FASTEQ_HIP_CWTP_BWD"] = flag
                for _ in range(2):
                    run()
                for _ in range(5):
                    spans.clear()
                    sync()
                    start = time.perf_counter()
                    run()
                    sync()
                    if not recording:
                        samples[flag]["ef"].append(1000 * (time.perf_counter() - start))
                    else:
                        assert set(spans) == {16, 86}
                        for n, (begin, end) in spans.items():
                            samples[flag][str(n)].append(begin.elapsed_time(end))
        result = dict(
            sym=sym,
            edges=edges,
            atoms=count,
            sha=sha,
            diff=diff,
            selected={str(k): v for k, v in tags.items()},
            samples=samples,
            ms={
                flag: {k: statistics.median(v) for k, v in group.items()}
                for flag, group in samples.items()
            },
        )
        print("RESULT", sym, result["ms"], diff)
        print(json.dumps(result), file=output, flush=True)
    finally:
        if previous is None:
            os.environ.pop("FASTEQ_HIP_CWTP_BWD", None)
        else:
            os.environ["FASTEQ_HIP_CWTP_BWD"] = previous
        jit._run_bwd = original
        jit._select_best_bwd_module = select


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--output", type=Path, default=Path("hip-cwtp.jsonl"))
    args = parser.parse_args()
    if (
        not torch.version.hip
        or jit._runtime_warp_size() != 64
        or jit._fasteq_codegen_backend() != "native"
    ):
        parser.error("Requires the native HIP Wave64 backend")
    sha = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    torch.set_default_dtype(torch.float32)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    calc = MACECalculator(
        model_paths=str(args.checkpoint),
        device="cuda",
        default_dtype="float32",
        enable_cueq=True,
        compile_mode=None,
    )
    model = calc.models[0].eval().requires_grad_(False)
    with args.output.open("w") as output:
        for crystal in [
            ("MgO", "rocksalt", 4.212, 11, 10648),
            ("Si", "diamond", 5.431, 14, 21952),
            ("Al", "fcc", 4.05, 17, 19652),
        ]:
            case(model, calc, sha, output, *crystal)
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
