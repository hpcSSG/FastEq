"""Compare complete per-edge CWTP HVPs on a synthetic MACE-OFF23 large layout."""
import argparse
import gc
import json
import statistics
import time
from pathlib import Path

import torch
import cuequivariance as cue
import cuequivariance_torch as cuet
from fasteq.ops import uniform1d_jit as jit
from fasteq.ops.cwtp_hvp import prepare_cwtp_hvp


def layout():
    x = cue.Irreps("O3", "224x0e+224x1o+224x2e")
    y = cue.Irreps("O3", "0e+1o+2e+3o")
    poly = cue.descriptors.channelwise_tensor_product(
        x, y, [cue.O3(l, (-1) ** l) for l in range(4)]
    )
    op = cuet.SegmentedPolynomial(poly.polynomial, method="uniform_1d", math_dtype=torch.float32).m
    assert list(op.operations) == [0, 1, 2, 3] and list(op.buffer_num_segments) == [17, 9, 16, 71]
    ids = torch.tensor(op.path_indices, dtype=torch.int32).reshape(-1, 4)
    order = ids[:, 3].argsort(stable=True)
    i, j, k, v = ids[order].T.contiguous()
    return dict(
        i_list=i,
        j_list=j,
        k_list=k,
        v_list=v,
        coeff_list=torch.tensor(op.path_coefficients, dtype=torch.float32)[order],
        w_seg_num=17,
        x_seg_num=9,
        y_seg_num=16,
        out_seg_num=71,
        u_dim=224,
        size_list=[3808, 2016, 16, 15904],
    )


def run(n, meta, args):
    torch.manual_seed(n)
    e = (n * 10348 + 191) // 192
    src, dst = torch.randint(n, (2, e), dtype=torch.int32, device="cuda")
    values = [
        torch.randn(shape, device="cuda").mul_(0.25) for shape in ((e, 3808), (n, 2016), (e, 16))
    ]
    w, x, y = values = tuple(t.requires_grad_() for t in values)
    dirs = tuple(torch.randn_like(t) for t in values)
    f = jit.fast_uniform1d_jit(w, x, y, {1: src}, {0: dst}, meta)
    print("forward", n, f.shape, flush=True)

    def baseline():
        first = torch.autograd.grad(f, values, f, create_graph=True, retain_graph=True)
        return torch.autograd.grad(first, values, dirs, retain_graph=True)

    cases = {"autograd": baseline}
    native = prepare_cwtp_hvp(w, x, y, f, src, dst, meta, implementation="native_direct")
    cases["native_direct"] = lambda: native(*dirs)
    cuda = prepare_cwtp_hvp(w, x, y, f, src, dst, meta, implementation="cuda")
    cases["cuda_fused"] = lambda: cuda(*dirs)
    for block, warps in [(64, 2), (128, 4), (256, 8)]:

        plan = prepare_cwtp_hvp(w, x, y, f, src, dst, meta, block=block, warps=warps)
        cases[f"fused{block}"] = lambda fn=plan: fn(*dirs)

    reference = tuple(t.cpu() for t in baseline())
    errors = {}

    def validate(out):
        assert len(out) == len(reference) == 3
        peaks = []
        for actual, expected in zip(out, reference):
            assert actual.shape == expected.shape
            peak = 0.0
            for part, ref in zip(actual.split(1024), expected.split(1024)):
                host = part.cpu()
                torch.testing.assert_close(host, ref, rtol=3e-4, atol=3e-4)
                peak = max(peak, (host - ref).abs().max().item())
            peaks.append(peak)
        return peaks

    for key, fn in cases.items():
        if key != "autograd":
            errors[key] = validate(fn())
            print("verified", n, key, errors[key], flush=True)
    del reference
    samples = {k: [] for k in cases}
    for order in [list(cases), list(reversed(cases))] * 2:
        for k in order:
            fn = cases[k]
            for _ in range(2):
                fn()
            for _ in range(args.repeats):
                torch.cuda.synchronize()
                start = time.perf_counter()
                fn()
                torch.cuda.synchronize()
                samples[k].append((time.perf_counter() - start) * 1000)
    ms = {k: statistics.median(v) for k, v in samples.items()}
    print("result", n, ms, flush=True)
    return dict(
        atoms=n,
        edges=e,
        device=torch.cuda.get_device_name(),
        torch=torch.__version__,
        backend=jit._fasteq_codegen_backend(),
        ms=ms,
        errors=errors,
        samples=samples,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sizes", type=int, nargs="+", default=[256, 4096, 8192, 12288])
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--output", type=Path, default=Path("hvp.jsonl"))
    args = p.parse_args()
    if jit._fasteq_codegen_backend() != "native":
        p.error("Run with FASTEQ_CODEGEN_BACKEND=cuda")
    torch.set_num_threads(4)
    print(torch.cuda.get_device_name(), torch.__version__, jit.__file__, flush=True)
    meta = layout()
    print("paths", len(meta["i_list"]), flush=True)
    with args.output.open("w") as out:
        for n in args.sizes:
            gc.collect()
            torch.cuda.empty_cache()
            row = run(n, meta, args)
            out.write(json.dumps(row) + "\n")
            out.flush()


if __name__ == "__main__":
    main()
