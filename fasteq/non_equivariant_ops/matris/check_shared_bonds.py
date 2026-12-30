"""VJP checks on a reordered graph with two images, a self bond and an isolated node."""
import os
import torch
import torch.nn.functional as F
from shared_bonds import load_shared, Project, Envelope, AverageResidual


def check():
    load_shared()
    torch.manual_seed(135)

    def ids(*v):
        return torch.tensor(v, device="cuda", dtype=torch.long)

    def rand(*dims):
        return torch.randn(*dims, device="cuda", requires_grad=True)

    def test(name, lhs, rhs, inputs):
        v = [torch.randn_like(x) for x in lhs]
        a = torch.autograd.grad(lhs, inputs, v)
        b = torch.autograd.grad(rhs, inputs, v)
        for x, y in zip((*lhs, *a), (*rhs, *b)):
            torch.testing.assert_close(x, y, rtol=3e-6, atol=2e-6)
        print(name, "OK", max(float((x - y).abs().max()) for x, y in zip(a, b)))

    dst = ids(1, 0, 3, 0, 0, 2, 1, 3)
    src = ids(0, 2, 3, 1, 1, 0, 0, 3)
    m = ids(0, 1, 2, 3, 0, 1, 3, 2)
    u = ids(4, 1, 7, 6)
    z = ids(0, 1, 2, 2, 0)
    sec = torch.ops.fasteq_matris_bonds.prepare(m, u)
    assert torch.equal(sec.long(), ids(0, 5, 2, 3))
    ptr = F.pad(torch.bincount(dst, minlength=5).cumsum(0), (1, 0)).int()
    graph = (m, u, dst, src, z, sec, ptr, dst.argsort().int())

    for static, scores in ((True, True), (False, True), (False, False)):
        x = rand(4, 512 if scores else 256)
        n = rand(3, 3, 256).detach() if static else rand(5, 512)
        directed = x[m]
        v = directed[:, :256]
        q = v + n[z[dst], z[src]] if static else (v + n[dst, :256]) + n[src, 256:]
        expected = F.silu(q).chunk(2, 1)
        if scores:
            expected += directed[:, 256:].chunk(2, 1)
        test(
            f"projection static={static} scores={scores}",
            Project.apply(x, n, *graph),
            expected,
            (x,) if static else (x, n),
        )

    x, w = rand(8, 128), rand(4, 128)
    pooled = torch.zeros(5, 128, device="cuda").index_add(0, dst, x * w[m])
    test("envelope", (Envelope.apply(x, w, *graph),), (pooled,), (x, w))
    scale = rand(1, 128).detach()
    ref = torch.zeros_like(w).index_add(0, m, 0.5 * x) + w * scale
    test("mean plus residual", (AverageResidual.apply(x, scale, w, *graph),), (ref,), (x, w))


def check_dispatchers(checkpoint):
    from matris.model import MatRIS
    from benchmark import build_graphs
    from compile_fusion import enable_compiled_fusion
    from matris_fusion import enable_fusion
    from matris_stream import disable_streaming

    model = MatRIS.load(checkpoint, device="cuda:0").eval().requires_grad_(False)
    graphs = [build_graphs(model, n, "cuda") for n in (1, 2)]
    original = model.forward_core
    names = list(model.state_dict())

    def evaluate(batch):
        out = model(batch, task="efs", mode="fast", tf32=False, activation_checkpoint=False)
        return [
            out["e"].detach(),
            torch.cat(list(out["f"])).detach(),
            torch.stack(list(out["s"])).detach(),
        ]

    def compare(x, y):
        for a, b, atol in zip(x, y, (2.0e-5, 1.0e-4, 5.0e-4)):
            torch.testing.assert_close(a, b, rtol=1.0e-4, atol=atol)
        return [float((a - b).abs().max()) for a, b in zip(x, y)]

    for compiled in (False, True):

        def install(shared):
            kwargs = dict(tile_size=393216, variant="scatter_grad", shared_bonds=shared)
            if compiled:
                enable_compiled_fusion(
                    model, compact=True, fold=True, prepack=True, derivative_cache=True, **kwargs
                )
            else:
                enable_fusion(model, **kwargs)

        install(False)
        ref = [evaluate(g) for g in graphs]
        disable_streaming(model)
        install(True)
        for batch, truth in zip(graphs, ref):
            print("compiled", compiled, "max E/F/S", compare(evaluate(batch), truth))
        # Force a repack, using only this disposable in-memory model.
        weight = model.atom_embedding.embedding.weight
        old = weight.detach().clone()
        weight.add_(0.01)
        updated = evaluate(graphs[0])
        disable_streaming(model)
        assert model.forward_core == original and list(model.state_dict()) == names
        install(False)
        compare(updated, evaluate(graphs[0]))
        disable_streaming(model)
        weight.copy_(old)


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    check()
    check_dispatchers(os.environ["MATRIS_CHECKPOINT"])
