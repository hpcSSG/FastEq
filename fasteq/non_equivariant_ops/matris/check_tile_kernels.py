"""Exercise the six tile kernels directly against CPU FP64 PyTorch, without a checkpoint."""

import unittest

try:
    import torch
except ModuleNotFoundError as exc:
    if __name__ == '__main__':
        raise
    raise unittest.SkipTest('PyTorch is unavailable') from exc


D = 128
LENGTHS = (0, 1, 39, 40, 0, 41, 80, 2, 0)
B, N = len(LENGTHS), sum(LENGTHS)
TILES = [slice(i, i + 31) for i in range(0, N, 31)]


def cuda(x):
    return x.detach().to(device='cuda', dtype=torch.float32).contiguous()


def layout(index):
    counts = torch.bincount(index, minlength=B)
    ptr = torch.cat((counts.new_zeros(1), counts.cumsum(0)))
    return ptr.int().cuda(), index.argsort(stable=True).int().cuda()


def grouped_softmax(logits, index):
    result = torch.empty_like(logits)
    for group in index.unique():
        mask = index == group
        result[mask] = logits[mask].softmax(dim=0)
    return result


def check(name, actual, expected, atol=2e-5, rtol=2e-5):
    torch.testing.assert_close(actual.cpu().double(), expected, atol=atol, rtol=rtol,
                               msg=lambda detail: f'{name}: {detail}')


@unittest.skipUnless(torch.cuda.is_available(), 'CUDA is required')
class TileKernels(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from matris_fusion import _extension
        cls.ops = _extension()
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self):
        # Use exact FP32 sample values in the CPU double-precision reference.
        self.rng = torch.Generator().manual_seed(2026)
        groups = torch.arange(B).repeat_interleave(torch.tensor(LENGTHS))
        self.src = groups[torch.randperm(N, generator=self.rng)]
        self.dst = groups[torch.randperm(N, generator=self.rng)]
        self.assertTrue((self.src == self.dst).any())
        self.stream = torch.cuda.Stream()
        self.enterContext(torch.cuda.stream(self.stream))
        self.s, self.t = self.src.cuda(), self.dst.cuda()

    def rand(self, n=N):
        return torch.randn(n, D, generator=self.rng, dtype=torch.float32).double()

    def test_normalize_register_limit_and_large_logits(self):
        logits = self.rand().float()
        logits[:, ::4] += 10000
        logits[:, 1::4] -= 10000
        logits[:, 2::4] *= 1000
        logits[:, 3::4] = 42
        expected = grouped_softmax(logits.double(), self.src)
        ptr, order = layout(self.src)
        x = logits.cuda()
        self.ops.normalize_(x, ptr, order)
        check('softmax', x, expected, atol=2e-7, rtol=2e-6)

        # Replay must transform fresh data. A launch on the default stream
        # would be absent from the captured graph or fail during capture.
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=self.stream):
            self.ops.normalize_(x, ptr, order)
        x.copy_(-logits)
        graph.replay()
        check('captured softmax', x, grouped_softmax(-logits.double(), self.src),
              atol=2e-7, rtol=2e-6)

    def test_empty(self):
        rows = torch.empty(0, D, device='cuda')
        ids = self.s[:0]
        for groups in (0, B):
            self.ops.normalize_(rows, torch.zeros(groups + 1, dtype=torch.int32, device='cuda'),
                                ids.int())
        w, table = cuda(self.rand(1)), cuda(self.rand(B))
        initial = table.clone()
        self.ops.attention(ids, ids, rows, rows, rows, rows, w, table, table, rows)
        self.ops.attention_grad(ids, ids, rows, rows, rows, table, table, table, table,
                                rows, rows, rows, rows)
        self.ops.refine(ids, ids, table, rows, table, rows, w, None, None)
        self.ops.refine_grad(ids, ids, table, rows, table, rows, table)
        self.ops.scatter(ids, ids, None, rows.reshape(0, 3 * D), None, w, rows, table, None)
        torch.testing.assert_close(table, initial, atol=0, rtol=0)

    def test_attention_and_logit_gradients(self):
        v, ls, lt = (self.rand().requires_grad_() for _ in range(3))
        a, w = self.rand(), self.rand(1)
        so = v.new_zeros(B, D).index_add(0, self.src, grouped_softmax(ls, self.src) * v)
        to = v.new_zeros(B, D).index_add(0, self.dst, grouped_softmax(lt, self.dst) * v)
        dn, ds, dt = self.rand(), self.rand(B), self.rand(B)
        grads = torch.autograd.grad((so, to, v + a * w), (v, ls, lt), (ds, dt, dn))

        value, sa, ta, angles, scale = map(cuda, (v, ls, lt, a, w))
        self.ops.normalize_(sa, *layout(self.src))
        self.ops.normalize_(ta, *layout(self.dst))
        src_out, dst_out = (value.new_zeros(B, D) for _ in range(2))
        nxt, dv, dls, dlt = (torch.empty_like(value) for _ in range(4))
        for r in TILES:
            self.ops.attention(self.s[r], self.t[r], sa[r], ta[r], value[r], angles[r],
                               scale, src_out, dst_out, nxt[r])
        check('source reduction', src_out, so)
        check('target reduction', dst_out, to)
        check('attention residual', nxt, v + a * w)
        dso, dto, dnext = map(cuda, (ds, dt, dn))
        for r in TILES:
            self.ops.attention_grad(self.s[r], self.t[r], sa[r], ta[r], value[r], src_out,
                                    dst_out, dso, dto, dnext[r], dv[r], dls[r], dlt[r])
        for name, actual, ref in zip(('dv', 'dsource_logits', 'dtarget_logits'), (dv, dls, dlt), grads):
            check(name, actual, ref)

    def test_refine_and_envelope_gradients(self):
        msg, env = self.rand().requires_grad_(), self.rand(B).requires_grad_()
        a, w, update, dout = self.rand(), self.rand(1), self.rand(), self.rand(B)
        weighted = msg * env[self.src] * env[self.dst]
        ref = env.new_zeros(B, D).index_add(0, self.dst, weighted)
        dm, de = torch.autograd.grad(ref, (msg, env), dout)
        m, e, angles, scale, u, g = map(cuda, (msg, env, a, w, update, dout))
        for keep in (False, True):
            out = torch.zeros_like(e)
            nxt = torch.empty_like(m) if keep else None
            for r in TILES:
                self.ops.refine(self.s[r], self.t[r], e, m[r], out, angles[r], scale,
                                u[r] if keep else None, nxt[r] if keep else None)
            check(f'refine keep={keep}', out, ref)
            if keep:
                check('refine residual', nxt, update + a * w)
        dmsg, denv = torch.empty_like(m), torch.zeros_like(e)
        for r in TILES:
            self.ops.refine_grad(self.s[r], self.t[r], e, m[r], g, dmsg[r], denv)
        check('dmessage', dmsg, dm)
        check('denvelope', denv, de)

    def test_scatter_with_and_without_residual(self):
        centers = torch.randint(6, (N,), generator=self.rng)
        c = centers.cuda()
        for refine, keep in ((False, True), (True, True), (True, False)):
            a, b, h = (self.rand(n).requires_grad_() for n in (N, B, 7))
            parts = [a, h[centers]] if refine else [a]
            x = torch.cat([*parts, b[self.dst], b[self.src]], dim=1)
            dx = torch.cat([self.rand() for _ in range(len(parts) + 2)], dim=1)
            dn, w = self.rand(), self.rand(1)
            loss = (x * dx).sum()
            if keep:
                loss = loss + (a * w * dn).sum()
            grads = torch.autograd.grad(loss, (a, b, h) if refine else (a, b))
            packed, dnext, scale = map(cuda, (dx, dn, w))
            da, db = torch.empty_like(dnext), packed.new_zeros(B, D)
            dh = packed.new_zeros(7, D) if refine else None
            for r in TILES:
                self.ops.scatter(self.s[r], self.t[r], c[r] if refine else None, packed[r],
                                 dnext[r] if keep else None, scale, da[r], db, dh)
            for name, got, ref in zip(('da', 'db', 'dh'), (da, db, dh), grads):
                check(f'{name} refine={refine} keep={keep}', got, ref)


if __name__ == '__main__':
    if not torch.cuda.is_available():
        raise SystemExit('CUDA is required')
    unittest.main(verbosity=2)
