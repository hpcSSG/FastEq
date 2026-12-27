"""CUDA/Triton exact radial inference for MACE-MP-0 medium."""
import torch
import triton
import triton.language as T
from triton.language.extra.cuda import libdevice

if __package__:
    from .exact_radial import ExactRadial
else:
    from exact_radial import ExactRadial


@triton.jit
def _bessel(r, w, output, n, pref: T.constexpr, B: T.constexpr):
    idx = T.program_id(0) * B + T.arange(0, B)
    rad = T.minimum(T.maximum(T.load(r + idx, idx < n, 0.0).to(T.float64), 0.0), 6.0)
    x = rad / 6.0
    x2 = x * x
    t = 1.0 - x
    cut = t * t * t * (1.0 + 3.0 * x + x2 * (6.0 + 10.0 * x + 15.0 * x2))
    dcut = -17.5 * x2 * x2 * t * t
    safe = 1.0 / T.maximum(rad, 1e-6)
    # Fixed ten basis functions; produce both value and JVP in one launch.
    for j in T.static_range(10):
        omega = T.load(w + j)
        theta = rad * omega
        y = libdevice.sin(theta) * safe
        dy = (omega * libdevice.cos(theta) - y) * safe
        y = T.where(rad < 1.0e-6, omega * (1.0 - theta * theta / 6.0), y)
        dy = T.where(rad < 1.0e-6, -rad * omega * omega * omega / 3.0, dy)
        off = idx * 10 + j
        T.store(output + off, pref * cut * y, idx < n)
        T.store(output + n * 10 + off, pref * (dcut * y + cut * dy), idx < n)


@triton.jit
def _act(z, n, scale: T.constexpr, B: T.constexpr):
    ix = T.program_id(0) * B + T.arange(0, B)
    v = T.load(z + ix, ix < n, 0.0)
    d = T.load(z + n + ix, ix < n, 0.0)
    sig = 1.0 / (1.0 + libdevice.exp(-v))
    T.store(z + n + ix, scale * d * sig * (1.0 + v * (1.0 - sig)), ix < n)
    T.store(z + ix, v * sig * scale, ix < n)


@triton.jit
def _grouped(z, weight, y, ids, counts, base, beg, kind, E, BM: T.constexpr, BN: T.constexpr):
    block = T.program_id(0)
    typ = T.load(kind + block)
    if typ < 89:
        # Only the radial input is gathered. Write to the original edge
        # order for both the primal and its derivative.
        start = T.load(beg + typ)
        offset = (block - start) * BM
        ix = offset + T.arange(0, BM)
        n = T.load(counts + typ)
        rows = T.load(ids + T.load(base + typ) + ix, ix < n, 0).to(T.int32)
        col = T.program_id(1) * BN + T.arange(0, BN)
        chan = T.program_id(2)
        acc = T.full((BM, BN), 0, T.float32)
        for k in T.static_range(0, 64, 16):
            kk = k + T.arange(0, 16)
            a = T.load(z + (rows[:, None] + chan * E) * 64 + kk[None, :])
            w = T.load(weight + typ * 32768 + kk[:, None] * 512 + col[None, :])
            acc = T.dot(a, w, acc, input_precision="ieee")
        T.store(
            y + (rows[:, None].to(T.int64) + chan * E) * 512 + col[None, :],
            acc,
            (ix < n)[:, None],
        )


class TritonRadial(ExactRadial):
    """FP32 evaluator with a species-dependent projection for R0.

    With group=True the last radial projection, H0 and A0 are folded once:
      W[s,k,l,o] = sum_c W_last[k,l,c] * H0[s,c] * A0[l,c,o].
    This is an algebraic rewrite, so small FP differences are expected.
    Set group=False to keep the separate H0 and A0 operations.
    """

    def __init__(self, *args, group=True, **kwargs):
        super().__init__(*args, **kwargs)
        if (self.dtype != torch.float32 or len(self.atomic_numbers) != 89
                or self.w.numel() != 10 or not self.w.is_cuda):
            raise ValueError("TritonRadial requires the FP32 CUDA MP-0 medium profile")
        self.group = group
        if group:
            w = self.mlps[0][0][-1].double().view(1, 64, 4, 128)
            self.w0 = (
                torch.einsum(
                    "sikc,kco->siko", w * self.h0.double()[:, None, None, :], self.a0.double()
                )
                .float()
                .contiguous()
            )

    def _basis(self, distance):
        n = distance.numel()
        out = torch.empty((2, n, 10), dtype=self.dtype, device=distance.device)
        _bessel[(triton.cdiv(n, 128),)](
            distance.contiguous(), self.w, out, n, self.prefactor, 128
        )
        return out

    @staticmethod
    def _hidden(z, params):
        weights, scale = params
        n = z.size(1)
        for w in weights[:-1]:
            z = torch.mm(z.view(2 * n, -1), w)
            _act[(triton.cdiv(n * 64, 512),)](z, n * 64, scale, 512)
        return z

    def _project(self, z, params):
        z = self._hidden(z, params)
        return torch.mm(z, params[0][-1]).view(2, -1, params[0][-1].size(1))

    @staticmethod
    def _schedule(t, bm):
        # The engine owns the graph. Its memory may be rebound without
        # advancing a Torch version counter, so rebuild this tiny index.
        counts = t.new_zeros((89,), dtype=torch.int32)
        counts.scatter_add_(0, t.long(), torch.ones_like(t, dtype=torch.int32))
        ends = counts.cumsum(0, dtype=torch.int32)
        base = ends - counts
        tiles = (counts + bm - 1) // bm
        stop = tiles.cumsum(0, dtype=torch.int32)
        beg = stop - tiles
        mapping = torch.searchsorted(
            stop,
            torch.arange(triton.cdiv(len(t), bm) + 89, device=t.device, dtype=torch.int32),
            right=True,
            out_int32=True,
        )
        return t.argsort(), counts, base, beg, mapping

    @torch.no_grad()
    def __call__(self, distance, sender_type=None):
        if distance.ndim != 1 or distance.device != self.w.device:
            raise ValueError("expected edge distances on the model device")
        if sender_type is not None and (
            sender_type.shape != distance.shape
            or sender_type.device != distance.device
            or sender_type.dtype not in (torch.int32, torch.int64)
        ):
            raise ValueError("expected int32 or int64 sender_type with shape [E]")
        if distance.numel() == 0:
            return tuple(distance.new_empty((2, 0, d), dtype=self.dtype) for d in (512, 1280))
        if not self.group or sender_type is None:
            return super().__call__(distance, sender_type)
        n = len(distance)
        basis = self._basis(distance)
        z = self._hidden(basis, self.mlps[0])
        y = z.new_empty((2, n, 512))
        bm, bn = 32, 64
        schedule = self._schedule(sender_type, bm)
        _grouped[(len(schedule[-1]), 512 // bn, 2)](
            z, self.w0, y, *schedule, n, bm, bn, num_warps=2
        )
        return y, self._project(basis, self.mlps[1])
