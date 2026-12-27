"""Direct radial networks for MACE-MP-0 medium in Symmetrix-XL."""

import json
from pathlib import Path

import torch


class ExactRadial:
    """Run the original MLPs with analytic radial derivatives.

    The optional sender_type indexes model.atomic_numbers from zero, not Z.
    The output tensors are contiguous [2,E,512] and [2,E,1280], where row 0
    holds values and row 1 distance derivatives in the same directed edge order.
    Omitting sender_type leaves R0 unprojected for comparison with mace-torch.
    """

    def __init__(self, model, device="cuda", dtype=torch.float32):
        if not isinstance(model, dict):
            model = json.loads(Path(model).read_bytes())
        if dtype not in (torch.float32, torch.float64):
            raise ValueError("expected FP32 or FP64")
        radial = model["compact_radial"]
        if not (
            model["num_channels"] == 128 and model["l_max"] == 3
            and model["num_interactions"] == 2 and model["first_interaction_residual"]
            and not model["A0_scaled"] and not model["A1_scaled"]
            and radial["distance_transform"]["type"] == "none"
            and radial["basis"]["type"] == "bessel"
            and radial["cutoff"]["type"] == "polynomial" and radial["cutoff"]["p"] == 5
            and radial["cutoff"]["r_max"] == model["r_cut"] == 6.0
        ):
            raise ValueError("expected MACE-MP-0 medium compact radial data")
        self.dtype = dtype
        self.w = torch.tensor(radial["basis"]["weights"], device=device, dtype=torch.float64)
        self.prefactor = float(radial["basis"]["prefactor"])
        self.cutoff = float(model["r_cut"])
        self.atomic_numbers = tuple(model["atomic_numbers"])
        n = len(self.atomic_numbers)
        self.h0 = torch.tensor(model["H0_weights"], device=device, dtype=dtype).reshape(n, 128)
        receiver = model["A0_weights"]
        if len(receiver) != n or any(row != receiver[0] for row in receiver[1:]):
            raise ValueError("expected receiver-independent A0")
        self.a0 = torch.tensor(receiver[0], device=device, dtype=dtype).reshape(4, 128, 128)
        self.mlps = []
        for key, width in (("R0", 512), ("R1", 1280)):
            net = radial["networks"][key]
            shape = net["shape"]
            if not (net["activation"] == "silu" and len(net["weights"]) == 4
                    and shape == [self.w.numel(), 64, 64, 64, width]):
                raise ValueError(f"unsupported {key} MLP")
            # The export already folded the e3nn inverse sqrt(fan_in)
            # scale into the weights and stores output-major matrices.
            weights = [torch.tensor(arr, device=device, dtype=dtype).view(no, ni).t()
                       for arr, ni, no in zip(net["weights"], shape, shape[1:])]
            self.mlps.append((weights, float(net["activation_scale"])))

    def _basis(self, distance):
        r = distance.to(torch.float64).view(-1, 1).clamp(0.0, self.cutoff)
        x = r / self.cutoff
        x2 = x.square()
        t = 1.0 - x
        t2 = t.square()
        # Factor the p=5 polynomial to avoid cancellation near the cutoff.
        cut = t2*t * (1.0 + 3.0*x + x2*(6.0 + 10.0*x + 15.0*x2))
        dcut = (-105.0 / self.cutoff) * x2.square()*t2
        theta = r * self.w
        inv = r.clamp_min(1e-6).reciprocal()
        y = theta.sin() * inv
        dy = (self.w * theta.cos() - y) * inv
        # Removable singularity of sin(w*r)/r.
        small = r < 1.e-6
        y = torch.where(small, self.w * (1.0 - theta.square()/6.0), y)
        dy = torch.where(small, -r * self.w.pow(3) / 3.0, dy)
        return torch.stack((self.prefactor * cut * y,
                            self.prefactor * (dcut * y + cut * dy))).to(self.dtype)

    @staticmethod
    def _project(z, params):
        weights, scale = params
        for weight in weights[:-1]:
            # Value and its tangent share the GEMM. SiLU' times the tangent
            # is evaluated before overwriting the preactivation.
            z = torch.mm(z.flatten(0, 1), weight).view(2, -1, 64)
            torch.ops.aten.silu_backward.grad_input(z[1], z[0], grad_input=z[1])
            torch.nn.functional.silu(z[0], inplace=True)
            z.mul_(scale)
        return torch.mm(z.flatten(0, 1), weights[-1]).view(2, -1, weights[-1].size(1))

    @torch.no_grad()
    def __call__(self, distance, sender_type=None):
        if distance.ndim != 1 or distance.device != self.w.device:
            raise ValueError("expected an [E] distance tensor on the model device")
        e = distance.numel()
        if sender_type is not None and (sender_type.shape != distance.shape
                or sender_type.device != distance.device
                or sender_type.dtype not in (torch.int32, torch.int64)):
            raise ValueError("expected int32 or int64 sender_type with shape [E]")
        basis = self._basis(distance)
        r0 = self._project(basis, self.mlps[0])
        if sender_type is not None:
            h = self.h0.index_select(0, sender_type)
            r0.view(2, e, 4, 128).mul_(h[:, None, :])
            # The four angular orders write disjoint interleaved columns.
            y = torch.empty_like(r0)
            torch.bmm(r0.view(2*e, 4, 128).transpose(0, 1), self.a0,
                      out=y.view(2*e, 4, 128).transpose(0, 1))
            r0 = y
        return r0, self._project(basis, self.mlps[1])
