"""Optional H100 checks. Pass the same MP-0 medium JSON used for XL."""
import os
from pathlib import Path
import sys
import torch

if __package__:
    from .cuda_radial import CudaRadial
    from .exact_radial import ExactRadial
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from mp0.cuda_radial import CudaRadial
    from mp0.exact_radial import ExactRadial


def main(model):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(7)
    os.environ["XL_RADIAL_TUNE"] = "0"
    os.environ["XL_RADIAL_REUSE"] = "0"
    u = CudaRadial(model, impl="uniform1d")
    cuda = CudaRadial(model, impl="cuda")
    plans = [u._build(c) for c in u.configs]
    stream = torch.cuda.Stream()
    worst = 0.
    with torch.cuda.stream(stream):
        # Include partial warps, partial species tiles, repeated radii,
        # binding a new species order in place, and the cutoff.
        for n in (0,1,3,31,32,33,63,64,65,129,1023,1025,8209,22001):
            r = torch.rand(n, device="cuda", dtype=torch.float64)*6.25
            t = torch.randint(89,(n,),device="cuda",dtype=torch.int32)
            if n >= 8192:
                # Same distances do not guarantee identical R0 radials.
                r.copy_((torch.arange(n,device=r.device)%4).double()+0.6)
            special = r.new_tensor([0.,1.e-10,0.9999e-6,1.e-6,1.1e-6,5.999999,6.,6.000001])
            r[:len(special)] = special[:n]
            for j in range(2):
                if j:
                    t.add_(19).remainder_(89)
                ref = cuda(r,t)
                if n:
                    gold = ExactRadial.__call__(cuda,r,t)
                    for a,b in zip(ref,gold):
                        for p in range(2):
                            val = (torch.linalg.vector_norm(a[p]-b[p]) /
                                   torch.linalg.vector_norm(b[p]).clamp(min=1.e-12)).item()
                            assert val < 3.e-6, (n,j,p,val)
                            worst=max(val,worst)
                for plan in plans:
                    u.plans[0] = plan
                    for reuse in (False,True):
                        u.reuse = reuse
                        result = u(r,t)
                        for a,b in zip(ref,result):
                            assert torch.equal(a,b), (n,j,plan[1],reuse)
    stream.synchronize()
    print("PASS 14 sizes, two species orders, all six schedules, both reuse modes")
    print("maximum relative L2 vs PyTorch radial outputs", worst)


if __name__ == "__main__":
    main(sys.argv[1])
