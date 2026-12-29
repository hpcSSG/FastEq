"""Check FP32 tile forward and input derivatives against the original modules."""
import torch
from chgnet.model.model import CHGNet
from chg_ops import bond_conv, angle_update
from atom_ops import atom_conv
from fast_adapter import load_fast, verify_same_weights

def check(name, expected, result):
    print(name, 'max_abs', (expected-result).abs().max().item())
    torch.testing.assert_close(result, expected, atol=5e-5, rtol=2e-4)

def run():
    torch.manual_seed(212)
    torch.backends.cuda.matmul.allow_tf32 = False
    model = CHGNet.load(use_device='cuda').eval().requires_grad_(False)
    print('same weights:', verify_same_weights(model, load_fast()))
    def features(n):
        return torch.randn(n,64, device='cuda', requires_grad=True)
    def ids(n, k):
        return torch.randint(k,(n,),device='cuda')
    h,b,w,a = (features(n) for n in (19,83,83,313))
    triplets=torch.stack((ids(313,18),ids(313,79),ids(313,79)),1)
    edges = torch.stack((ids(166,18),ids(166,18)),1)
    mapping = torch.randperm(166,device='cuda')//2
    for layer,op,inputs,indices in (
        (model.atom_conv_layers[0],atom_conv,(h,b,w),(edges,mapping)),
        (model.bond_conv_layers[1],bond_conv,(h,b,w,a),(triplets,)),
        (model.angle_layers[0],angle_update,(h,b,a),(triplets,)),
    ):
        original=layer(*inputs,*indices)
        dy=torch.randn_like(original)
        ref=torch.autograd.grad(original,inputs,dy)
        for cached in (False, True):
            print(op.__name__,'cache',cached)
            y=op(layer,*inputs,*indices,71,cached)
            check('value',original,y)
            for i,(u,v) in enumerate(zip(ref,torch.autograd.grad(y,inputs,dy),strict=True)):
                check('grad'+str(i),u,v)
    print('PASS')

if __name__=='__main__':
    run()
