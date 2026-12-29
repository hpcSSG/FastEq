"""Verify native CUDA execution separately from latency measurements."""
from collections import Counter
from pathlib import Path
import json
import tempfile

import torch
from torch.profiler import profile, ProfilerActivity
from bench import CHGNet, fixed_graphs, load_fast, fast_graphs, fast_efs, stream_efs, clients


def count(call):
    for _ in range(3):
        call()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as trace:
        out=call()
        torch.cuda.synchronize()
    del out
    with tempfile.TemporaryDirectory() as tmp:
        file = Path(tmp)/'events.json'
        trace.export_chrome_trace(str(file))
        events=json.loads(file.read_text())['traceEvents']
    names=Counter(e['name'] for e in events if e.get('cat')=='kernel')
    assert names
    return dict(total=sum(names.values()),kernels=dict(names.most_common()))


def main():
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    model=CHGNet.load(use_device='cuda').eval().requires_grad_(False)
    graphs=[g.to('cuda') for g in fixed_graphs(model,8)]
    r=dict(atoms=sum(len(g.atomic_number) for g in graphs),tile=131072,variants={})
    for name in ('stream','cached','fast03','direct'):
        if name in ('fast03','direct'):
            f=load_fast('0.3.0' if name=='fast03' else 'fast')
            fg=fast_graphs(f,graphs)
            result=count(lambda:fast_efs(f,fg))
        else:
            result=count(lambda:stream_efs(model,graphs,name,r['tile']))
        print(name,result['total'],[(k,n) for k,n in result['kernels'].items() if k.startswith('_')][:12])
        r['variants'][name]=result
    r['clients']=clients()
    Path('kernel_counts.json').write_text(json.dumps(r,indent=2)+'\n')


if __name__=='__main__':
    main()
