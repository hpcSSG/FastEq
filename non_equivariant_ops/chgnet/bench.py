"""Standalone CHGNet and FastCHGNet inference on identical prebuilt graphs."""
import argparse
import json
import math
import os
from pathlib import Path
import platform
from statistics import median
import subprocess
from time import perf_counter_ns

import chgnet
from chgnet.model.model import CHGNet
import torch
import triton
from ase.build import bulk
from pymatgen.io.ase import AseAtomsAdaptor

from fast_adapter import load_fast, fast_graphs, fast_efs, verify_same_weights
from stream_efs import stream_efs


NAMES = ['official', 'joint', 'triples', 'stream', 'cached', 'fast03', 'direct']
ATOL = (1e-5, 5e-4, 2e-3)
RTOL = 1e-4
KEYS = ('energy_eV_atom', 'force_eV_A', 'stress_GPa')


def fixed_graphs(model, scale, elements=('Si', 'Cu')):
    graphs = []
    for seed, (sym, lattice, a) in enumerate((('Si','diamond',5.43), ('Cu','fcc',3.61))):
        if sym in elements:
            atoms = bulk(sym, lattice, a=a, cubic=True).repeat((scale,)*3)
            atoms.rattle(0.015, seed=seed)
            graphs.append(model.graph_converter(AseAtomsAdaptor.get_structure(atoms)))
    return graphs


def copy_efs(out):
    return (out['e'].detach().reshape(-1).cpu(), torch.cat([v.detach() for v in out['f']]).cpu(),
            torch.stack([v.detach() for v in out['s']]).cpu())


def compare(pred, ref, row):
    for key, x, y, tol in zip(KEYS, pred, ref, ATOL, strict=True):
        if x.shape != y.shape or not torch.isfinite(x).all():
            raise RuntimeError(f'Invalid {key} result')
        error = (x.double()-y.double()).abs().max().item()
        row['max_abs'][key] = max(error, row['max_abs'].get(key,0.))
        if not torch.allclose(x, y, atol=tol, rtol=RTOL):
            row['passed'] = False


def clients():
    gpu = os.environ['CUDA_VISIBLE_DEVICES'].split(',')[0]
    listing = subprocess.check_output(['nvidia-smi','-i',gpu,'--query-compute-apps=pid,used_memory',
                                       '--format=csv,noheader,nounits'], text=True).splitlines()
    if any(int(v.split(',')[0]) != os.getpid() for v in listing):
        raise RuntimeError(f'Shared GPU: {listing}')
    return listing


def schedule(names, count):
    for r in range(count):
        i = r % len(names)
        order = names[i:] + names[:i]
        if (r // len(names)) % 2:
            order.reverse()
        yield from order


def phases(run, models, names, rows, count):
    start, cut, end = (torch.cuda.Event(enable_timing=True) for _ in range(3))
    for event in (start,cut,end):
        event.record()
    seen = []
    def split(*_):
        cut.record()
        seen.append(True)
    for name in schedule(names,count):
        row = rows[name]
        with models[name].pooling.register_forward_hook(split):
            seen.clear()
            torch.cuda.synchronize()
            start.record()
            out = run(name)
            end.record()
            torch.cuda.synchronize()
            if len(seen) != 1:
                raise ValueError(f'Expected single pooling event for {name}')
            row.setdefault('to_energy_ms',[]).append(start.elapsed_time(cut))
            row.setdefault('after_energy_ms',[]).append(cut.elapsed_time(end))
            del out


def measure(scale, ref, common, direct, cfg):
    cpu = fixed_graphs(ref, scale, cfg.elements)
    graphs = [g.to('cuda') for g in cpu]
    shared, native = fast_graphs(common, graphs), fast_graphs(direct, graphs)
    case = dict(scale=scale, atoms=sum(len(g.atomic_number) for g in graphs),
                edges=sum(len(g.atom_graph) for g in graphs),
                angles=sum(len(g.bond_graph) for g in graphs))
    print(case, flush=True)
    names = cfg.variants
    models = {v:ref for v in names}
    models.update(fast03=common,direct=direct)

    def run(name):
        if name == 'official':
            return ref(graphs, task='efs')
        if name == 'fast03':
            return fast_efs(common, shared)
        if name == 'direct':
            return fast_efs(direct, native)
        return stream_efs(ref, graphs, name, cfg.tile)

    rows = {v:dict(times_ms=[], passed=True, max_abs={},
                   compared_to='direct GPU repeat' if v=='direct' else 'official') for v in names}
    for v in names:
        for _ in range(cfg.warmup):
            run(v)
        torch.cuda.synchronize()
        print('  warm', v, flush=True)
    base = copy_efs(run('official'))
    if 'direct' in names:
        dref = copy_efs(run('direct'))
        case['direct_vs_official_max_abs'] = {
            k:(x-y).abs().max().item() for k,x,y in zip(KEYS,dref,base,strict=True)}
    case['clients_start'] = clients()
    for v in schedule(names,cfg.repeat):
        row = rows[v]
        torch.cuda.synchronize()
        before = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter_ns()
        out = run(v)
        torch.cuda.synchronize()
        dt = (perf_counter_ns()-start)*1e-6
        peak = torch.cuda.max_memory_allocated()
        row['times_ms'].append(dt)
        row['peak_bytes'] = max(peak,row.get('peak_bytes',0))
        row['extra_bytes'] = max(peak-before,row.get('extra_bytes',0))
        compare(copy_efs(out),dref if v=='direct' else base,row)
        del out
    if cfg.phase_repeat:
        phases(run, models, names, rows, cfg.phase_repeat)
    case['clients_end'] = clients()
    case['variants'] = rows
    for name,row in rows.items():
        row['median_ms'] = ms = median(row['times_ms'])
        row['p90_ms'] = sorted(row['times_ms'])[math.ceil(.90*cfg.repeat)-1]
        row['atoms_per_s'] = 1000*case['atoms']/ms
        print(f"  {name:<9} {ms:.3f} ms  {row['peak_bytes']/2**30:.3f} GiB "
              f"pass={row['passed']} errors {list(row['max_abs'].values())}",flush=True)
    return case


def main(cfg):
    torch.set_num_threads(1)
    torch.manual_seed(2026)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    ref = CHGNet.load(model_name='0.3.0',use_device='cuda').eval().requires_grad_(False)
    common, direct = load_fast('0.3.0'), load_fast('fast')
    assert verify_same_weights(ref,common)
    gpu = torch.cuda.get_device_properties(0)
    env = dict(gpu=gpu.name, uuid=str(gpu.uuid), pid=os.getpid(), torch=torch.__version__,
               cuda=torch.version.cuda, triton=triton.__version__, python=platform.python_version(),
               chgnet=chgnet.__version__,fastchgnet_commit='d89a5a2b0ef1044e9d5e320dfc06cd01c478fc85',
               weights_equal=True, dtype='float32', tf32=False)
    print(env)
    report = dict(environment=env, settings={k:v for k,v in vars(cfg).items() if k!='output'},
                  atol=ATOL,rtol=RTOL,cases=[],complete=False,passed=False)
    for scale in cfg.sizes:
        case=measure(scale,ref,common,direct,cfg)
        report['cases'].append(case)
        report['complete']=len(report['cases'])==len(cfg.sizes)
        report['passed']=report['complete'] and all(
            r['passed'] for c in report['cases'] for r in c['variants'].values())
        tmp=cfg.output.with_suffix('.partial')
        tmp.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
        tmp.replace(cfg.output)
    return report['passed']


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--sizes',type=int,nargs='+',default=[1,2,4,5,8])
    p.add_argument('--elements',nargs='+',choices=['Si','Cu'],default=['Si','Cu'])
    p.add_argument('--variants',nargs='+',choices=NAMES,default=NAMES)
    p.add_argument('--tile',type=int,default=65536)
    p.add_argument('--repeat',type=int,default=21)
    p.add_argument('--phase-repeat',type=int,default=7)
    p.add_argument('--warmup',type=int,default=5)
    p.add_argument('--output',type=Path,default=Path('chgnet.json'))
    args=p.parse_args()
    if min(*args.sizes,args.warmup,args.tile,args.repeat)<1 or args.phase_repeat<0:
        p.error('Positive sizes, warmup, repeat and tile required')
    raise SystemExit(0 if main(args) else 1)
