"""H100 cross-checks covering the independent direct predictor and irregular graphs."""
import torch
from ase import Atoms
from bench import CHGNet, fixed_graphs, copy_efs, AseAtomsAdaptor, ATOL, RTOL
from fast_adapter import fast_graphs, fast_efs, load_fast
from stream_efs import stream_efs


def check(name, x, y):
    print(name, [(a-b).abs().max().item() for a,b in zip(x,y)])
    for a,b,atol in zip(x,y,ATOL,strict=True):
        torch.testing.assert_close(a,b,atol=atol,rtol=RTOL)


def run():
    torch.set_num_threads(1)
    torch.manual_seed(2026)
    torch.backends.cuda.matmul.allow_tf32 = False
    model = CHGNet.load(use_device='cuda').eval().requires_grad_(False)
    graphs = fixed_graphs(model,1)
    cpu = load_fast('fast','cpu')
    gpu = load_fast('fast','cuda')
    check('direct CPU vs GPU',copy_efs(fast_efs(cpu,fast_graphs(cpu,graphs))),
          copy_efs(fast_efs(gpu,fast_graphs(gpu,graphs))))
    for graph in graphs:
        graph.bond_graph = graph.bond_graph[torch.randperm(len(graph.bond_graph))]
    # This pair has neighbors within 6 A but none within the three-body cutoff.
    dimer = Atoms('Si2',positions=[[0,0,0],[3.4,.12,.46]],cell=[16,16,16],pbc=True)
    sparse = model.graph_converter(AseAtomsAdaptor.get_structure(dimer))
    assert len(sparse.bond_graph)==0 and len(sparse.atom_graph)>0
    for cases in ([sparse], graphs, [graphs[0],sparse,graphs[1]]):
        batch=[g.to('cuda') for g in cases]
        print('atoms, angles',[(len(g.atomic_number),len(g.bond_graph)) for g in cases])
        baseline=copy_efs(model(batch,task='efs'))
        for v in ('joint','triples','stream','cached'):
            check(v,copy_efs(stream_efs(model,batch,v,71)),baseline)
    print('PASS')


if __name__=='__main__':
    run()
