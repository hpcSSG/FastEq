"""Inference adapters for HPC-AI-Team/FastCHGNet, checkout d89a5a2.

The conservative model uses the original CHGNet 0.3.0 weights. The 'fast'
checkpoint has independent learned force and stress heads. Compare its
latency separately and do not treat it as an equivalent implementation.
"""

import torch


def load_fast(name='0.3.0', device='cuda'):
    """Load one published checkpoint for FP32 inference."""
    from fastchgnet.model import FastCHGNet

    expected = {'0.3.0': 'conservative', 'fast': 'non-conservative'}
    if name not in expected:
        raise ValueError(f'Unexpected FastCHGNet checkpoint {name!r}')
    model = FastCHGNet.load(model_name=name, use_device=str(device), verbose=False)
    if model.prediction_mode != expected[name]:
        raise ValueError(f'{name} loaded with {model.prediction_mode} force/stress mode')
    if name == '0.3.0' and model.update_mode != 'sequential':
        raise ValueError('CHGNet 0.3.0 requires sequential updates')
    return model.float().eval().requires_grad_(False)


def verify_same_weights(reference, fast_model):
    """Assert bitwise-equal model tensors before timing the conservative pair."""
    if fast_model.prediction_mode != 'conservative':
        raise ValueError('Direct predictions use a different trained model')
    if reference.is_intensive != fast_model.is_intensive:
        raise ValueError('The two models use different energy normalization')
    ref, other = reference.state_dict(), fast_model.state_dict()
    if ref.keys() != other.keys():
        raise ValueError(f'Different state keys: {ref.keys() ^ other.keys()}')
    for key, tensor in ref.items():
        if tensor.dtype != other[key].dtype or not torch.equal(tensor, other[key]):
            raise ValueError(f'FastCHGNet checkpoint mismatch in {key}')
    return True


def fast_graphs(model, graphs):
    """Wrap the same graph tensors without rebuilding neighbors or changing order.

    Run once per batch, before timing. FastCHGNet creates its own differentiation
    inputs for positions and strain, so detach the original graph's input leaves.
    """
    from fastchgnet.graph import CrystalGraph

    device = next(model.parameters()).device
    prepared = []
    for graph in graphs:
        for field in ('atom_graph_cutoff', 'bond_graph_cutoff'):
            if getattr(graph, field) != getattr(model.graph_converter, field):
                raise ValueError(f'Prebuilt graph has incompatible {field}')
        fields = {key: value.detach().to(device) if torch.is_tensor(value) else value
                  for key, value in graph.to_dict().items()}
        prepared.append(CrystalGraph(**fields))
    return prepared


def fast_efs(model, graphs):
    """Call FastCHGNet's unmodified inference forward with its native E/F/S outputs."""
    with torch.set_grad_enabled(model.prediction_mode == 'conservative'):
        return model(graphs, task='efs', create_graph=False)
