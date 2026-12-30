
def load_real_graph(name, device='cpu', root='data'):
    import os
    # PyG 2.3 calls torch.load without weights_only=. PyTorch 2.6+ defaults
    # that to True, which cannot unpickle Data graphs. These datasets are public.
    os.environ['TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD'] = '1'
    from torch_geometric.datasets import Planetoid, WebKB
    from torch_geometric.utils import to_undirected
    if name in {'Cora', 'CiteSeer', 'PubMed'}:
        data = Planetoid(root=f'{root}/{name}', name=name)[0]
    elif name in {'Texas', 'Cornell', 'Wisconsin'}:
        data = WebKB(root=f'{root}/{name}', name=name)[0]
    else:
        raise ValueError(name)
    return to_undirected(data.edge_index).to(device), data.y.to(device)
