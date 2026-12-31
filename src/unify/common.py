"""Small helpers shared by every experiment."""
import json
import os

import numpy as np
import torch


def device(name="cuda"):
    """Return the requested device, falling back to CPU with a visible message."""
    if name == "cuda" and not torch.cuda.is_available():
        print("WARNING: cuda not available, using cpu")
        name = "cpu"
    return torch.device(name)


def generator(seed, dev):
    g = torch.Generator(device=dev)
    g.manual_seed(int(seed))
    return g


def random_orthonormal(batch, N, n, gen, dev, dtype=torch.float32):
    """(batch, N, n) matrices with orthonormal columns, uniformly distributed."""
    q, r = torch.linalg.qr(torch.randn(batch, N, n, generator=gen, device=dev, dtype=dtype))
    return q * torch.sign(torch.diagonal(r, dim1=-2, dim2=-1)).unsqueeze(-2)


def corr(a, b):
    """Pearson correlation over the last dimension."""
    a = a - a.mean(-1, keepdim=True)
    b = b - b.mean(-1, keepdim=True)
    return (a * b).sum(-1) / (a.norm(dim=-1) * b.norm(dim=-1) + 1e-12)


def to_plain(x):
    """Convert tensors / arrays / numpy scalars to JSON-serialisable values."""
    if isinstance(x, dict):
        return {str(k): to_plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [to_plain(v) for v in x]
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().tolist()
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    return x


def save_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(to_plain(obj), f, indent=1)


def load_json(path):
    with open(path) as f:
        return json.load(f)


def is_single_cycle(states):
    """Topology check for a ring of states listed in order of the encoded angle.

    True if each state's two nearest neighbours in state space are exactly the
    states encoding the two adjacent angles, i.e. the nearest-neighbour graph is
    one closed loop in the right order.
    """
    K = states.shape[0]
    d = torch.cdist(states, states)
    d.fill_diagonal_(float("inf"))
    nn = d.topk(2, largest=False).indices.sort(-1).values
    i = torch.arange(K, device=states.device)
    want = torch.stack([(i - 1) % K, (i + 1) % K], -1).sort(-1).values
    return bool((nn == want).all())
