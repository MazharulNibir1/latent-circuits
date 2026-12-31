"""Experiment 3: latent circuit in a linear network (review Box 4). Claims B1-B2."""
import torch

from . import linear_latent as ll
from .common import generator, random_orthonormal


def run(p, dev):
    g = generator(p["seed"], dev)
    B, N, n, d = p["n_systems"], p["N"], p["n"], torch.float64
    A = torch.randn(B, n, n, generator=g, device=dev, dtype=d)
    A = A - (torch.linalg.eigvals(A).real.max(1).values + 0.1)[:, None, None] * torch.eye(n, device=dev, dtype=d)  # stable
    Q = random_orthonormal(B, N, n, g, dev, d)
    x0 = torch.randn(B, n, generator=g, device=dev, dtype=d)
    y0, J = (Q @ x0[..., None])[..., 0], ll.embed(A, Q)
    ts = torch.linspace(0, p["t_max"], p["n_times"], device=dev, dtype=d)
    x, y = ll.flow(A, x0, ts), ll.flow(J, y0, ts)
    lift = lambda z: z @ Q.transpose(1, 2)
    m = {"max_embedding_err": (y - lift(x)).abs().max().item(), "rank_J_max": int(torch.linalg.matrix_rank(J).max())}
    err, change = 0.0, []
    for i in range(n):
        for j in range(n):
            A2 = A.clone()
            A2[:, i, j] += p["delta"]
            x2 = ll.flow(A2, x0, ts)
            y2 = ll.flow(J + p["delta"] * ll.edge_pattern(Q, i, j), y0, ts)
            err = max(err, (y2 - lift(x2)).abs().max().item())
            change.append((y2 - y).norm() / y.norm())
    m["max_perturbation_err"], m["mean_perturbation_effect"] = err, torch.stack(change).mean().item()
    # equal-norm rank-one perturbation whose input side is orthogonal to the subspace
    a, b = (torch.randn(B, N, 1, generator=g, device=dev, dtype=d) for _ in range(2))
    b = b - Q @ (Q.transpose(1, 2) @ b)
    a, b = a / a.norm(dim=1, keepdim=True), b / b.norm(dim=1, keepdim=True)
    a = a - Q @ (Q.transpose(1, 2) @ a)
    a = a / a.norm(dim=1, keepdim=True)
    y3 = ll.flow(J + p["delta"] * a @ b.transpose(1, 2), y0, ts)
    m["orthogonal_perturbation_effect"] = (y3 - y).abs().max().item()
    return m, {"t": ts, "x": x[0], "y": y[0], "A": A[0], "J": J[0], "Q": Q[0]}
