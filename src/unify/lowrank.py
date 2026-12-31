"""Low-rank recurrent networks (review Box 3 and 'Low-rank recurrent neural networks').

    dx/dt = -x + J phi(x) + I,   phi = tanh,   J = (1/N) sum_l m^(l) n^(l)T  [+ g chi]

x is the input current to each unit and phi(x) its rate. dx/dt + x always lies in
span(m, I), so x is confined there exactly; the rates phi(x) are a curved image of
that plane. The review names refs 117/119 for this model but prints no dynamics or
parameters; the mean-field formulas are derived below and checked in tests.

Mean field: for m, n jointly Gaussian and x = kappa m,
    kappa = <n phi(kappa m)> = cov(m,n) kappa <phi'(kappa m)>   (Stein's lemma)
so with unit-variance m a non-zero state exists iff cov(m,n) > 1.
"""
import numpy as np
import torch
from scipy.optimize import brentq


def simulate(J, I, x0, steps, dt, noise=0.0, gen=None, record=False):
    """J (B,N,N); I (B,K,N) or callable step -> (B,K,N); x0 (B,K,N)."""
    get = I if callable(I) else (lambda k: I)
    x, Jt, out = x0.clone(), J.transpose(-1, -2), []
    for k in range(steps):
        x = x + dt * (-x + torch.tanh(x) @ Jt + get(k))
        if noise:
            x = x + noise * dt ** 0.5 * torch.randn(x.shape, generator=gen, device=x.device, dtype=x.dtype)
        if record:
            out.append(x)
    return torch.stack(out, 2) if record else x


def outer(m, n):
    """(1/N) m n^T for batched vectors (B,N)."""
    return m[..., :, None] * n[..., None, :] / m.shape[-1]


def residual_outside(X, basis):
    """Fraction of the norm of X (B,T,N) lying outside span(basis), basis (B,N,k)."""
    q, _ = torch.linalg.qr(basis)
    R = X - (X @ q) @ q.transpose(-1, -2)
    return R.flatten(1).norm(dim=1) / X.flatten(1).norm(dim=1)


def _gauss_mean(f, dims=1):
    """Expectation over a standard normal in 1 or 2 dimensions."""
    z, w = np.polynomial.hermite_e.hermegauss(60)
    w = w / w.sum()
    if dims == 1:
        return float((w * f(z)).sum())
    return float((w[:, None] * w[None] * f(z[:, None], z[None])).sum())


def rank1_fixed_point(overlap):
    """Mean-field kappa > 0 for cov(m,n)=overlap, var(m)=1 (0 if overlap <= 1)."""
    if overlap <= 1:
        return 0.0
    g = lambda k: overlap * _gauss_mean(lambda z: 1 - np.tanh(k * z) ** 2) - 1
    return brentq(g, 1e-6, 50 * overlap)


def rank2_ring_radius(overlap):
    """Radius of the mean-field ring for J = overlap (m1 m1^T + m2 m2^T)/N.

    For Gaussian m the population is rotationally symmetric in the m1-m2 plane, so
    every direction obeys the rank-one equation and the fixed points form a ring.
    """
    return rank1_fixed_point(overlap)
