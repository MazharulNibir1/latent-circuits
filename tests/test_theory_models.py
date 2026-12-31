"""Ring attractor, low-rank and linear models against closed-form results."""
import math

import torch

from unify import exp_ring, linear_latent as ll, lowrank as lr, ring
from unify.common import generator, is_single_cycle, random_orthonormal

D = torch.float64


def test_bump_matches_closed_form(dev):
    J0, J1, I0, N = -6.0, 4.0, 1.0, 256
    th = ring.angles(N, dev)
    r0 = torch.relu(torch.cos(th))[None]
    r = ring.simulate(ring.cosine_weights(N, J0, J1, dev), torch.full_like(r0, I0), 4000, 0.05, r0=r0)[0]
    thc, A, peak = ring.bump_theory(J0, J1, I0)
    assert abs(r.max().item() - peak) / peak < 0.01
    assert abs((r > 0).double().mean().item() * math.pi - thc) < 0.05


def test_no_bump_below_critical_excitation(dev):
    """J1 < 2 cannot hold a bump: activity must relax to the uniform state."""
    th = ring.angles(128, dev)
    r0 = torch.relu(torch.cos(th))[None]
    r = ring.simulate(ring.cosine_weights(128, -6.0, 1.5, dev), torch.ones_like(r0), 8000, 0.05, r0=r0)
    assert ring.population_vector(r, th)[1].item() < 1e-6
    assert abs(r.mean().item() - 1 / 7) < 1e-6              # r = I0 / (1 - J0)


def test_rotation_direction_and_linearity(dev):
    from run_all import load_config
    p = load_config("ring", False)
    v = torch.tensor([-0.2, -0.1, 0.0, 0.1, 0.2], device=dev, dtype=D)[:, None].expand(-1, 1000)
    h = ring.unwrap(ring.simulate_rotation(v, p, dev))
    speed = (h[:, -1] - h[:, 400]) / (599 * p["dt"])
    assert speed[2].abs() < 1e-6 and (speed[3:] > 0).all() and (speed[:2] < 0).all()
    assert abs(speed[4] / speed[3] - 2) < 0.05


def test_cycle_check_accepts_ring_rejects_line_and_shuffle(dev):
    a = torch.arange(40, device=dev, dtype=D) * 2 * math.pi / 40
    c = torch.stack([a.cos(), a.sin()], -1)
    assert is_single_cycle(c)
    assert not is_single_cycle(c[torch.randperm(40, device=dev)])
    assert not is_single_cycle(torch.stack([a, a], -1))


def test_rank_one_flow_confined(dev):
    g = generator(0, dev)
    m, n, w = (torch.randn(2, 200, generator=g, device=dev, dtype=D) for _ in range(3))
    X = lr.simulate(lr.outer(m, 2 * m + n), w[:, None], torch.zeros(2, 1, 200, device=dev, dtype=D), 100, 0.1, record=True)[:, 0]
    assert lr.residual_outside(X, torch.stack([m, w], -1)).max() < 1e-10
    assert lr.residual_outside(X, m[..., None]).min() > 0.1      # the input direction really is needed


def test_rank_one_mean_field(dev):
    assert lr.rank1_fixed_point(0.99) == 0
    m = torch.randn(1, 20000, generator=generator(1, dev), device=dev, dtype=D)
    x = m.clone()
    for _ in range(600):                                          # factored form of J phi(x)
        x = x + 0.1 * (-x + 2.0 * m * (m * torch.tanh(x)).mean())
    k = ((x * m).sum() / (m * m).sum()).item()
    assert abs(k - lr.rank1_fixed_point(2.0)) / k < 0.03


def test_linear_embedding_and_edge_decomposition(dev):
    g = generator(2, dev)
    Q = random_orthonormal(1, 60, 3, g, dev, D)[0]
    A = torch.randn(3, 3, generator=g, device=dev, dtype=D)
    J = ll.embed(A, Q)
    assert torch.allclose(J, sum(A[i, j] * ll.edge_pattern(Q, i, j) for i in range(3) for j in range(3)))
    assert torch.allclose(Q.T @ J @ Q, A) and torch.linalg.matrix_rank(J) == 3
    x = torch.randn(3, generator=g, device=dev, dtype=D)
    assert torch.allclose(J @ (Q @ x), Q @ (A @ x))
