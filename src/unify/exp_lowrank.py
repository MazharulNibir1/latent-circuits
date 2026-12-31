"""Experiment 2: low-rank recurrent networks. Claims L1-L4."""
import math

import torch

from . import lowrank as lr
from .common import corr, generator


def run(p, dev):
    g = generator(p["seed"], dev)
    dt64 = torch.float64
    randn = lambda *s: torch.randn(*s, generator=g, device=dev, dtype=dt64)
    N, B, dt, m, arr = p["N"], p["n_nets"], p["dt"], {}, {}

    # L1: confinement to span(m, n) when input is aligned with n
    mv, n0 = randn(B, N), randn(B, N)
    nv = p["overlap"] * mv + n0
    J1 = lr.outer(mv, nv)
    I = nv[:, None]
    X = lr.simulate(J1, I, torch.zeros_like(I), 200, dt, record=True)[:, 0]
    basis = torch.stack([mv, nv], -1)
    chi = randn(B, N, N) * J1.flatten(1).norm(dim=1)[:, None, None] / N      # full rank, equal norm
    Xf = lr.simulate(chi, I, torch.zeros_like(I), 200, dt, record=True)[:, 0]
    m["rank1_max_residual"] = lr.residual_outside(X, basis).max().item()
    m["fullrank_min_residual"] = lr.residual_outside(Xf, basis).min().item()
    # a random matrix of equal Frobenius norm is spread thin and drives little activity, so also
    # report one whose spectral radius equals the rank-one eigenvalue m.n / N
    lam = (mv * nv).mean(1)
    Xs = lr.simulate(randn(B, N, N) * (lam / math.sqrt(N))[:, None, None], I, torch.zeros_like(I), 200, dt, record=True)[:, 0]
    m["fullrank_equal_radius_min_residual"] = lr.residual_outside(Xs, basis).min().item()
    m["rank1_max_residual_rates"] = lr.residual_outside(torch.tanh(X), basis).max().item()

    # L2: push activity along n, or along a direction orthogonal to n, and read dx/dt along m.
    # Small pushes so that phi is linear: predicted recurrent drive is (|n| / N) eps m.
    eps = 1e-2
    drive = lambda d: (torch.tanh(eps * d)[:, None] @ J1.transpose(1, 2))[:, 0]
    nhat = nv / nv.norm(dim=1, keepdim=True)
    o = randn(B, N)
    o = o - (o * nhat).sum(1, keepdim=True) * nhat
    o = o / o.norm(dim=1, keepdim=True)
    pred = eps * nv.norm(dim=1, keepdim=True) / N * mv
    m["n_drive_rel_err"] = ((drive(nhat) - pred).norm(dim=1) / pred.norm(dim=1)).max().item()
    m["orth_drive_ratio"] = (drive(o).norm(dim=1) / drive(nhat).norm(dim=1)).max().item()

    # L3: a rank-one decision network. The stimulus enters along a vector w; n overlaps both m
    # (which makes two stable states) and w (which lets the stimulus choose between them).
    w = randn(B, N)
    n_dec = p["overlap"] * mv + p["input_overlap"] * w
    J = lr.outer(mv, n_dec)
    Jr = J + p["g"] / math.sqrt(N) * randn(B, N, N)
    K = p["trials"]
    coh = torch.tensor(p["coherences"], device=dev, dtype=dt64)
    c = coh[torch.arange(K, device=dev) % len(coh)] * (1 - 2 * (torch.arange(K, device=dev) // len(coh) % 2)).double()
    Ts, Td = int(p["stim_time"] / dt), int(p["delay_time"] / dt)
    stim = c[None, :, None] + p["input_noise"] / math.sqrt(dt) * randn(B, K, Ts)   # same evidence for all variants
    m["ideal_integrator_acc"] = (torch.sign(stim.mean(-1)) == torch.sign(c)).double().mean().item()

    def decide(Jm, record=False):
        inp = lambda k: (stim[:, :, k, None] if k < Ts else 0 * stim[:, :, :1]) * w[:, None]
        x = lr.simulate(Jm, inp, torch.zeros(B, K, N, device=dev, dtype=dt64), Ts + Td, dt, p["unit_noise"], g)
        kappa = torch.einsum("bkn,bn->bk", x, mv) / (mv ** 2).sum(1)[:, None]
        return (torch.sign(kappa) == torch.sign(c)).double().mean(1), kappa

    acc, kappa = decide(J)
    accr, kappar = decide(Jr)
    acc0, _ = decide(torch.zeros_like(J))
    m.update(decision_acc_mean=acc.mean().item(), decision_acc_per_net=acc, decision_acc_with_random_mean=accr.mean().item(),
             decision_acc_with_random_per_net=accr, ablated_acc_mean=acc0.mean().item(), ablated_acc_per_net=acc0)
    # how hidden is the rank-one part? correlation between its entries and the full matrix
    m["entry_corr_structured_vs_total"] = corr(J.flatten(1), Jr.flatten(1)).mean().item()
    m["frobenius_share_of_structure"] = (J.flatten(1).norm(dim=1) ** 2 / Jr.flatten(1).norm(dim=1) ** 2).mean().item()
    arr.update(kappa=kappa[0], kappa_random=kappar[0], coherence=c)

    # mean-field check of the rank-one memory state
    ov = [0.5, 0.9, 1.5, 2.0, 3.0, 4.0]
    sim = []
    M = randn(B, N)
    for s in ov:
        x = lr.simulate(lr.outer(M, s * M), torch.zeros(B, 1, N, device=dev, dtype=dt64), M[:, None], 1000, dt)
        sim.append((x[:, 0] * M).sum(1) / (M ** 2).sum(1))
    arr.update(mf_overlap=ov, mf_theory=[lr.rank1_fixed_point(s) for s in ov], mf_sim=torch.stack(sim, 1))

    # L4: two rank-one terms -> ring manifold in an unstructured network. The recurrent term is
    # applied in factored form, so the large N x N matrix is never built.
    Nr = p["N_ring"]
    U = randn(B, Nr, 2)
    ang = torch.arange(p["ring_angles"], device=dev, dtype=dt64) * 2 * math.pi / p["ring_angles"]
    dirs = torch.stack([ang.cos(), ang.sin()], -1)
    x = 0.5 * dirs[None] @ U.transpose(1, 2) + 0.5 * randn(B, len(ang), Nr)
    for _ in range(int(p["ring_time"] / dt)):
        x = x + dt * (-x + p["ring_overlap"] * (torch.tanh(x) @ U / Nr) @ U.transpose(1, 2))
    kap = torch.linalg.solve(U.transpose(1, 2) @ U, (x @ U).transpose(1, 2)).transpose(1, 2)
    rad, th = kap.norm(dim=-1), lr.rank2_ring_radius(p["ring_overlap"])
    m["rank2_radius_theory"] = th
    m["rank2_radius_rel_err_mean"] = ((rad - th).abs() / th).mean().item()
    m["rank2_radius_rel_err_max"] = ((rad - th).abs() / th).max().item()
    ev = torch.linalg.svdvals(x - x.mean(1, keepdim=True)) ** 2
    m["rank2_plane_variance_min"] = (ev[:, :2].sum(1) / ev.sum(1)).min().item()
    # honest caveat metric: finite N breaks the symmetry, so states creep along the ring
    a_end = torch.atan2(kap[..., 1], kap[..., 0])
    drift = torch.remainder(a_end - ang[None] + math.pi, 2 * math.pi) - math.pi
    m["rank2_angular_drift_rms_deg"] = torch.rad2deg((drift ** 2).mean().sqrt()).item()
    arr.update(ring2=kap[0], ring2_angle=ang)
    return m, arr
