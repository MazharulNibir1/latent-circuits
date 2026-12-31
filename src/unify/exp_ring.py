"""Experiment 1: ring attractor. Claims R1-R5."""
import math

import torch
from scipy.stats import spearmanr

from . import ring
from .common import generator, is_single_cycle


def _cued_states(W, p, dev, targets, free_time, th=None):
    """Cue a bump at each target angle, remove the cue, run freely."""
    th = ring.angles(W.shape[0], dev) if th is None else th
    cue = p["cue"] * torch.cos(th[None] - targets[:, None])
    r = ring.simulate(W, p["I0"] + cue, int(20 / p["dt"]), p["dt"])
    return ring.simulate(W, torch.full_like(r, p["I0"]), int(free_time / p["dt"]), p["dt"], r0=r, record=True)


def run(p, dev):
    g = generator(p["seed"], dev)
    rand = lambda *s: torch.rand(*s, generator=g, device=dev, dtype=torch.float64)
    randn = lambda *s: torch.randn(*s, generator=g, device=dev, dtype=torch.float64)
    N, th, m, arr = p["N"], ring.angles(p["N"], dev), {}, {}
    W = ring.cosine_weights(N, p["J0"], p["J1"], dev)

    # R1: persistence, compared with the closed-form bump
    targets = rand(p["n_cues"]) * 2 * math.pi
    traj = _cued_states(W, p, dev, targets, p["free_time"])
    pv, strength = ring.population_vector(traj, th)
    start = int(5 / p["dt"])
    m["max_drift_deg"] = torch.rad2deg(ring.ang_diff(pv[:, -1], pv[:, start]).abs().max()).item()
    thc, A, peak = ring.bump_theory(p["J0"], p["J1"], p["I0"])
    A_sim = (traj[:, -1] * torch.exp(1j * th)).mean(-1).abs() * p["J1"]  # A = J1 * first Fourier average
    m["max_amp_rel_err_vs_theory"] = ((A_sim - A).abs() / A).max().item()
    m.update(theory_half_width_deg=math.degrees(thc), theory_amplitude=A, bump_strength=strength[:, -1].mean().item())
    arr.update(bump_theta=th, bump_sim=traj[0, -1], bump_centre=pv[0, -1],
               bump_theory=A * torch.relu(torch.cos(th - pv[0, -1]) - math.cos(thc)), pv=pv[:8, ::20])

    # R2: two cues, unequal by up to 20%, with a kernel narrow enough that this is not automatic
    Wn = ring.von_mises_weights(N, p["J0"], p["J1"], p["two_bump_kappa"], dev)
    B = p["two_bump_trials"]
    a = rand(B, 1) * 2 * math.pi
    b = a + math.pi / 2 + rand(B, 1) * math.pi            # separation 90-270 deg
    amp = 0.8 + 0.2 * rand(B, 1)
    bump = lambda c: torch.exp(20 * (torch.cos(th[None] - c) - 1))
    r2 = 3 * (bump(a) + amp * bump(b))
    m["two_bump_start_count"] = ring.count_bumps(r2).double().mean().item()
    tr2 = ring.simulate(Wn, torch.full_like(r2, p["I0"]), int(p["free_time"] / p["dt"]), p["dt"], r0=r2, record=True)
    m["frac_single_bump"] = (ring.count_bumps(tr2[:, -1]) == 1).double().mean().item()
    arr["two_bump"] = tr2[0, ::5]

    # R3: ring manifold, with and without a visible layout, and with shuffled weights
    ang = torch.arange(p["manifold_angles"], device=dev, dtype=torch.float64) * 2 * math.pi / p["manifold_angles"]
    S = _cued_states(W, p, dev, ang, p["free_time"])[:, -1]
    perm = torch.randperm(N, generator=g, device=dev)
    S_scr = _cued_states(W[perm][:, perm], p, dev, ang, p["free_time"], th=th[perm])[:, -1]
    shuf = W.flatten()[torch.randperm(N * N, generator=g, device=dev)].reshape(N, N)
    S_shuf = _cued_states(shuf, p, dev, ang, p["free_time"])[:, -1]
    m["ring_is_cycle"], m["scrambled_ring_is_cycle"] = int(is_single_cycle(S)), int(is_single_cycle(S_scr))
    m["shuffled_weights_ring_is_cycle"] = int(is_single_cycle(S_shuf))
    m["shuffled_weights_final_bump_strength"] = ring.population_vector(S_shuf, th)[1].mean().item()
    pcs = lambda X: (X - X.mean(0)) @ torch.linalg.svd(X - X.mean(0), full_matrices=False)[2][:2].T
    arr.update(W=W, W_scrambled=W[perm][:, perm], ring_pc=pcs(S), scrambled_pc=pcs(S_scr), shuffled_pc=pcs(S_shuf), ring_angle=ang)

    # R4: angular velocity integration. One gain is calibrated on half the traces.
    B, T = p["velocity_trials"], int(p["velocity_time"] / p["dt"])
    v, vs = torch.zeros(B, device=dev, dtype=torch.float64), []
    rho = math.exp(-p["dt"] / p["velocity_corr_time"])
    for _ in range(T):
        v = rho * v + math.sqrt(1 - rho ** 2) * p["velocity_sd"] * randn(B)
        vs.append(v)
    vel = torch.stack(vs, 1)
    truth = vel.cumsum(1) * p["dt"]
    dec = ring.unwrap(ring.simulate_rotation(vel, p, dev))
    dec = dec - dec[:, :1]
    h = B // 2
    gain = (truth[:h] * dec[:h]).sum() / (dec[:h] ** 2).sum()
    err = truth[h:] - gain * dec[h:]
    m["velocity_gain"] = (1 / gain).item()
    m["heading_r2_heldout"] = (1 - (err ** 2).sum() / ((truth[h:] - truth[h:].mean()) ** 2).sum()).item()
    m["heading_rmse_deg_heldout"] = torch.rad2deg((err ** 2).mean().sqrt()).item()
    arr.update(heading_true=truth[h, ::20], heading_decoded=(gain * dec)[h, ::20], heading_dt=p["dt"] * 20)
    lm = rand(16) * 2 * math.pi
    zero = torch.zeros(16, int(p["landmark_time"] / p["dt"]), device=dev, dtype=torch.float64)
    end = ring.simulate_rotation(zero, p, dev, th0=rand(16) * 2 * math.pi,
                                 landmark=lambda k, t: p["landmark_strength"] * torch.cos(t[None] - lm[:, None]))[:, -1]
    m["landmark_max_err_deg"] = torch.rad2deg(ring.ang_diff(end, lm).abs().max()).item()

    # R5: connection width vs matrix rank and linear dimensionality of the manifold
    ranks, dims, cycles, widths = [], [], [], []
    Nk = p["N_kappa"]
    thk = ring.angles(Nk, dev)
    for kap in p["kappas"]:
        Wk = ring.von_mises_weights(Nk, p["J0"], p["J1"], kap, dev)
        sv = torch.linalg.svdvals(Wk)
        ranks.append(int((sv > p["rank_tol"] * sv[0]).sum()))
        Sk = _cued_states(Wk, p, dev, ang, p["free_time"], th=thk)[:, -1]
        ev = torch.linalg.svdvals(Sk - Sk.mean(0)) ** 2
        dims.append(int((ev.cumsum(0) / ev.sum() < p["variance_level"]).sum()) + 1)
        cycles.append(int(is_single_cycle(Sk) and bool((ring.count_bumps(Sk) == 1).all())))
        widths.append(360 * (Sk[0] > 0.5 * Sk[0].max()).double().mean().item())
    m.update(kappas=p["kappas"], ranks=ranks, linear_dims=dims, cycles=cycles, tuning_width_deg=widths, all_cycles=int(all(cycles)),
             spearman_kappa_rank=float(spearmanr(p["kappas"], ranks)[0]), spearman_kappa_lineardim=float(spearmanr(p["kappas"], dims)[0]))
    return m, arr
