"""RNNs with Dale's law trained on the context task (primary paper, Methods).

    y_{t+1} = (1 - a) y_t + a [ W_rec y_t + W_in u_t + s xi_t ]_+ ,   z = W_out y

Many networks are trained at once: every tensor has a leading network axis and no
operation mixes networks, so this equals training them one by one (tested).

Recurrent noise. The published Eq. 24 has s = sqrt(2/a) sigma_rec = 0.474, but the
released code uses s = sqrt(2 a) sigma_rec = 0.095, five times smaller. Both
are available through `noise_rule` = "paper" | "code".
"""
import math

import torch

from . import task
from .checkpoint import restore_loop, save_loop


def noise_scale(alpha, sigma_rec, rule):
    if rule == "code":
        return math.sqrt(2 * alpha) * sigma_rec
    if rule == "paper":
        return math.sqrt(2 / alpha) * sigma_rec
    raise ValueError(rule)


def simulate(W_rec, W_in, u, alpha, noise, gen, extra=None):
    """Return activity (B, K, T, N). u is (B, K, T, inputs).

    `extra` (B, 1, T, N) is an optional additional input current (stimulation).
    As in the released code the state at step 0 is zero and u[t] drives step t+1.
    """
    B, K, T, _ = u.shape
    drive = u.reshape(B, K * T, -1) @ W_in.transpose(1, 2)
    drive = drive.reshape(B, K, T, -1)
    if extra is not None:
        drive = drive + extra
    if noise:
        drive = drive + noise * torch.randn(drive.shape, generator=gen, device=u.device)
    drive = drive.unbind(2)
    y = torch.zeros_like(drive[0])
    ys, Wt = [y], W_rec.transpose(1, 2)
    for t in range(T - 1):
        y = (1 - alpha) * y + alpha * torch.relu(torch.baddbmm(drive[t], y, Wt))
        ys.append(y)
    return torch.stack(ys, 2)


def init_params(n_nets, N, seed, dev, radius=1.5):
    """80% excitatory / 20% inhibitory, no self-connections, spectral radius 1.5.

    Entry means are 1/sqrt(N) (E) and -4/sqrt(N) (I). Their spread is s.d. 1/N as in
    the released code; the paper text says variance 1/N, which would flip about 16% of
    the excitatory signs and so contradict Dale's law. Only E units are read out.
    Network i depends only on seed + i, not on how many networks are batched.
    """
    Ne = int(0.8 * N)
    sign = torch.ones(N)
    sign[Ne:] = -1
    recs, ins, outs = [], [], []
    for i in range(n_nets):
        g = torch.Generator().manual_seed(seed + i)
        mean = torch.where(sign > 0, 1.0, 4.0) / math.sqrt(N)
        W = (mean + torch.randn(N, N, generator=g) / N).clamp_min(0) * sign
        W.fill_diagonal_(0)
        recs.append(W * radius / torch.linalg.eigvals(W).abs().max())
        ins.append((radius * (1 / math.sqrt(N) + torch.randn(N, 6, generator=g) / N)).clamp_min(0))
        o = (1 / math.sqrt(N) + torch.randn(2, N, generator=g) / N).clamp_min(0)
        o[:, Ne:] = 0
        outs.append(o)
    P = {"W_rec": torch.stack(recs), "W_in": torch.stack(ins), "W_out": torch.stack(outs)}
    return {k: v.to(dev).requires_grad_(True) for k, v in P.items()}, sign.to(dev)


@torch.no_grad()
def constrain(P, sign):
    """Dale's law, no self-connections, non-negative inputs, readout from E units."""
    P["W_rec"].copy_(torch.relu(P["W_rec"] * sign) * sign)
    P["W_rec"].diagonal(dim1=1, dim2=2).zero_()
    P["W_in"].clamp_min_(0)
    P["W_out"].copy_(torch.relu(P["W_out"]) * (sign > 0))


def orthogonality_penalty(P):
    """|| B'B - diag(B'B) ||_F, B = unit-norm columns of [W_in, W_out^T] (Eq. 26)."""
    B = torch.cat([P["W_in"], P["W_out"].transpose(1, 2)], 2)
    B = B / B.norm(dim=1, keepdim=True).clamp_min(1e-8)
    G = B.transpose(1, 2) @ B
    return (G - torch.diag_embed(torch.diagonal(G, dim1=1, dim2=2))).norm(dim=(1, 2))


def train(cfg, seed, dev, log=print, store=None, name="rnn"):
    """Train cfg['n_nets'] networks; returns detached parameters and the loss curve."""
    P, sign = init_params(cfg["n_nets"], cfg["N"], seed, dev)
    gen = torch.Generator(device=dev).manual_seed(seed)
    u, z, _ = task.make_trials(cfg["n_nets"], cfg["train_repeats"], gen, dev, cfg["alpha"], cfg["sigma_in"])
    mask, noise = task.loss_mask(dev), noise_scale(cfg["alpha"], cfg["sigma_rec"], cfg["noise_rule"])
    opt = torch.optim.Adam(P.values(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    curve, K, bs = [], u.shape[1], cfg["batch_size"]
    first, extra = restore_loop(store, name, P, opt, gen)
    if first:
        curve = list(extra)
        log(f"  rnn: resumed after {first} epochs")
    for ep in range(first, cfg["epochs"]):
        perm = torch.randperm(K, generator=gen, device=dev)
        for s in range(0, K, bs):
            idx = perm[s:s + bs]
            y = simulate(P["W_rec"], P["W_in"], u[:, idx], cfg["alpha"], noise, gen)
            zh = torch.einsum("bktn,bon->bkto", y, P["W_out"])
            # one loss per network; the sum keeps their gradients independent
            mse = (((zh - z[idx]) ** 2) * mask[:, None]).mean((1, 2, 3))
            loss = mse + cfg["lambda_r"] * (y ** 2).mean((1, 2, 3)) + cfg["lambda_orth"] * orthogonality_penalty(P)
            opt.zero_grad(set_to_none=True)
            loss.sum().backward()
            opt.step()
            constrain(P, sign)
        curve.append(mse.detach())
        if ep % 50 == 0 or ep == cfg["epochs"] - 1:
            log(f"  rnn epoch {ep}: median task mse {mse.median().item():.4f}")
        save_loop(store, name, ep + 1, cfg["epochs"], P, opt, gen, torch.stack(curve))
    return {k: v.detach() for k, v in P.items()}, sign, torch.stack(curve, 1)


def task_r2(zh, z):
    """r2 of outputs vs targets per network over the penalised time steps."""
    m = task.loss_mask(z.device).bool()
    zh, z = zh[:, :, m], z[:, m][None]
    return 1 - ((zh - z) ** 2).sum((1, 2, 3)) / ((z - z.mean((1, 2), keepdim=True)) ** 2).sum((1, 2, 3))
