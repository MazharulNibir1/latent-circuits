"""RNN training with a choice of learning-rate schedule and gradient clipping.

Same model, initial weights, data, loss, optimiser and constraints as the reproduction's `rnn.train`. With a constant rate
and no clipping it takes the same steps (tested). Rate and clipping may differ between networks, so pilots run in one batch.
"""
import math

import torch

import fitter
from unify import common, rnn, task


def init_params(n_nets, N, seed, dev, spread=None, radius=1.5):
    """The reproduction's `rnn.init_params`, with the entry spread made adjustable.

    There, entries have mean 1/sqrt(N) and SD 1/N, so their relative spread is 1/sqrt(N): larger networks start more uniform.
    `spread` sets the relative spread directly; None keeps 1/sqrt(N). spread = 0.141 is the N = 50 value."""
    if spread is None or spread <= 0:
        spread = N ** -0.5
    Ne, sign, out = int(0.8 * N), torch.ones(N), {"W_rec": [], "W_in": [], "W_out": []}
    sign[Ne:] = -1
    for i in range(n_nets):
        g = torch.Generator().manual_seed(seed + i)
        r = lambda *s: torch.randn(*s, generator=g) * spread / N ** 0.5
        W = (torch.where(sign > 0, 1.0, 4.0) / N ** 0.5 + r(N, N)).clamp_min(0) * sign
        W.fill_diagonal_(0)
        out["W_rec"].append(W * radius / torch.linalg.eigvals(W).abs().max())
        out["W_in"].append((radius * (N ** -0.5 + r(N, 6))).clamp_min(0))
        o = (N ** -0.5 + r(2, N)).clamp_min(0)
        o[:, Ne:] = 0
        out["W_out"].append(o)
    return {k: torch.stack(v).to(dev) for k, v in out.items()}, sign.to(dev)


def score(P, u, z, rc, seed=77):
    """Task r2, accuracy, and accuracy on trials where the two features disagree (0.5 = context ignored), per network."""
    g, s = common.generator(seed, u.device), rnn.noise_scale(rc["alpha"], rc["sigma_rec"], rc["noise_rule"])
    with torch.no_grad():
        zh = torch.einsum("bktn,bon->bkto", rnn.simulate(P["W_rec"], P["W_in"], u, rc["alpha"], s, g), P["W_out"])
        ok = (task.choice_right(zh) == task.choice_right(z[None])).float()
        _, mc, cc = task.conditions(u.shape[1] // 72, u.device)
        return rnn.task_r2(zh, z), ok.mean(1), ok[:, mc * cc < 0].mean(1)


def train(rc, seed, dev, log=print, lr=None, cosine=None, clip=None, spread=None, eval_every=0, copies=1):
    """rc: reproduction config. lr, cosine (0/1), clip: per-network values or scalars; spread: one value per copy. copies: repeat the same starting
    networks and inputs this many times, for paired comparison of settings. Returns weights, sign and [(epoch, r2, acc, incongruent acc)]."""
    B = rc["n_nets"] * copies
    vec = lambda v: torch.as_tensor(v, dtype=torch.float32, device=dev).expand(B)
    lr = vec(rc["lr"] if lr is None else lr)
    cosine, clip = vec(rc.get("cosine", 0) if cosine is None else cosine), vec(rc.get("clip", math.inf) if clip is None else clip)
    blocks = [init_params(rc["n_nets"], rc["N"], seed, dev, v) for v in (spread or [rc.get("spread")] * copies)]
    P, sign = {k: torch.cat([b[0][k] for b in blocks]).requires_grad_() for k in blocks[0][0]}, blocks[0][1]
    gen = common.generator(seed, dev)
    u, z, _ = task.make_trials(rc["n_nets"], rc["train_repeats"], gen, dev, rc["alpha"], rc["sigma_in"])
    ue, ze, _ = task.make_trials(1, 5, common.generator(seed + 777, dev), dev, rc["alpha"], rc["sigma_in"])
    ue = ue.expand(B, -1, -1, -1)
    mask, noise = task.loss_mask(dev), rnn.noise_scale(rc["alpha"], rc["sigma_rec"], rc["noise_rule"])
    opt, hist, K, bs = fitter.Adam(P, lr, rc["weight_decay"]), [], u.shape[1], rc["batch_size"]
    total, i = rc["epochs"] * math.ceil(K / bs), 0
    for ep in range(rc["epochs"]):
        perm = torch.randperm(K, generator=gen, device=dev)
        for b in range(0, K, bs):
            idx = perm[b:b + bs]
            y = rnn.simulate(P["W_rec"], P["W_in"], u[:, idx].repeat(copies, 1, 1, 1), rc["alpha"], noise, gen)
            zh = torch.einsum("bktn,bon->bkto", y, P["W_out"])
            loss = ((((zh - z[idx]) ** 2) * mask[:, None]).mean((1, 2, 3)) + rc["lambda_r"] * (y ** 2).mean((1, 2, 3))
                    + rc["lambda_orth"] * rnn.orthogonality_penalty(P))
            g = dict(zip(P, torch.autograd.grad(loss.sum(), list(P.values()))))
            norm = torch.stack([v.flatten(1).norm(dim=1) for v in g.values()]).norm(dim=0)
            shrink = (clip / norm.clamp_min(1e-12)).clamp_max(1)
            opt.lr = lr * torch.where(cosine > 0, 0.5 * (1 + math.cos(math.pi * i / total)), 1.0)
            opt.step({k: v * shrink[:, None, None] for k, v in g.items()})
            rnn.constrain(P, sign)
            i += 1
        last = ep == rc["epochs"] - 1
        if last or ep % 100 == 0 or (eval_every and ep % eval_every == 0):
            hist.append((ep, *(v.cpu() for v in score(P, ue, ze, rc))))
        if last or ep % 100 == 0:
            log(f"  rnn epoch {ep}: median held-out r2 {hist[-1][1].median():.3f}, passing now "
                f"{int(((hist[-1][1] >= .8) & (hist[-1][2] >= .9)).sum())}/{B}")
    return {k: v.detach() for k, v in P.items()}, sign, hist
