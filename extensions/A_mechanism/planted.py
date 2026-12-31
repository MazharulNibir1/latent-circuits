"""Networks whose circuit we chose. A node circuit w (n x n) is embedded in a running RNN:
    W_rec = Q w Q',  W_in = Q w_in,  W_out = w_out Q'.
Nodes: 0,1 context (motion, colour); 2,3 motion R,L; 4,5 red, green; 6,7 choice R,L; [8-11 relays of nodes 2-5].
"""
import math
import paths  # noqa: F401  (adds the reproduction to sys.path)
import torch
from unify import rnn, task, exp_latent as el
from unify.common import generator, random_orthonormal

SENS, RELAY, NOISE = [2, 3, 4, 5], [8, 9, 10, 11], rnn.noise_scale(0.2, 0.15, "code")


def polar(M):
    U, _, V = torch.linalg.svd(M, full_matrices=False)
    return U @ V


def clustered_Q(N, n, g):
    """One node per neuron, random positive loadings, orthonormal columns: the exact embedding of Fact 1."""
    Q = torch.zeros(N, n)
    Q[torch.arange(N), torch.arange(N) % n] = 0.5 + torch.rand(N, generator=g)
    return Q / Q.norm(dim=0)


def mixed_Q(N, n, deg, g):
    a = math.radians(deg)
    return polar(math.cos(a) * clustered_Q(N, n, g) + math.sin(a) * random_orthonormal(1, N, n, g, "cpu")[0])


def io(n, dev="cpu"):
    w_in, w_out = torch.zeros(n, 6, device=dev), torch.zeros(2, n, device=dev)
    w_in[:6] = torch.eye(6, device=dev)
    w_out[0, 6] = w_out[1, 7] = 1.0
    return w_in, w_out


def embed(w, Q):
    w_in, w_out = io(w.shape[-1], w.device)
    Qt = Q.transpose(-1, -2)
    return {"W_rec": Q @ w @ Qt, "W_in": Q @ w_in, "W_out": w_out @ Qt}


def template(family):
    """(allowed 0/1, sign) masks for E1. The families differ only in where context may inhibit."""
    A, S = torch.zeros(12, 12), torch.zeros(12, 12)
    A[:2, :2] = 1
    for i, j in ((2, 3), (4, 5)):
        A[i, j] = A[j, i] = 1
    for s, r in zip(SENS, RELAY):
        A[r, s] = S[r, s] = 1
        ctx = 1 if s < 4 else 0                       # the context in which this feature is irrelevant
        if family in ("early", "hybrid"):
            A[s, ctx], S[s, ctx] = 1, -1
        if family in ("late", "hybrid"):
            A[r, ctx], S[r, ctx] = 1, -1
    A[6:8, 6:8] = 1
    A[6:8, 8:12] = 1
    return A, S


def project(w, A, S):
    w = w * A
    return torch.where((S != 0) & (w * S < 0), torch.zeros_like(w), w)


def start_e1(family, g, jitter=1.0):
    w = torch.zeros(12, 12)
    w[:8, :8] = el.planted_circuit("cpu")["W_rec"][0]
    w[6:8, 2:6] = 0
    rho = {"early": 1.0, "late": 0.0}.get(family)
    rho = torch.rand(1, generator=g).item() if rho is None else rho
    for s, r in zip(SENS, RELAY):
        ctx = 1 if s < 4 else 0
        w[r, s] = 1.0
        w[s, ctx], w[r, ctx] = -1.6 * rho, -1.6 * (1 - rho)
        w[6 if s in (2, 4) else 7, r] = 1.5
    A, S = template(family)
    return project(w * (1 + 0.3 * jitter * torch.randn(12, 12, generator=g)) + 0.05 * jitter * torch.randn(12, 12, generator=g), A, S)


def start_e2(g):
    h = el.planted_circuit("cpu")["W_rec"][0]
    return h * (1 + 0.3 * torch.randn(8, 8, generator=g)) + 0.05 * torch.randn(8, 8, generator=g)


def train(w0, Q, A, S, steps, seed, dev, lr=5e-3, bs=128, log=print):
    """Train B node circuits (B,n,n) through their full RNN embeddings, on the reproduction's task and loss."""
    w = w0.to(dev).clone().requires_grad_(True)
    Q, A, S = Q.to(dev), A.to(dev), S.to(dev)
    g = generator(seed, dev)
    u, z, _ = task.make_trials(len(w), 25, g, dev)
    mask, opt = task.loss_mask(dev), torch.optim.Adam([w], lr=lr)
    for t in range(steps):
        idx = torch.randint(u.shape[1], (bs,), generator=g, device=dev)
        P = embed(w, Q)
        y = rnn.simulate(P["W_rec"], P["W_in"], u[:, idx], 0.2, NOISE, g)
        mse = (((torch.einsum("bktn,bon->bkto", y, P["W_out"]) - z[idx]) ** 2) * mask[:, None]).mean((1, 2, 3))
        opt.zero_grad(set_to_none=True)
        (mse + 0.05 * (y ** 2).mean((1, 2, 3))).sum().backward()
        with torch.no_grad():                          # clip per network, so one cannot disturb another
            w.grad.nan_to_num_(0.0)
            w.grad.mul_((1 / w.grad.norm(dim=(1, 2), keepdim=True).clamp_min(1e-9)).clamp_max(1.0))
            opt.step()
            w.copy_(project(w, A, S))
        if t % 500 == 0 or t == steps - 1:
            log(f"  plant step {t}: median mse {mse.median().item():.4f}")
    return w.detach()


def slope_ratio(d_motion, d_colour, cond):
    """|irrelevant / relevant| stimulus slope, averaged over motion and colour. Inputs (B, K, T)."""
    ctx, mc, cc = cond
    on = slice(task.STIM_ON + 1, None)
    s = lambda d, c, k: (d[:, :, on].mean(2)[:, ctx == k] * c[ctx == k]).sum(1) / (c[ctx == k] ** 2).sum()
    irr = s(d_motion, mc, 1).abs() + s(d_colour, cc, 0).abs()
    return irr / (s(d_motion, mc, 0).abs() + s(d_colour, cc, 1).abs()).clamp_min(1e-9)


@torch.no_grad()
def check(w, Q, seed, dev, repeats=10):
    """Accuracy and true suppression ratio (sensory nodes) on fresh trials."""
    g = generator(seed, dev)
    P = embed(w, Q)
    u, z, cond = task.make_trials(len(w), repeats, g, dev)
    y = rnn.simulate(P["W_rec"], P["W_in"], u, 0.2, NOISE, g)
    zh = torch.einsum("bktn,bon->bkto", y, P["W_out"])
    acc = (task.choice_right(zh) == task.choice_right(z[None])).float().mean(1)
    x = y @ Q[:, None]
    return acc, slope_ratio(x[..., 2] - x[..., 3], x[..., 4] - x[..., 5], cond)
