"""Latent circuit inference (primary paper Eqs 1-3, 7-9; described in the review's
'Latent circuits in heterogeneous networks').

Find Q (orthonormal, N x n), w_rec, w_in, w_out so that
    x_{t+1} = (1 - a) x_t + a [ w_rec x_t + w_in u_t + noise ]_+
satisfies  y ~ Q x  and  z ~ w_out x.  The fit sees activity y, inputs u and outputs
z of the target network, never its weights.

Node order: 0 motion ctx, 1 colour ctx, 2 motion R, 3 motion L, 4 red, 5 green,
6 choose right, 7 choose left. Masks on w_in and w_out give nodes this identity.
"""
import torch

from . import rnn
from .checkpoint import restore_loop, save_loop

NODES = ["ctx motion", "ctx colour", "motion R", "motion L", "red", "green", "choice R", "choice L"]


def cayley(B, n):
    """Orthonormal N x n matrix from any square B:  Q = (I + A)(I - A)^-1 [:, :n], A = B - B^T."""
    A = B - B.transpose(-1, -2)
    I = torch.eye(B.shape[-1], device=B.device, dtype=B.dtype)
    # solve on the right: Q = (I + A)(I - A)^-1. The two factors commute.
    return torch.linalg.solve(I - A, (I + A)[..., :, :n].expand(*A.shape[:-1], n))


def init(M, N, n, gen, dev):
    """M random starting points for one or more target networks."""
    r = lambda *s: torch.rand(*s, generator=gen, device=dev)
    P = {
        "B": r(M, N, N),
        # uniform, zero mean, s.d. 1/n
        "w_rec": (r(M, n, n) - 0.5) * 12 ** 0.5 / n,
        # positive diagonal entries as in the released code (mean 0.2, s.d. 0.1)
        "w_in": (0.2 + 0.1 * torch.randn(M, 6, generator=gen, device=dev)).clamp_min(0.01),
        "w_out": (0.2 + 0.1 * torch.randn(M, 2, generator=gen, device=dev)).clamp_min(0.01),
    }
    return {k: v.requires_grad_(True) for k, v in P.items()}


def expand(P, n=8):
    """Full w_in (M, n, 6) and w_out (M, 2, n) from their free diagonal entries."""
    M, dev = P["w_in"].shape[0], P["w_in"].device
    w_in = torch.cat([torch.diag_embed(P["w_in"]), torch.zeros(M, n - 6, 6, device=dev)], 1)
    w_out = torch.cat([torch.zeros(M, 2, n - 2, device=dev), torch.diag_embed(P["w_out"])], 2)
    return w_in, w_out


def fit(u, y, z, inits, cfg, gen, trial_perm=None, log=print, store=None, name="fit"):
    """Fit `inits` circuits to each target network.

    u (R,K,T,6), y (R,K,T,N), z (R,K,T,2). Returns parameters with axes (R, inits, ...).
    trial_perm (R, inits, K), optional: gives each fit responses y taken from other
    trials while leaving u and z intact (the permutation control).

    loss = sum (z - w_out x)^2 / (K T) + l_y * |y - Qx|^2 / |y - mean(y)|^2
    as in the released code. For orthonormal Q,
        |y - Qx|^2 = |y|^2 - 2 tr(Q^T y^T x) + |x|^2 ,
    so y^T x is all we need and Qx is never formed: this is what makes thousands of
    simultaneous fits cheap (tested against the direct formula).
    """
    R, K, T, N = y.shape
    dev, n, F, bs = y.device, cfg["n"], inits, cfg["batch_size"]
    P = init(R * F, N, n, gen, dev)
    opt = torch.optim.Adam(P.values(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    a, s = cfg["alpha"], rnn.noise_scale(cfg["alpha"], cfg["sigma_rec"], cfg["noise_rule"])
    rows = torch.arange(R, device=dev)[:, None, None]
    first, _ = restore_loop(store, name, P, opt, gen)
    if first:
        log(f"  {name}: resumed after {first} epochs")
    for ep in range(first, cfg["epochs"]):
        perm = torch.randperm(K, generator=gen, device=dev)
        for b in range(0, K, bs):
            idx = perm[b:b + bs]
            k = len(idx)
            w_in, w_out = expand(P, n)
            ub = u[:, idx].repeat_interleave(F, 0)
            x = rnn.simulate(P["w_rec"], w_in, ub, a, s, gen)                  # (RF,k,T,n)
            Q = cayley(P["B"], n)                                              # (RF,N,n)
            xf = x.reshape(R, F, k * T, n)
            if trial_perm is None:
                yb = y[:, idx].reshape(R, 1, k * T, N)
                yx = torch.einsum("rtN,rftn->rfNn", yb[:, 0], xf)
            else:
                yb = y[rows, trial_perm[:, :, idx]].reshape(R, F, k * T, N)
                yx = yb.transpose(-1, -2) @ xf
            yy = (yb ** 2).sum((-1, -2))
            var = ((yb - yb.mean(-2, keepdim=True)) ** 2).sum((-1, -2))
            sse = yy - 2 * (Q.reshape(R, F, N, n) * yx).sum((-1, -2)) + (xf ** 2).sum((-1, -2))
            zh = torch.einsum("mktn,mon->mkto", x, w_out).reshape(R, F, k, T, 2)
            mse_z = ((zh - z[:, None, idx]) ** 2).sum((2, 3, 4)) / (k * T)
            loss = mse_z + cfg["l_y"] * sse / var
            opt.zero_grad(set_to_none=True)
            loss.sum().backward()
            opt.step()
            with torch.no_grad():
                P["w_in"].clamp_min_(0)
                P["w_out"].clamp_min_(0)
        if ep % 50 == 0 or ep == cfg["epochs"] - 1:
            log(f"  latent epoch {ep}: median nmse_y {(sse / var).median().item():.4f}  mse_z {mse_z.median().item():.4f}")
        save_loop(store, name, ep + 1, cfg["epochs"], P, opt, gen)
    with torch.no_grad():
        w_in, w_out = expand(P, n)
        full = {"w_rec": P["w_rec"], "w_in": w_in, "w_out": w_out, "Q": cayley(P["B"], n)}
        return {k: v.detach().reshape(R, F, *v.shape[1:]).clone() for k, v in full.items()}


@torch.no_grad()
def evaluate(C, u, y, cfg, gen, noise=True):
    """r2 between y and Qx on trials (u, y) for circuits C with axes (R, F, ...)."""
    R, F = C["w_rec"].shape[:2]
    s = rnn.noise_scale(cfg["alpha"], cfg["sigma_rec"], cfg["noise_rule"]) if noise else 0.0
    var = ((y - y.mean((1, 2), keepdim=True)) ** 2).sum((1, 2, 3))
    out = []
    for f in range(F):
        x = rnn.simulate(C["w_rec"][:, f], C["w_in"][:, f], u, cfg["alpha"], s, gen)
        out.append(1 - ((y - torch.einsum("bktn,bNn->bktN", x, C["Q"][:, f])) ** 2).sum((1, 2, 3)) / var)
    return torch.stack(out, 1)


def conjugate(W, Q):
    """Q^T W Q, the target network's connectivity seen in the latent basis (Eq. 5)."""
    return Q.transpose(-1, -2) @ W @ Q


def perturbation(Q, dw):
    """Map a latent connectivity change dw (post, pre) to the RNN: Q dw Q^T (Eq. 23)."""
    return Q @ dw @ Q.transpose(-1, -2)
