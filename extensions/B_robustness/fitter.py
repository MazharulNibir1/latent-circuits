"""Latent-circuit fitting with a hand-written backward pass, plus the relaxed embedding.

Same model, loss, starting points and optimiser as the reproduction's `latent.fit`; only the gradient code differs (it
is checked against autograd in the tests). It also lets learning rate, l_y and lambda differ between recordings.

Embeddings
  "orth" : y ~ Q x, Q'Q = I (published model, Cayley transform).
  "relax": y ~ C x, C = Q (I + S) with columns scaled to length 1. S starts at 0, i.e. at the published model.
           Penalty: lam * (M/2) * sum_{i<j} (c_i'c_j)^2, M = recorded neurons.
"""
import torch

from unify import latent, rnn


def rollout(W, D, a):
    """x_{t+1} = (1-a) x_t + a relu(D_t + W x_t), x_0 = 0. Time-first: D (T,B,k,n). Returns X and the ReLU inputs H."""
    X, H, Wt = torch.zeros_like(D), torch.zeros_like(D), W.transpose(1, 2)
    for t in range(D.shape[0] - 1):
        torch.baddbmm(D[t], X[t], Wt, out=H[t])
        torch.lerp(X[t], H[t].relu(), a, out=X[t + 1])
    return X, H


def backprop(W, X, H, G, a):
    """Given G = dLoss/dX with X treated as free, return dLoss/dW and dLoss/dD."""
    P = torch.zeros_like(X)
    mask = (H > 0).to(X.dtype).mul_(a)
    lam = G[-1].clone()
    for t in range(X.shape[0] - 2, -1, -1):
        torch.mul(lam, mask[t], out=P[t])
        lam = torch.baddbmm(torch.add(G[t], lam, alpha=1 - a), P[t], W)
    f = lambda Z: Z.transpose(0, 1).flatten(1, 2)
    return f(P).transpose(1, 2) @ f(X), P


def embedding(p, n, kind):
    """Returns the embedding (B,M,n) and its Gram matrix (B,n,n), or None for the orthonormal case."""
    Q = latent.cayley(p["B"], n)
    if kind == "orth":
        return Q, None
    L = torch.eye(n, device=Q.device, dtype=Q.dtype) + p["S"]
    L = L / L.norm(dim=1, keepdim=True)
    return Q @ L, L.transpose(1, 2) @ L


def loss_and_grads(p, u, y, z, F, cfg, kind, l_y, lam, noise=None):
    """u (R,k,T,6), y (R,k,T,M), z (R,k,T,2); p has leading axis R*F. noise (T,R*F,k,n), overwritten.
    Returns per-fit mse_z and nmse_y, and gradients of sum(mse_z + l_y nmse_y + penalty)."""
    R, k, T, M = y.shape
    n, a, B = cfg["n"], cfg["alpha"], R * F
    drive = torch.zeros(T, B, k, n, device=y.device, dtype=y.dtype) if noise is None else noise
    ub = u.permute(2, 0, 1, 3).repeat_interleave(F, 1)                               # (T,B,k,6)
    drive[..., :6] += ub * p["w_in"].detach()[:, None]
    W = p["w_rec"].detach()
    X, H = rollout(W, drive, a)
    C, K = embedding(p, n, kind)
    Cd = C.detach()
    xf = X.transpose(0, 1).flatten(1, 2)                                             # (B,Tk,n), order (t,k)
    yt = y.transpose(1, 2).flatten(1, 2)                                             # (R,Tk,M), same order
    yx = (yt.transpose(1, 2) @ xf.reshape(R, F, k * T, n).permute(0, 2, 1, 3).flatten(2)).reshape(R, M, F, n)
    yx = yx.permute(0, 2, 1, 3).flatten(0, 1)                                        # (B,M,n)
    yy = (yt ** 2).sum((1, 2)).repeat_interleave(F)
    var = ((yt - yt.mean(1, keepdim=True)) ** 2).sum((1, 2)).repeat_interleave(F)
    XX = None if K is None else xf.transpose(1, 2) @ xf
    xKx = (xf ** 2).sum((1, 2)) if K is None else (XX * K.detach()).sum((1, 2))
    sse = yy - 2 * (Cd * yx).sum((1, 2)) + xKx
    wo, zb = p["w_out"].detach(), z.permute(2, 0, 1, 3).repeat_interleave(F, 1)
    ez = X[..., n - 2:] * wo[:, None] - zb
    mse_z = (ez ** 2).sum((0, 2, 3)) / (k * T)
    c = l_y / var                                                                    # weight of the response error
    yC = (yt @ Cd.reshape(R, F, M, n).permute(0, 2, 1, 3).flatten(2)).reshape(R, T, k, F, n)
    G = 2 * c[:, None, None] * ((X if K is None else X @ K.detach()) - yC.permute(1, 0, 3, 2, 4).flatten(1, 2))
    G[..., n - 2:] += 2 / (k * T) * ez * wo[:, None]
    gW, P = backprop(W, X, H, G, a)
    s = (-2 * c[:, None, None] * yx * C).sum()
    names = ["B"]
    if K is not None:
        names.append("S")
        off = K - torch.diag_embed(torch.diagonal(K, dim1=1, dim2=2))
        s = s + (c[:, None, None] * XX * K).sum() + (lam * M / 4 * (off ** 2).sum((1, 2))).sum()
    g = dict(zip(names, torch.autograd.grad(s, [p[q] for q in names])))
    g.update(w_rec=gW, w_in=(P[..., :6] * ub).sum((0, 2)), w_out=2 / (k * T) * (ez * X[..., n - 2:]).sum((0, 2)))
    return mse_z, sse / var, g


class Adam:
    """torch.optim.Adam (L2 weight decay) with one learning rate per fit."""

    def __init__(self, p, lr, wd):
        self.p, self.lr, self.wd, self.t = p, lr, wd, 0
        self.m = {k: torch.zeros_like(v) for k, v in p.items()}
        self.v = {k: torch.zeros_like(v) for k, v in p.items()}

    @torch.no_grad()
    def step(self, g):
        self.t += 1
        b1, b2 = 1 - 0.9 ** self.t, 1 - 0.999 ** self.t
        for k, x in self.p.items():
            d = g[k] + self.wd * x
            self.m[k].mul_(0.9).add_(d, alpha=0.1)
            self.v[k].mul_(0.999).addcmul_(d, d, value=0.001)
            lr = self.lr.reshape(-1, *[1] * (x.dim() - 1))
            x.sub_(lr / b1 * self.m[k] / ((self.v[k] / b2).sqrt_().add_(1e-8)))


def fit(u, y, z, F, cfg, steps, seed, kind="orth", lr=None, l_y=None, lam=None, log=print, every=1500):
    """Fit F starts to each of R recordings for a fixed number of gradient steps. lr, l_y, lam: scalars or (R,) tensors.
    Batches are always full: trials are reshuffled when fewer than a batch remain. The same (seed, R, F, M) gives the
    same starts, trial order and latent noise, so arms can be compared pairwise."""
    R, K, T, M = y.shape
    dev, n, B, bs = y.device, cfg["n"], R * F, min(cfg["batch_size"], K)
    vec = lambda v, d: torch.as_tensor(d if v is None else v, dtype=torch.float32, device=dev).expand(R).repeat_interleave(F)
    lr, l_y, lam = vec(lr, cfg["lr"]), vec(l_y, cfg["l_y"]), vec(lam, 0.0)
    gen = torch.Generator(device=dev).manual_seed(seed)
    p = latent.init(B, M, n, gen, dev)
    if kind == "relax":
        p["S"] = torch.zeros(B, n, n, device=dev, requires_grad=True)
    opt, s = Adam(p, lr, cfg["weight_decay"]), rnn.noise_scale(cfg["alpha"], cfg["sigma_rec"], cfg["noise_rule"])
    perm, at = None, K
    for i in range(steps):
        if at + bs > K:
            perm, at = torch.randperm(K, generator=gen, device=dev), 0
        idx = perm[at:at + bs]
        at += bs
        noise = torch.randn(T, B, bs, n, generator=gen, device=dev).mul_(s)
        mz, ny, g = loss_and_grads(p, u[:, idx], y[:, idx], z[:, idx], F, cfg, kind, l_y, lam, noise)
        opt.step(g)
        with torch.no_grad():
            p["w_in"].clamp_min_(0)
            p["w_out"].clamp_min_(0)
        if i % every == 0 or i == steps - 1:
            log(f"    step {i}: median nmse_y {ny.median().item():.4f} mse_z {mz.median().item():.4f}")
    with torch.no_grad():
        w_in, w_out = latent.expand(p, n)
        out = {"w_rec": p["w_rec"], "w_in": w_in, "w_out": w_out, "Q": embedding(p, n, kind)[0]}
        return {k: v.detach().reshape(R, F, *v.shape[1:]).clone() for k, v in out.items()}
