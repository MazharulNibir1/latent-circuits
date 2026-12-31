"""latent.fit generalised for two controls: more nodes with known masks (E1), and a given nonlinearity G_Q (E2).
With default arguments it reproduces the reproduction's latent.fit (tested)."""
import paths  # noqa: F401
import torch
from unify import latent, rnn


def simulate(w, w_in, u, a, s, g, Qstar=None):
    if Qstar is None:
        return rnn.simulate(w, w_in, u, a, s, g)
    B, K, T, _ = u.shape
    drive = (u.reshape(B, K * T, -1) @ w_in.transpose(1, 2)).reshape(B, K, T, -1)
    if s:
        drive = drive + s * torch.randn(drive.shape, generator=g, device=u.device)
    x, wt, Qt = torch.zeros_like(drive[:, :, 0]), w.transpose(1, 2), Qstar.transpose(1, 2)
    xs = [x]
    for t in range(T - 1):
        x = (1 - a) * x + a * torch.relu((drive[:, :, t] + x @ wt) @ Qt) @ Qstar     # G_Q(v) = Q'[Q v]_+
        xs.append(x)
    return torch.stack(xs, 2)


def expand(P, n, out_nodes):
    M, dev = P["w_in"].shape[0], P["w_in"].device
    w_in = torch.cat([torch.diag_embed(P["w_in"]), torch.zeros(M, n - 6, 6, device=dev)], 1)
    w_out = torch.stack([P["w_out"][:, i, None] * torch.nn.functional.one_hot(torch.tensor(o, device=dev), n) for i, o in enumerate(out_nodes)], 1)
    return w_in, w_out


def fit(u, y, z, F, cfg, g, n=8, out_nodes=(6, 7), mask=None, Qstar=None, log=print):
    """mask (n,n): allowed latent weights. Qstar (R,N,n): use G_Q* as the latent nonlinearity."""
    R, K, T, N = y.shape
    dev, bs, a = y.device, cfg["batch_size"], cfg["alpha"]
    s = rnn.noise_scale(a, cfg["sigma_rec"], cfg["noise_rule"])
    P = latent.init(R * F, N, n, g, dev)
    mask = torch.ones(n, n, device=dev) if mask is None else mask.to(dev)
    qs = None if Qstar is None else Qstar.repeat_interleave(F, 0)
    opt = torch.optim.Adam(P.values(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    for ep in range(cfg["epochs"]):
        perm = torch.randperm(K, generator=g, device=dev)
        for b in range(0, K, bs):
            idx = perm[b:b + bs]
            k = len(idx)
            w_in, w_out = expand(P, n, out_nodes)
            x = simulate(P["w_rec"] * mask, w_in, u[:, idx].repeat_interleave(F, 0), a, s, g, qs)
            Q = latent.cayley(P["B"], n)
            xf, yb = x.reshape(R, F, k * T, n), y[:, idx].reshape(R, k * T, N)
            yx = torch.einsum("rtN,rftn->rfNn", yb, xf)
            var = ((yb - yb.mean(1, keepdim=True)) ** 2).sum((1, 2))[:, None]
            sse = (yb ** 2).sum((1, 2))[:, None] - 2 * (Q.reshape(R, F, N, n) * yx).sum((-1, -2)) + (xf ** 2).sum((-1, -2))
            zh = torch.einsum("mktn,mon->mkto", x, w_out).reshape(R, F, k, T, 2)
            loss = ((zh - z[:, None, idx]) ** 2).sum((2, 3, 4)) / (k * T) + cfg["l_y"] * sse / var
            opt.zero_grad(set_to_none=True)
            loss.sum().backward()
            opt.step()
            with torch.no_grad():
                P["w_in"].clamp_min_(0)
                P["w_out"].clamp_min_(0)
        if ep % 50 == 0 or ep == cfg["epochs"] - 1:
            log(f"  fit epoch {ep}: median nmse_y {(sse / var).median().item():.4f}")
    with torch.no_grad():
        w_in, w_out = expand(P, n, out_nodes)
        full = {"w_rec": P["w_rec"] * mask, "w_in": w_in, "w_out": w_out, "Q": latent.cayley(P["B"], n)}
        return {k: v.detach().reshape(R, F, *v.shape[1:]).clone() for k, v in full.items()}


@torch.no_grad()
def evaluate(C, u, y, cfg, g, Qstar=None):
    """r2 between y and Qx, axes (R, F)."""
    s = rnn.noise_scale(cfg["alpha"], cfg["sigma_rec"], cfg["noise_rule"])
    var, out = ((y - y.mean((1, 2), keepdim=True)) ** 2).sum((1, 2, 3)), []
    for f in range(C["w_rec"].shape[1]):
        x = simulate(C["w_rec"][:, f], C["w_in"][:, f], u, cfg["alpha"], s, g, Qstar)
        out.append(1 - ((y - x @ C["Q"][:, f].transpose(1, 2)[:, None]) ** 2).sum((1, 2, 3)) / var)
    return torch.stack(out, 1)
