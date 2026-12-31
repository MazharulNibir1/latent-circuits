"""Post-hoc (exploratory): why is the planted circuit recovered at r = 0.91 rather than ~1?

Refits the same planted data under three changes, 10 starts each:
    truth_start      start AT the true circuit, original settings. Does fitting move away from it?
    no_decay         random starts, weight decay 0.
    no_decay_truth   both.
If fits that start at the truth drift to the same biased answer, the objective is biased, not the search.
Writes results/planted_refit.json. Does not alter C0.
"""
import os
import sys
import tempfile

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
import torch

from unify import common, exp_latent as el, latent, rnn, task
from unify.checkpoint import Store
from unify.common import corr, generator, random_orthonormal

M = 10


def true_start(C, Q, dev, gen):
    """Parameters at the planted solution, tiny jitter. B solves cayley(B)[:, :8] = Q."""
    N = Q.shape[0]
    full = torch.linalg.qr(torch.cat([Q, torch.randn(N, N - 8, generator=gen, device=dev)], 1).double())[0]
    full[:, :8] = Q.double()
    if torch.linalg.det(full) < 0:
        full[:, -1] *= -1                       # the Cayley transform reaches rotations only
    I = torch.eye(N, device=dev, dtype=torch.float64)
    A = torch.linalg.solve(full + I, full - I)
    B = ((A - A.T) / 4).float()
    P = {"B": B, "w_rec": C["W_rec"][0], "w_in": torch.ones(6, device=dev), "w_out": torch.ones(2, device=dev)}
    return {k: v.expand(M, *v.shape) + 1e-3 * torch.randn(M, *v.shape, generator=gen, device=dev) for k, v in P.items()}


def main():
    dev = common.device()
    cfg = common.load_json(os.path.join(ROOT, "configs", "latent.json"))
    f0 = {**cfg["fit"], "noise_rule": "code"}
    s = rnn.noise_scale(f0["alpha"], f0["sigma_rec"], "code")
    g = generator(cfg["seed"] + 1000, dev)                       # same seed, hence same circuit, Q and data, as C0
    C, Q = el.planted_circuit(dev), random_orthonormal(1, 50, 8, g, dev)

    def data(rep):
        u, _, _ = task.make_trials(1, rep, g, dev)
        x = rnn.simulate(C["W_rec"], C["W_in"], u, f0["alpha"], s, g)
        y = torch.einsum("bktn,bNn->bktN", x, Q)
        return u, y + cfg["planted_obs_noise"] * torch.randn(y.shape, generator=g, device=dev), torch.einsum("bktn,bon->bkto", x, C["W_out"])

    D = data(cfg["fit_repeats"])
    u, y, _ = data(cfg["eval_repeats"])
    start = true_start(C, Q[0], dev, generator(1, dev))
    assert (latent.cayley(start["B"], 8)[0] - Q[0]).abs().max() < 0.05
    w, out = C["W_rec"][0], {}
    for name, truth, wd in (("truth_start", True, 1e-3), ("no_decay", False, 0.0), ("no_decay_truth", True, 0.0)):
        gen, f = generator(2, dev), {**f0, "weight_decay": wd}
        with tempfile.TemporaryDirectory() as tmp:
            store = None
            if truth:                                            # hand the start point to latent.fit as an epoch-0 checkpoint
                q = {k: v.clone().requires_grad_(True) for k, v in start.items()}
                store = Store(tmp, "x", every=10 ** 9)
                store.save("fit", epoch=0, params=start, opt=torch.optim.Adam(q.values(), lr=f["lr"], weight_decay=wd).state_dict(), rng=gen.get_state())
            fit = latent.fit(*D, M, f, gen, log=lambda t: print(name, t, flush=True), store=store)
        r2 = latent.evaluate(fit, u, y, f, gen)[0]
        W = fit["w_rec"][0]
        c, b = el._flat_corr(W, w[None]), int(r2.argmax())
        out[name] = dict(weight_decay=wd, starts_at_truth=truth, corr_best=c[b], corr_all=c, r2_best=r2[b], r2_all=r2,
                         slope=(W * w).sum((1, 2)) / (w * w).sum(), rms_error_on_true_zeros=(W[:, w == 0] ** 2).mean(1).sqrt())
        common.save_json(os.path.join(ROOT, "results", "planted_refit.json"), out)
    true = {"w_rec": C["W_rec"][:, None], "w_in": C["W_in"][:, None], "w_out": C["W_out"][:, None], "Q": Q[:, None]}
    out["true_circuit_r2"] = latent.evaluate(true, u, y, f0, generator(3, dev))[0, 0]
    common.save_json(os.path.join(ROOT, "results", "planted_refit.json"), out)
    print("done", flush=True)


if __name__ == "__main__":
    main()
