"""Post-hoc checks on the finished run. They explain results; they do not change any criterion or status.

Everything here was designed AFTER seeing the results, so treat it as exploratory.
Reads saved weights only (no training):  .venv/bin/python experiments/diagnostics.py  -> results/diagnostics.json
"""
import os
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
import numpy as np
import torch
from scipy.stats import mannwhitneyu

from unify import common, exp_latent as el, latent, rnn, task
from unify.common import corr, generator

torch.set_num_threads(2)
RES, S = os.path.join(ROOT, "results"), rnn.noise_scale(.2, .15, "code")
med = lambda x: float(np.median(np.asarray(x)))


def load(name, dev):
    return torch.load(os.path.join(RES, "checkpoints", "code", name + ".pt"), map_location=dev, weights_only=True)["params"]


@torch.no_grad()
def failed_networks(dev, m):
    """C1: what do the excluded networks do? Compare with 'add motion and colour, ignore the cue'."""
    P, g = load("rnn", dev), generator(11, dev)
    u, z, c = task.make_trials(1, 10, g, dev)
    p = el.behaviour(P, u.expand(24, -1, -1, -1), c, .2, S, g)
    motion = lambda q, k: q[:, k, 3:].mean((1, 2)) - q[:, k, :3].mean((1, 2))
    colour = lambda q, k: q[:, k, :, 3:].mean((1, 2)) - q[:, k, :, :3].mean((1, 2))
    keep = torch.zeros(24, dtype=torch.bool, device=dev)
    keep[m["included"]] = True
    out = {}
    for lab, s in (("included", keep), ("excluded", ~keep)):
        q = p[s]
        out[lab] = dict(n=int(s.sum()), sensitivity_to_relevant=((motion(q, 0) + colour(q, 1)) / 2).mean().item(),
                        sensitivity_to_irrelevant=((colour(q, 0) + motion(q, 1)) / 2).mean().item(),
                        behaviour_change_between_contexts=(q[:, 0] - q[:, 1]).abs().mean().item())
        r2 = np.array(m["task_r2_per_net"])[s.cpu().numpy()]
        out[lab].update(task_r2_mean=r2.mean(), task_r2_min=r2.min(), task_r2_max=r2.max(), pc8=np.array(m["pc8_variance_per_net"])[s.cpu().numpy()].mean())
    v = torch.tensor(task.COHERENCES)
    s = torch.sign((v[:, None] + v[None]).round(decimals=3))
    out["context_blind_adder_accuracy"] = (((s == torch.sign(v)[:, None]).float() + 0.5 * (s == 0)).mean()).item()
    return out


@torch.no_grad()
def noise_ceiling(dev):
    """C3: how much of the noisy activity could ANY noise-free model predict?"""
    P, g = torch.load(os.path.join(RES, "latent_models_code.pt"), map_location=dev, weights_only=True)["rnn"], generator(12, dev)
    u, _, _ = task.make_trials(16, 2, g, dev)
    y, c = rnn.simulate(P["W_rec"], P["W_in"], u, .2, S, g), rnn.simulate(P["W_rec"], P["W_in"], u, .2, 0., g)
    y2 = rnn.simulate(P["W_rec"], P["W_in"], u, .2, S, g)
    var = ((y - y.mean((1, 2), keepdim=True)) ** 2).sum((1, 2, 3))
    r = lambda a: (1 - ((y - a) ** 2).sum((1, 2, 3)) / var).mean().item()
    return dict(r2_of_true_rnn_without_noise=r(c), r2_of_true_rnn_with_independent_noise=r(y2))


def perturbation_specificity(a):
    """C8, C9: rank each patterned effect among that network's own controls."""
    out = {}
    for n, sg in (("ctx", 1), ("sens", -1)):
        e = sg * a[f"code__{n}_dose_rnn"][:, -1]
        for k in ("random", "within"):
            c = sg * a[f"code__{n}_ctl_{k}"]
            pct = (c < e[:, None]).mean(1)
            out[f"{n}_vs_{k}"] = dict(median_percentile=med(pct), nets_above_95th=int((pct >= .95).sum()), n=len(e), control_median=med(c), effect_median=med(e))
    return out


def motif_detail(m):
    k = np.array(m["key_weights"])
    names = [f"{latent.NODES[j]} -> {latent.NODES[i]}" for i, j in el.INHIBIT + el.EXCITE]
    ok = np.concatenate([k[:, :4] < 0, k[:, 4:] > 0], 1)
    return dict(fraction_correct_sign={n: v for n, v in zip(names, ok.mean(0))}, mean_weight={n: v for n, v in zip(names, k.mean(0))},
                nets_with_n_of_8_correct={int(i): int((ok.sum(1) == i).sum()) for i in range(9)})


@torch.no_grad()
def matched_shuffles(dev, a):
    """C12: does the result survive if only shuffled circuits that DO the task are kept?"""
    P = load("shuffled", dev)
    M = P["w_rec"].shape[0]
    w_in, w_out = latent.expand(P)
    g = generator(13, dev)
    u, z, c = task.make_trials(1, 2, g, dev)
    right = task.choice_right(z[None])
    acc = []
    for s in range(0, M, 200):
        x = rnn.simulate(P["w_rec"][s:s + 200], w_in[s:s + 200], u.expand(min(200, M - s), -1, -1, -1), .2, S, g)
        acc.append((task.choice_right(torch.einsum("bktn,bon->bkto", x, w_out[s:s + 200])) == right).float().mean(1))
    acc = torch.cat(acc).reshape(-1, 100).cpu().numpy()
    cs, co = a["code__corr_shuffled"], a["code__corr_original"]
    good = acc >= .9
    use = [i for i in range(len(cs)) if good[i].sum() >= 5]
    pv = [float(mannwhitneyu(cs[i][good[i]], co[i], alternative="less").pvalue) for i in use]
    return dict(shuffled_accuracy_median=med(acc), frac_shuffled_accurate=good.mean(), corr_accurate_shuffles_mean=cs[good].mean() if good.any() else None,
                corr_all_shuffles_mean=cs.mean(), corr_original_mean=co.mean(), nets_testable=len(use), nets_significant=int(sum(p < .05 for p in pv)))


@torch.no_grad()
def planted(dev, a):
    """C0: is the weight error where the data cannot see it?"""
    C, w, wh = el.planted_circuit(dev), torch.tensor(a["code__planted_w"], device=dev), torch.tensor(a["code__planted_w_hat"], device=dev)
    P, g = load("planted", dev), generator(14, dev)
    all_corr = el._flat_corr(P["w_rec"], w[None])
    e = wh - w
    u, _, cond = task.make_trials(1, 5, g, dev)
    x = rnn.simulate(C["W_rec"], C["W_in"], u, .2, S, g)[0]
    drive = x @ w.T + (u[0] @ C["W_in"][0].T)
    out = dict(slope_fit_on_true=((wh * w).sum() / (w * w).sum()).item(), rms_error=(e ** 2).mean().sqrt().item(), rms_true=(w ** 2).mean().sqrt().item(),
               corr_nonzero_entries=corr(wh[w != 0], w[w != 0]).item(), sign_agreement_nonzero=((wh * w)[w != 0] > 0).float().mean().item(),
               rms_error_on_true_zeros=e[w == 0].pow(2).mean().sqrt().item(), corr_over_100_fits_max=all_corr.max().item(), corr_over_100_fits_median=all_corr.median().item(),
               node_active_fraction={n: v for n, v in zip(latent.NODES, (drive > 0).float().mean((0, 1)).tolist())},
               error_rms_into_node={n: v for n, v in zip(latent.NODES, e.pow(2).mean(1).sqrt().tolist())})
    # drive error the weights cause while the receiving node is active, against random errors of equal size per row
    def eff(d):
        return torch.stack([((x @ d[i])[drive[:, :, i] > 0]).pow(2).mean() for i in range(8)]).mean().sqrt().item()
    rnd = [eff((lambda r: r / r.norm(dim=1, keepdim=True) * e.norm(dim=1, keepdim=True))(torch.randn(8, 8, generator=g, device=dev))) for _ in range(200)]
    out.update(drive_error=eff(e), drive_error_random_same_size_median=med(rnd), drive_true=eff(w))
    X = x.reshape(-1, 8)
    ev = torch.linalg.eigvalsh(torch.cov(X.T))
    out["activity_covariance_eigenvalues"] = ev
    # behaviour of the recovered circuit, and the perturbation predictions it makes
    w_in, w_out = latent.expand(P)
    b = int((P["w_rec"] - wh).abs().sum((1, 2)).argmin())
    H = {"W_rec": wh[None], "W_in": w_in[b:b + 1], "W_out": w_out[b:b + 1]}
    ub, _, cb = task.make_trials(1, 20, g, dev)
    base = {k: el.behaviour(v, ub, cb, .2, S, g) for k, v in (("true", C), ("fit", H))}
    out["behaviour_grid_corr"] = corr(base["true"].flatten(), base["fit"].flatten()).item()
    for n, pairs, f in (("ctx", [(4, 0), (5, 0)], el.colour_sensitivity), ("sens", [(6, 4)], lambda q: q[:, 1].mean((1, 2)))):
        for k, v in (("true", C), ("fit", H)):
            W = v["W_rec"].clone()
            for i, j in pairs:
                W[0, i, j] = 0
            out[f"{n}_removal_effect_{k}"] = (f(el.behaviour({**v, "W_rec": W}, ub, cb, .2, S, g)) - f(base[k])).item()
    # how well can the TRUE circuit score, given independent noise?
    Cl = {"w_rec": C["W_rec"][:, None], "w_in": C["W_in"][:, None], "w_out": C["W_out"][:, None]}
    y = x[None] + 0.0
    x2 = rnn.simulate(C["W_rec"], C["W_in"], u, .2, S, g)
    noise_var = 50 * .02 ** 2 * y[..., 0].numel()
    out["r2_ceiling_true_circuit"] = (1 - (((y - x2) ** 2).sum() + noise_var) / (((y - y.mean((1, 2), keepdim=True)) ** 2).sum() + noise_var)).item()
    return out


if __name__ == "__main__":
    dev = torch.device("cpu")
    m = common.load_json(os.path.join(RES, "latent_code.json"))["variants"]["code"]
    with np.load(os.path.join(RES, "latent_code.npz")) as z:
        a = {k: z[k] for k in z.files if "planted" in k or "ctl" in k or "dose" in k or "corr_" in k}
    out = dict(C1_failed_networks=failed_networks(dev, m), C3_noise_ceiling=noise_ceiling(dev), C5_motif_detail=motif_detail(m),
               C8_C9_specificity=perturbation_specificity(a), C12_matched_shuffles=matched_shuffles(dev, a), C0_planted=planted(dev, a))
    common.save_json(os.path.join(RES, "diagnostics.json"), out)
