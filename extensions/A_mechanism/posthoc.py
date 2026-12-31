#!/usr/bin/env python
"""EXPLORATORY checks written after seeing the E1/E2 results. They change no verdict in results/summary.json.

  posthoc.py group <name>   simulations for one saved fit file -> results/posthoc_parts/<name>.pt   (CPU, 2 threads)
  posthoc.py extra          follow-ups, including the trained RNNs of the reproduction -> results/posthoc_parts/extra.json
  posthoc.py report         combine parts -> results/posthoc.json
  posthoc.py figures        results/fig_e1_posthoc.png, results/fig_e2_posthoc.png

The saved files hold w_hat and Q_hat but not the six fitted input weights. Those are re-estimated here with w_hat and Q_hat fixed
(6 numbers per circuit); `r2_fit_noisy` next to the saved r2 shows how well that worked. Test trials are fresh draws.
"""
import os
import sys

import paths
import numpy as np
import torch
import analyse as an
import genfit
import planted as pl
from scipy.optimize import linear_sum_assignment
from scipy.stats import spearmanr
from unify import common, exp_latent as el, latent, rnn, task
from unify.common import generator

torch.set_num_threads(2)
RES, cpu = os.path.join(paths.HERE, "results"), torch.device("cpu")
PARTS = os.path.join(RES, "posthoc_parts")
E1 = [f"fit_e1_{f}_{p}" for f in ("early", "late") for p in (0, 1)]
E2 = [f"fit_e2_A_N50_{d}" for d in an.ANGLES]
ARM_B = ["fit_e2_B_N50_45", "fit_e2_B_N50_90"]
load = lambda n: torch.load(os.path.join(RES, n + ".pt"), weights_only=False)
r2 = lambda p, y: 1 - ((y - p) ** 2).sum((1, 2, 3)) / ((y - y.mean((1, 2), keepdim=True)) ** 2).sum((1, 2, 3))
lift = lambda x, Q: x @ Q.transpose(1, 2)[:, None]


def truth(name):
    if "e1" in name:
        _, _, fam, p = name.split("_")
        P, s = load("plant_e1")[fam], slice(int(p) * 10, int(p) * 10 + 10)
        return P["w"][s], P["Q"][s], P["acc"][P["seeds"]][s]
    _, _, arm, N, d = name.split("_")
    P = load("plant_e2")[(arm, int(N[1:]), float(d) if "." in d else int(d))]
    return P["w"], P["Q"], P["acc"]


def calibrate(wh, Qh, W_in, u, y, steps=150):
    """The six positive input weights of each fitted circuit, everything else fixed."""
    v = (Qh.transpose(1, 2) @ W_in)[:, range(6), range(6)].clamp_min(0.05).clone().requires_grad_(True)
    opt, g = torch.optim.Adam([v], lr=0.02), generator(3, cpu)
    full = lambda v: torch.cat([torch.diag_embed(v), torch.zeros(len(v), 2, 6)], 1)
    for _ in range(steps):
        loss = (1 - r2(lift(rnn.simulate(wh, full(v), u, 0.2, pl.NOISE, g), Qh), y)).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            v.clamp_min_(0)
    return full(v.detach())


def group(name):
    S, (w, Q, acc) = load(name), truth(name)
    wh, Qh, g, net = S["w_hat"], S["Q_hat"], generator(4242, cpu), pl.embed(w, Q)
    sim = lambda u: rnn.simulate(net["W_rec"], net["W_in"], u, 0.2, pl.NOISE, g)
    u, _, cond = task.make_trials(len(w), 5, g, cpu)
    y = sim(u)
    out = {"acc": acc, "r2_saved": S["r2"], "agree": S["agree"], "activity_max": y.abs().amax((1, 2, 3))}
    if name in ARM_B:
        return out
    ybar = sum(sim(u) for _ in range(16)) / 16                                   # noise-averaged activity, same inputs
    out["ceil_rerun"], out["ceil_mean"] = r2(sim(u), y), r2(ybar, y)
    psth = 0                                                                    # condition average over 20 other repeats: needs no ground truth
    for _ in range(4):
        uu, _, _ = task.make_trials(len(w), 5, g, cpu)
        psth = psth + sim(uu).reshape(len(w), 5, 72, *y.shape[2:]).mean(1) / 4
    out["ceil_psth"] = r2(psth.repeat(1, 5, 1, 1), y)
    V = torch.linalg.eigh(torch.stack([b.reshape(-1, b.shape[-1]).T @ b.reshape(-1, b.shape[-1]) for b in ybar]))[1][:, :, -8:]
    out["ceil_rank8"] = r2(lift(ybar @ V[:, None], V), y)
    uc, _, _ = task.make_trials(len(w), 1, g, cpu)
    w_in = calibrate(wh, Qh, net["W_in"], uc, sim(uc))
    xs = [rnn.simulate(wh, w_in, u, 0.2, pl.NOISE, g) for _ in range(8)]
    xm = sum(xs) / 8
    out["r2_fit_noisy"], out["r2_fit_mean"], out["r2_fit_vs_mean_activity"] = r2(lift(xs[0], Qh), y), r2(lift(xm, Qh), y), r2(lift(xm, Qh), ybar)
    M = Q.transpose(1, 2) @ Qh                                                  # planted nodes x inferred nodes
    out["M"] = M
    if "e2" in name:
        x_true = [rnn.simulate(w, pl.io(8)[0].expand(len(w), 8, 6), u, 0.2, pl.NOISE, g) for _ in range(8)]
        out["r2_truth_noisy"], out["r2_truth_mean"] = r2(lift(x_true[0], Q), y), r2(lift(sum(x_true) / 8, Q), y)
        a, b = (y @ net["W_rec"].transpose(1, 2)[:, None]), (y @ (Qh @ wh @ Qh.transpose(1, 2)).transpose(1, 2)[:, None])
        out["visited_drive_corr"] = common.corr(a.flatten(1), b.flatten(1))      # recurrent input on states the network visits
        ev = torch.linalg.eigvalsh(torch.stack([torch.cov(v.reshape(-1, 8).T) for v in ybar @ Q[:, None]]))
        out["x_dims_99"] = (ev.flip(1).cumsum(1) / ev.sum(1, keepdim=True) < 0.99).sum(1).float() + 1
        strong = w.abs() > w.abs().flatten(1).median(1).values[:, None, None]
        out["strong_sign_ok"] = ((wh.sign() == w.sign()) & strong).sum((1, 2)) / strong.sum((1, 2))
        ident, best = [], []
        for i in range(len(w)):
            r, c = linear_sum_assignment(-M[i].abs().numpy())
            ident.append(float((r == c).mean()))
            sg = M[i][r, c].sign()
            al = (sg[:, None] * wh[i][c][:, c] * sg[None])
            best.append(common.corr(al.flatten(), w[i].flatten()).item())
        out["nodes_matched_in_place"], out["recovery_aligned"] = torch.tensor(ident), torch.tensor(best)
        rest = (w.sum(0, keepdim=True) - w) / (len(w) - 1)
        out["recovery"], out["average_circuit"] = common.corr(wh.flatten(1), w.flatten(1)), common.corr(rest.flatten(1), w.flatten(1))
        out["recovery_individual"] = common.corr((wh - wh.mean(0)).flatten(1), (w - w.mean(0)).flatten(1))
        return out
    # ---- E1: do real sensory neurons look suppressed in the model's reconstruction? ----
    node = torch.arange(60) % 12
    per = lambda Y, nodes: pl.slope_ratio(*[sum(s * (Y * Q[:, None, None, :, n])[..., node == n].sum(-1) for s, n in zip((1, -1), pair)) for pair in (nodes[:2], nodes[2:])], cond)
    yh = lift(xm, Qh)
    for k, n in (("sensory", pl.SENS), ("relay", pl.RELAY)):
        out[f"ratio_{k}_neurons_actual"], out[f"ratio_{k}_neurons_model"] = per(ybar, n), per(yh, n)
    pr = ybar @ Qh[:, None]
    out["ratio_axis_data"] = pl.slope_ratio(pr[..., 2] - pr[..., 3], pr[..., 4] - pr[..., 5], cond)
    out["ratio_axis_circuit"] = pl.slope_ratio(xm[..., 2] - xm[..., 3], xm[..., 4] - xm[..., 5], cond)
    for k, n in (("sensory", pl.SENS), ("relay", pl.RELAY)):                    # power of each inferred sensory axis on neuron groups
        out[f"axis_own_{k}"] = torch.stack([(Qh[:, node == m, s] ** 2).sum(1) for s, m in zip(pl.SENS, n)], 1).mean(1)
        out[f"axis_all_{k}"] = torch.stack([(Qh[:, torch.isin(node, torch.tensor(n)), s] ** 2).sum(1) for s in pl.SENS], 1).mean(1)
    # ---- E1: perturbations ----
    U, _, cb = task.make_trials(1, 10, g, cpu)
    U = U.expand(len(w), -1, -1, -1)
    beh = lambda dW: el.behaviour({**net, "W_rec": net["W_rec"] + dW}, U, cb, 0.2, pl.NOISE, g)
    base, dw, dt = beh(0), torch.zeros_like(wh), torch.zeros_like(w)
    for i, j in el.INHIBIT:
        dw[:, i, j] = -wh[:, i, j]
        for t in (i, i + 6):                                                     # true context inhibition, on sensory or relay nodes
            dt[:, t, j] = -w[:, t, j]
    dW = latent.perturbation(Qh, dw)
    back = Q.transpose(1, 2) @ dW @ Q                                            # what the patterned change does to planted links
    tgt = [(i + (6 if "late" in name else 0), j) for i, j in el.INHIBIT]
    out["fraction_of_true_inhibition_removed"] = -sum(back[:, i, j] for i, j in tgt) / sum(w[:, i, j] for i, j in tgt)
    out["fraction_inferred_over_true_weight"] = sum(wh[:, i, j] for i, j in el.INHIBIT) / sum(w[:, i, j] for i, j in tgt)
    size = lambda d: d.abs().mean((1, 2, 3))
    out["pred_size"], out["actual_size_saved"] = size(S["pert_pred"]), size(S["pert_actual"])
    dose = {k: beh(k * dW) - base for k in (1, 2, 3, 4, 6)}
    out["actual_size_by_dose"] = torch.stack([size(d) for d in dose.values()], 1)
    out["error_by_dose"] = torch.stack([size(S["pert_pred"] - d) for d in dose.values()], 1)
    true_rm = beh(latent.perturbation(Q, dt)) - base
    out["true_edge_removal_size"], out["error_vs_true_edge_removal"] = size(true_rm), size(S["pert_pred"] - true_rm)
    out["pattern_corr"] = common.corr(S["pert_pred"].flatten(1), S["pert_actual"].flatten(1))
    out["pattern_corr_true_edge"] = common.corr(S["pert_pred"].flatten(1), true_rm.flatten(1))
    irr = lambda d: ((d[:, 0, :, 3:].mean((1, 2)) - d[:, 0, :, :3].mean((1, 2))) + (d[:, 1, 3:].mean((1, 2)) - d[:, 1, :3].mean((1, 2)))) / 2
    out["irrelevant_effect_pred"], out["irrelevant_effect_actual"], out["irrelevant_effect_true_edge"] = irr(S["pert_pred"]), irr(S["pert_actual"]), irr(true_rm)
    out["overall_right_shift_actual"] = S["pert_actual"].mean((1, 2, 3)).abs()
    return out


def suppression(x, Y, Qh, cond):
    """Irrelevant/relevant ratio in the fitted circuit and in the data projected on the same axes."""
    pr = Y @ Qh[:, None]
    f = lambda v: pl.slope_ratio(v[..., 2] - v[..., 3], v[..., 4] - v[..., 5], cond)
    return f(x), f(pr)


def extra():
    """Follow-ups: does the perturbed Late RNN still work, what do visited states determine, and the trained RNNs."""
    out, g = {}, generator(777, cpu)
    for fam in ("early", "late"):
        S, (w, Q, _) = load(f"fit_e1_{fam}_0"), truth(f"fit_e1_{fam}_0")
        net, dw = pl.embed(w, Q), torch.zeros_like(S["w_hat"])
        for i, j in el.INHIBIT:
            dw[:, i, j] = -S["w_hat"][:, i, j]
        u, _, cond = task.make_trials(10, 2, g, cpu)
        d = out[fam] = {}
        for k, dW in (("intact", 0), ("perturbed", latent.perturbation(S["Q_hat"], dw))):
            y = rnn.simulate(net["W_rec"] + dW, net["W_in"], u, 0.2, pl.NOISE, g)
            z = torch.einsum("bkn,bon->bko", y[:, :, -1], net["W_out"])
            x = (y @ Q[:, None])[:, :, -1].mean(1)
            d[k] = {"max_activity": y.abs().amax((1, 2, 3)), "output_right_left": z.mean(1), "end_node_activity": x, "share_right": (z[..., 0] > z[..., 1]).float().mean(1),
                    "exact_ties": (z[..., 0] == z[..., 1]).float().mean(1), "spectral_radius": torch.linalg.eigvals(net["W_rec"] + dW).abs().amax(1)}
    for n in E2:
        S, (w, Q, _) = load(n), truth(n)
        net = pl.embed(w, Q)
        u, _, cond = task.make_trials(len(w), 5, g, cpu)
        Y = [rnn.simulate(net["W_rec"], net["W_in"], u, 0.2, pl.NOISE, g) for _ in range(9)]
        y, ybar = Y[0], sum(Y[1:]) / 8
        X = (ybar @ Q[:, None]).reshape(len(w), -1, 8)
        lam, V = torch.linalg.eigh(X.transpose(1, 2) @ X)
        keep = (lam / lam.sum(1, keepdim=True) > 0.001).float()                  # directions holding over 0.1% of (uncentred) activity
        vis = w @ (V * keep[:, None]) @ V.transpose(1, 2)
        w_in = pl.io(8)[0].expand(len(w), 8, 6)
        xg = sum(genfit.simulate(w, w_in, u, 0.2, pl.NOISE, g, Q) for _ in range(8)) / 8
        uc, _, _ = task.make_trials(len(w), 1, g, cpu)
        wih = calibrate(S["w_hat"], S["Q_hat"], net["W_in"], uc, rnn.simulate(net["W_rec"], net["W_in"], uc, 0.2, pl.NOISE, g))
        xh = sum(rnn.simulate(S["w_hat"], wih, u, 0.2, pl.NOISE, g) for _ in range(4)) / 4
        c, p = suppression(xh, ybar, S["Q_hat"], cond)
        t = (ybar @ Q[:, None])
        out[n] = {"visited_dims": keep.sum(1), "corr_visited_part_with_w": common.corr(vis.flatten(1), w.flatten(1)), "corr_visited_part_with_w_hat": common.corr(vis.flatten(1), S["w_hat"].flatten(1)),
                  "r2_truth_with_true_nonlinearity": r2(lift(xg, Q), y), "ratio_true": pl.slope_ratio(t[..., 2] - t[..., 3], t[..., 4] - t[..., 5], cond), "ratio_circuit": c, "ratio_axis_data": p, "axis_gap": p - c}
    M = torch.load(os.path.join(RES, "..", "..", "..", "results", "latent_models_code.pt"), weights_only=False, map_location="cpu")
    P, C = {k: v.float() for k, v in M["rnn"].items()}, {k: v.float() for k, v in M["circuits_best"].items()}
    R = len(C["w_rec"])
    sim = lambda u: rnn.simulate(P["W_rec"], P["W_in"], u, 0.2, pl.NOISE, g)
    u, _, cond = task.make_trials(R, 5, g, cpu)
    y, ybar = sim(u), sum(sim(u) for _ in range(8)) / 8
    psth = sum(sim(task.make_trials(R, 5, g, cpu)[0]).reshape(R, 5, 72, *y.shape[2:]).mean(1) for _ in range(4)) / 4
    x = sum(rnn.simulate(C["w_rec"], C["w_in"], u, 0.2, pl.NOISE, g) for _ in range(8)) / 8
    c, p = suppression(x, ybar, C["Q"], cond)
    fm, cp = r2(lift(x, C["Q"]), y), r2(psth.repeat(1, 5, 1, 1), y)
    Q2 = C["Q"] ** 2
    out["trained_rnns"] = {"n": R, "ratio_circuit": c, "ratio_axis_data": p, "axis_gap": p - c, "rel_mean_over_psth": fm / cp, "r2_fit_vs_mean_activity": r2(lift(x, C["Q"]), ybar), "ceil_psth": cp,
                           "nodes_per_neuron": (Q2.sum(2) ** 2 / (Q2 ** 2).sum(2)).mean(1), "nodes_per_neuron_weighted": ((Q2.sum(2) ** 2 / (Q2 ** 2).sum(2)) * Q2.sum(2)).sum(1) / Q2.sum((1, 2))}
    r = common.load_json(os.path.join(RES, "..", "..", "..", "results", "latent.json"))
    r = r.get("variants", {}).get("code", r)
    out["trained_rnns"]["agreement_top10"] = r["uniqueness_r_per_net"]
    common.save_json(os.path.join(PARTS, "extra.json"), out)


def within(groups, a, b):
    """Within-angle association of a and b: Spearman per angle, and pooled on within-angle ranks with a permutation p."""
    rk = lambda v: an.rankdata(v) - (len(v) + 1) / 2
    X, Y = [rk(g[a].numpy()) for g in groups], [rk(g[b].numpy()) for g in groups]
    rho = lambda X, Y: float(np.corrcoef(np.concatenate(X), np.concatenate(Y))[0, 1])
    r0, rng = rho(X, Y), np.random.default_rng(0)
    null = [rho([rng.permutation(x) for x in X], Y) for _ in range(4000)]
    return {"per_angle": [float(spearmanr(g[a], g[b])[0]) for g in groups], "pooled": r0, "p": float((np.abs(null) >= abs(r0)).mean())}


def report():
    rng, D, out = np.random.default_rng(0), {}, {"note": "EXPLORATORY, written after seeing results; verdicts in summary.json are unchanged"}
    get = lambda n: torch.load(os.path.join(PARTS, n + ".pt"), weights_only=False)
    for fam in ("early", "late"):
        a, b = get(f"fit_e1_{fam}_0"), get(f"fit_e1_{fam}_1")
        D[fam] = {k: torch.cat([a[k], b[k]]) for k in a}
    for n in E2:
        D["deg_" + n.split("_")[-1]] = get(n)
    for n in ARM_B:
        D["armB_" + n.split("_")[-1]] = get(n)
    for k, d in D.items():
        if "ceil_psth" in d:
            d["rel_saved_over_rerun"], d["rel_mean_over_psth"], d["rel_mean_over_rank8"] = d["r2_saved"] / d["ceil_rerun"], d["r2_fit_mean"] / d["ceil_psth"], d["r2_fit_mean"] / d["ceil_rank8"]
        if "ratio_axis_data" in d:
            d["axis_gap"] = d["ratio_axis_data"] - d["ratio_axis_circuit"]
        out[k] = {m: an.describe(v.double().numpy(), rng) if v.ndim == 1 else v.double().median(0).values.tolist() for m, v in d.items() if m != "M"}
    L, E = D["late"], D["early"]
    out["separation_late_vs_early_auc"] = {k: an.auc(s * L[k].numpy(), s * E[k].numpy()) for k, s in
        (("r2_saved", -1), ("rel_saved_over_rerun", -1), ("rel_mean_over_psth", -1), ("rel_mean_over_rank8", -1), ("r2_fit_vs_mean_activity", -1), ("axis_gap", 1), ("agree", -1))}
    G = [D[f"deg_{d}"] for d in an.ANGLES]
    out["within_angle"] = {f"{a}~{b}": within(G, a, b) for a, b in (("agree", "recovery"), ("rel_mean_over_psth", "recovery"), ("acc", "recovery"), ("agree", "recovery_individual"))}
    out["recovery_when_accuracy_at_least_0.95"] = {str(d): [int((g["acc"] >= .95).sum()), float(g["recovery"][g["acc"] >= .95].median())] if (g["acc"] >= .95).any() else [0, None] for d, g in zip(an.ANGLES, G)}
    ctl = {f: load(f"control_e1_{f}") for f in ("early", "late")}
    out["control_12_nodes"] = {f: {"r2_12_minus_8_nodes": an.describe((ctl[f]["r2"] - load(f"fit_e1_{f}_0")["r2"]).numpy(), rng), "recovery": float(ctl[f]["recovery"].median()),
                                  "r2_over_rerun_ceiling": float((ctl[f]["r2"] / D[f]["ceil_rerun"][:10]).median())} for f in ctl}
    pw = lambda Q: (((Q ** 2).sum(2) ** 2 / (Q ** 4).sum(2)) * (Q ** 2).sum(2)).sum(1) / (Q ** 2).sum((1, 2))
    out["nodes_per_neuron_weighted"] = {n.split("_")[-1]: {"planted_Q": float(pw(truth(n)[1]).median()), "inferred_Q": float(pw(load(n)["Q_hat"]).median())} for n in E2}
    out["follow_ups"] = common.load_json(os.path.join(PARTS, "extra.json"))
    common.save_json(os.path.join(RES, "posthoc.json"), out)
    for k, v in out.items():
        if isinstance(v, dict) and k in D:
            print(k, {m: round(q["median"], 3) if isinstance(q, dict) else [round(x, 2) for x in q] for m, q in v.items()})
        elif isinstance(v, dict):
            print(k, str(common.to_plain(v))[:900])


def figures():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    J, S = common.load_json(os.path.join(RES, "posthoc.json")), common.load_json(os.path.join(RES, "summary.json"))
    ink, ink2, C = "#191919", "#666666", ["#257de0", "#f47230", "#00b894"]
    plt.rcParams.update({"font.size": 10, "text.color": ink, "axes.edgecolor": "#cccccc", "xtick.color": ink2, "ytick.color": ink2, "axes.labelcolor": ink2,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "y", "grid.color": "#ebebeb", "axes.axisbelow": True})
    dot = dict(marker="o", markersize=8, markeredgecolor="white", markeredgewidth=1.5, linestyle="none")
    rng = np.random.default_rng(0)

    def strip(ax, cols, labels):
        for i, pair in enumerate(cols):
            for k, v in enumerate(pair):
                x = i + (k - 0.5) * 0.36
                ax.plot(x + rng.uniform(-0.09, 0.09, len(v)), v, color=C[k], label=("Early gating (suppression is real)", "Late gating (sensory neurons not suppressed)")[k] if i == 0 else None, **dot)
        ax.set_xticks(range(len(cols)), labels)
        ax.grid(False, axis="x")

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.8), gridspec_kw={"width_ratios": [4, 3]})
    al = lambda f, k: J[f][k]["all"]
    strip(ax[0], [[al(f, k) for f in ("early", "late")] for k in ("ratio_sensory_neurons_actual", "ratio_axis_data", "ratio_axis_circuit")] + [[S["E1"][f]["ratio_decoder"]["all"] for f in ("early", "late")]],
          ["True sensory\nneurons", "Data on the\ninferred axis", "Inferred\ncircuit", "Regression\ndecoder"])
    ax[0].set_ylabel("Irrelevant / relevant response (0 = suppressed)")
    ax[0].set_title("a  The inferred circuit suppresses in both families", loc="left", fontsize=11)
    strip(ax[1], [[al(f, k) for f in ("early", "late")] for k in ("pred_size", "actual_size_saved", "true_edge_removal_size")], ["Predicted by\nthe circuit", "Actual, inferred\nedges removed", "Actual, true\nedges removed"])
    ax[1].set_ylabel("Mean change in P(choose right)")
    ax[1].set_ylim(0, 0.6)
    ax[1].set_title("b  The perturbation test misses in both families", loc="left", fontsize=11)
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, frameon=False)
    fig.text(0.01, 0.965, "E1, 20 planted networks per family, one dot each. Exploratory: chosen after seeing the results.", color=ink2, fontsize=9)
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    fig.savefig(os.path.join(RES, "fig_e1_posthoc.png"), dpi=140)

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    A = an.ANGLES

    def line(a, get, c, name, dy=0):
        v = [get(d) for d in A]
        a.fill_between(A, [q["ci"][0] for q in v], [q["ci"][1] for q in v], color=c, alpha=0.1, linewidth=0)
        a.plot(A, [q["median"] for q in v], color=c, linewidth=2, marker="o", markersize=8, markeredgecolor="white", markeredgewidth=1.5, label=name)

    p = lambda k: lambda d: J[f"deg_{d}"][k]
    line(ax[0], p("average_circuit"), C[2], "Average of the other planted circuits (baseline)")
    line(ax[0], p("agree"), C[1], "Agreement among the 10 best fits")
    line(ax[0], p("recovery"), C[0], "Recovery of the true weights")
    ax[0].set_title("a  Weight recovery falls with mixing; so does agreement", loc="left", fontsize=11)
    ax[0].set_ylabel("Correlation (a) or r2 share (b)")
    line(ax[1], p("rel_mean_over_psth"), C[0], "Fit r2 as a share of the noise ceiling")
    ax[1].set_title("b  Fit quality barely moves", loc="left", fontsize=11)
    for a in ax:
        a.set_xticks(A)
        a.set_ylim(0, 1.05)
        a.set_xlabel("Mixing angle (0 = one node per neuron, 90 = random)")
        a.legend(frameon=False, loc="lower left")
    fig.text(0.01, 0.965, "E2 arm A, 10 networks per angle; medians with 95% bootstrap intervals.", color=ink2, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(os.path.join(RES, "fig_e2_posthoc.png"), dpi=140)


if __name__ == "__main__":
    os.makedirs(PARTS, exist_ok=True)
    if sys.argv[1] == "group":
        with torch.no_grad() if sys.argv[2] in ARM_B else torch.enable_grad():
            r = group(sys.argv[2])
        torch.save({k: v.detach() for k, v in r.items()}, os.path.join(PARTS, sys.argv[2] + ".pt"))
    elif sys.argv[1] == "figures":
        figures()
    elif sys.argv[1] == "extra":
        extra()
    else:
        report()
