"""Figures, drawn only from the saved .npz arrays and .json metrics."""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

BLUE, ORANGE, AQUA, INK, MUTED = "#257de0", "#f47230", "#00b894", "#191919", "#8a8a8a"
DIV = LinearSegmentedColormap.from_list("div", ["#0e3d7e", "#257de0", "#efefef", "#ec4647", "#8c1c1d"])
LEFT, RIGHT = ["#0e3d7e", "#2370cd", "#84b9f3"], ["#f9b48f", "#f47230", "#a03f0c"]
NODES = ["ctx mot", "ctx col", "mot R", "mot L", "red", "green", "ch R", "ch L"]
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED, "text.color": INK,
                     "axes.titlesize": 9.5, "legend.frameon": False, "figure.dpi": 100, "savefig.dpi": 170, "lines.linewidth": 1.8})


def _save(fig, d, name):
    fig.savefig(os.path.join(d, name), bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _heat(ax, W, title, lim=None, labels=None):
    lim = lim or np.abs(W).max()
    im = ax.imshow(W, cmap=DIV, vmin=-lim, vmax=lim, interpolation="nearest")
    ax.set_title(title)
    ax.locator_params(integer=True)
    if labels:
        ax.set_xticks(range(len(labels)), labels, rotation=90, fontsize=7)
        ax.set_yticks(range(len(labels)), labels, fontsize=7)
        ax.set_xlabel("from")
        ax.set_ylabel("to")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)


def ring(a, m, d):
    fig, ax = plt.subplots(2, 4, figsize=(15, 7), constrained_layout=True)
    deg = np.degrees(a["bump_theta"])
    ax[0, 0].plot(deg, a["bump_theory"], color=MUTED, lw=4, label="closed-form theory")
    ax[0, 0].plot(deg, a["bump_sim"], color=BLUE, label="simulation, cue long gone")
    ax[0, 0].set(title="R1  Bump sustained by connectivity alone", xlabel="preferred direction (deg)", ylabel="rate")
    ax[0, 0].legend(fontsize=7)
    im = ax[0, 1].imshow(a["two_bump"].T, aspect="auto", origin="lower", cmap="Blues", extent=[0, a["two_bump"].shape[0] * 0.25, 0, 360])
    ax[0, 1].set(title="R2  Two cued bumps collapse to one", xlabel="time (tau)", ylabel="preferred direction (deg)")
    plt.colorbar(im, ax=ax[0, 1], label="rate")
    _heat(ax[0, 2], a["W"], "R3  Weights, neurons in ring order")
    _heat(ax[0, 3], a["W_scrambled"], "R3  Same weights, neurons scrambled")
    for k, c, l in (("ring_pc", BLUE, "ring order"), ("scrambled_pc", ORANGE, "scrambled neurons"), ("shuffled_pc", AQUA, "shuffled weights")):
        ax[1, 0].scatter(a[k][:, 0], a[k][:, 1], s={"ring_pc": 40}.get(k, 12), color=c, label=l)
    ax[1, 0].set(title="R3  Population states, 72 headings", xlabel="PC 1", ylabel="PC 2", aspect="equal")
    ax[1, 0].legend(fontsize=7, loc="lower center", bbox_to_anchor=(0.5, 0.56))
    t = np.arange(len(a["heading_true"])) * a["heading_dt"]
    ax[1, 1].plot(t, np.degrees(a["heading_true"]), color=MUTED, lw=4, label="true heading")
    ax[1, 1].plot(t, np.degrees(a["heading_decoded"]), color=BLUE, label="decoded from bump")
    ax[1, 1].set(title=f"R4  Held-out heading, r2 = {m['heading_r2_heldout']:.4f}", xlabel="time (tau)", ylabel="heading (deg, unwrapped)")
    ax[1, 1].legend(fontsize=7)
    ax[1, 2].plot(m["kappas"], m["ranks"], "o-", color=BLUE, label="rank of W")
    ax[1, 2].plot(m["kappas"], m["linear_dims"], "s-", color=ORANGE, label="PCs for 99% variance")
    ax[1, 2].plot(m["kappas"], [1] * len(m["kappas"]), "--", color=MUTED, label="intrinsic dimension")
    ax[1, 2].set_xscale("log", base=2)
    ax[1, 2].set(title="R5  Same ring, different linear dimension", xlabel="connection narrowness (kappa)", ylabel="dimensions")
    ax[1, 2].legend(fontsize=7)
    ax[1, 3].axis("off")
    _save(fig, d, "fig1_ring_attractor.png")


def lowrank(a, m, d):
    fig, ax = plt.subplots(1, 4, figsize=(15.5, 3.7), constrained_layout=True)
    ax[0].bar(["rank one", "random,\nequal norm", "random, equal\nspectral radius"], [max(m["rank1_max_residual"], 1e-17), m["fullrank_min_residual"], m["fullrank_equal_radius_min_residual"]],
              color=[BLUE, ORANGE, ORANGE], width=0.5)
    ax[0].set_yscale("log")
    ax[0].set(title="L1  Activity outside span(m, n)", ylabel="fraction of norm")
    c = a["coherence"]
    for k, col, l in (("kappa", BLUE, "rank one"), ("kappa_random", ORANGE, "rank one + random")):
        ax[1].scatter(c + (0.012 if k == "kappa" else -0.012), a[k], s=8, color=col, alpha=0.6, label=l, linewidths=0)
    ax[1].axhline(0, color=MUTED, lw=0.8)
    ax[1].set(title="L3  Decision held after the stimulus (one network)", xlabel="signed evidence", ylabel="activity along m")
    ax[1].legend(fontsize=7)
    ax[2].plot(a["mf_overlap"], a["mf_theory"], color=MUTED, lw=3, label="mean-field theory")
    ax[2].errorbar(a["mf_overlap"], a["mf_sim"].mean(0), a["mf_sim"].std(0), fmt="o", color=BLUE, label="simulation, mean and sd")
    ax[2].set(title="Rank-one memory state appears above overlap 1", xlabel="overlap of m and n", ylabel="activity along m")
    ax[2].legend(fontsize=7)
    t = np.linspace(0, 2 * np.pi, 200)
    ax[3].plot(m["rank2_radius_theory"] * np.cos(t), m["rank2_radius_theory"] * np.sin(t), color=MUTED, lw=3, label="mean-field ring")
    ax[3].scatter(a["ring2"][:, 0], a["ring2"][:, 1], s=16, color=BLUE, label="network states", zorder=3)
    ax[3].set(title="L4  Two rank-one terms make a ring", xlabel="activity along m1", ylabel="activity along m2", aspect="equal")
    ax[3].legend(fontsize=7, loc="center")
    _save(fig, d, "fig2_low_rank.png")


def linear(a, m, d):
    fig, ax = plt.subplots(1, 4, figsize=(15, 3.6), constrained_layout=True)
    _heat(ax[0], a["A"], "Latent circuit A (4 nodes)")
    _heat(ax[1], a["J"], "Network J = Q A Q^T (100 units)")
    ax[2].plot(a["t"], a["y"][:, :12], color=BLUE, alpha=0.6, lw=1)
    ax[2].set(title="Heterogeneous unit activity (12 units)", xlabel="time", ylabel="y")
    ax[3].plot(a["t"], a["x"], color=MUTED, lw=4)
    ax[3].plot(a["t"], a["y"] @ a["Q"], color=BLUE, lw=1.3)
    ax[3].plot([], [], color=MUTED, lw=4, label="latent circuit x")
    ax[3].plot([], [], color=BLUE, label="network projected, Q^T y")
    ax[3].set(title=f"B1  Identical up to {m['max_embedding_err']:.0e}", xlabel="time", ylabel="x")
    ax[3].legend(fontsize=7)
    _save(fig, d, "fig3_linear_latent_circuit.png")


def _strip(ax, groups, ylabel, title):
    rng = np.random.default_rng(0)
    for i, (l, v, c) in enumerate(groups):
        v = np.asarray(v).ravel()
        ax.scatter(i + rng.uniform(-0.16, 0.16, len(v)), v, s=14 if len(v) < 200 else 3, color=c, alpha=0.75 if len(v) < 200 else 0.25, linewidths=0)
        ax.plot([i - 0.28, i + 0.28], [np.median(v)] * 2, color=INK, lw=2)
    ax.set_xticks(range(len(groups)), [g[0] for g in groups], fontsize=7.5)
    ax.set(ylabel=ylabel, title=title)


def latent(a_all, m_all, d, variant):
    m = m_all["variants"][variant]
    a = {k.split("__", 1)[1]: v for k, v in a_all.items() if k.startswith(variant + "__")}
    if "w_rec_best" not in a:
        return
    sfx = f"_{variant}_noise.png"
    i = int(np.argsort(m["fit_r2_per_net"])[len(m["fit_r2_per_net"]) // 2])       # median-fit network, not the prettiest

    fig, ax = plt.subplots(1, 4, figsize=(17, 4), constrained_layout=True)
    lim = max(np.abs(a["w_rec_best"][i]).max(), np.abs(a["conj_best"][i]).max())
    _heat(ax[0], a["W_rec"][i], f"RNN weights (network {i}, median fit)")
    _heat(ax[1], a["w_rec_best"][i], "Latent circuit w_rec (from activity only)", lim, NODES)
    _heat(ax[2], a["conj_best"][i], "RNN weights seen through Q: Q^T W_rec Q", lim, NODES)
    _strip(ax[3], [("fitted Q", m["conj_r_per_net"], BLUE), ("random\nsubspace", a["control_Q"][:, :50], MUTED), ("permuted\nneurons", a["control_perm"][:, :50], MUTED),
                   ("permuted\nnode labels", a["control_label"][:, :50], MUTED)], "correlation with w_rec", "C4  Match over all networks")
    _save(fig, d, "fig4_latent_circuit" + sfx)

    fig, ax = plt.subplots(1, 4, figsize=(17, 3.8), constrained_layout=True)
    kw = np.array(m["key_weights"])
    _strip(ax[0], [("context to\nirrelevant input", kw[:, :4], BLUE), ("input to\nmatching choice", kw[:, 4:], ORANGE)], "weight", "C5  Key connections, all networks")
    ax[0].axhline(0, color=MUTED, lw=0.8)
    X = a["w_rec_top"].reshape(-1, 64)
    X = X - X.mean(0)
    pc = X @ np.linalg.svd(X, full_matrices=False)[2][:2].T
    nb = a["w_rec_top"].shape[1]
    ax[1].scatter(pc[:, 0], pc[:, 1], s=9, color=MUTED, label="best fits, all RNNs")
    for j, c in zip(range(3), (BLUE, ORANGE, AQUA)):
        ax[1].scatter(pc[j * nb:(j + 1) * nb, 0], pc[j * nb:(j + 1) * nb, 1], s=24, color=c, label=f"RNN {j}")
    ax[1].set(title=f"C6, C7  Circuit space, variance ratio {m['variance_ratio']:.1f}", xlabel="PC 1", ylabel="PC 2")
    ax[1].legend(fontsize=7)
    _strip(ax[2], [("other fits,\nreal responses", a["corr_original"], BLUE), ("fits to shuffled\nresponses", a["corr_shuffled"], MUTED)], "correlation with best circuit", "C12  Responses constrain the circuit")
    _heat(ax[3], a["planted_w_hat"], f"C0  Recovered planted circuit, r = {m['planted_wrec_corr']:.2f}", labels=NODES)
    _save(fig, d, "fig5_circuit_space" + sfx)

    fig, ax = plt.subplots(2, 4, figsize=(16, 7.4), constrained_layout=True)
    coh = [-.2, -.12, -.04, .04, .12, .2]
    for r, who in enumerate(("latent", "rnn")):
        for c, (key, ctx, t) in enumerate((("psy_" + who, 0, "intact, motion context"), ("ctx_psy_" + who, 0, "context inhibition removed"))):
            im = ax[r, c].imshow(a[key][:, ctx].mean(0).T, origin="lower", cmap="Blues", vmin=0, vmax=1)
            ax[r, c].set_xticks(range(6), coh, fontsize=7)
            ax[r, c].set_yticks(range(6), coh, fontsize=7)
            ax[r, c].set(title=f"{'Latent circuit' if who == 'latent' else 'RNN'}: {t}", xlabel="motion evidence", ylabel="colour evidence")
        plt.colorbar(im, ax=ax[r, 1], label="P(choose right)")
    doses = np.linspace(0, 1, a["ctx_dose_rnn"].shape[1] + 1)
    for r, (n, t, yl) in enumerate((("ctx", "C8  Motion-context inhibition of colour", "change in colour sensitivity"), ("sens", "C9  Red to choose-right", "change in P(right), colour context"))):
        for who, c in (("latent", ORANGE), ("rnn", BLUE)):
            v = np.concatenate([np.zeros((len(a[f"{n}_dose_{who}"]), 1)), a[f"{n}_dose_{who}"]], 1)
            ax[r, 2].plot(doses, np.median(v, 0), "o-", color=c, label={"latent": "latent circuit", "rnn": "RNN, rank-one change"}[who])
            ax[r, 2].fill_between(doses, *np.quantile(v, [.25, .75], 0), color=c, alpha=0.18, lw=0)
        ax[r, 2].set(title=t + " (median, IQR)", xlabel="fraction of connection removed", ylabel=yl)
        ax[r, 2].legend(fontsize=7)
        _strip(ax[r, 3], [("patterned", a[f"{n}_dose_rnn"][:, -1], BLUE), ("random,\nsame size", a[f"{n}_ctl_random"], MUTED), ("random within\nsubspace", a[f"{n}_ctl_within"], MUTED)], yl, "RNN effect against controls")
    _save(fig, d, "fig6_perturbations" + sfx)

    fig, ax = plt.subplots(1, 6, figsize=(21, 3.6), constrained_layout=True)
    tt = np.arange(75) * 0.04
    for c, (k, ctx) in enumerate((("decoder", 0), ("decoder", 1), ("latent", 0), ("latent", 1))):
        for j, col in enumerate(LEFT + RIGHT):
            ax[c].plot(tt, a[f"proj_{k}"][i, ctx, j], color=col, lw=1.4, label=f"{coh[j]:+.2f}")
        ax[c].axvspan(1.2, 3, color="#f4f4f4", zorder=0)
        ax[c].set(title=f"{'Decoder' if k == 'decoder' else 'Latent-circuit'} axis, motion {'relevant' if ctx == 0 else 'irrelevant'}", xlabel="time (s)", ylabel="projection")
    for x, y in ((0, 1), (2, 3)):
        lo, hi = min(ax[x].get_ylim()[0], ax[y].get_ylim()[0]), max(ax[x].get_ylim()[1], ax[y].get_ylim()[1])
        ax[x].set_ylim(lo, hi), ax[y].set_ylim(lo, hi)
    ax[0].legend(fontsize=6.5, title="motion evidence", title_fontsize=6.5)
    _strip(ax[4], [("decoder", m["suppression_decoder_per_net"], ORANGE), ("latent circuit", m["suppression_latent_per_net"], BLUE)], "irrelevant / relevant response", "C10  Motion response ratio")
    for k, c in (("latent", BLUE), ("decoder", ORANGE)):
        ax[5].plot(a["stim_sizes"], np.median(a[f"stim_{k}"], 0), "o-", color=c, label={"latent": "latent-circuit axis", "decoder": "decoder axis"}[k])
        ax[5].fill_between(a["stim_sizes"], *np.quantile(a[f"stim_{k}"], [.25, .75], 0), color=c, alpha=0.18, lw=0)
    ax[5].set(title="C11  Stimulation (median, IQR)", xlabel="stimulation size", ylabel="change in P(right)")
    ax[5].legend(fontsize=7)
    _save(fig, d, "fig7_decoder_vs_circuit" + sfx)


def draw(name, arrays, metrics, d):
    os.makedirs(d, exist_ok=True)
    if name == "latent":
        for v in metrics["variants"]:
            latent(arrays, metrics, d, v)
    else:
        {"ring": ring, "lowrank": lowrank, "linear": linear}[name](arrays, metrics, d)
