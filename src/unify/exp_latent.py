"""Experiment 4: latent circuits in RNNs trained on context-dependent decisions. Claims C0-C12."""
import os
import time

import torch
from scipy.stats import mannwhitneyu

from . import latent, rnn, task
from .checkpoint import Store, config_key
from .common import corr, generator, random_orthonormal

CTX_M, CTX_C, MR, ML, RED, GREEN, CR, CL = range(8)
INHIBIT = [(RED, CTX_M), (GREEN, CTX_M), (MR, CTX_C), (ML, CTX_C)]     # (post, pre)
EXCITE = [(CR, MR), (CR, RED), (CL, ML), (CL, GREEN)]


def _picks(w, pairs):
    return torch.stack([w[..., i, j] for i, j in pairs], -1)


def _flat_corr(a, b):
    return corr(a.flatten(-2), b.flatten(-2))


def behaviour(P, u, cond, alpha, noise, gen, extra=None):
    """P(choose right) grid (B, 2, 6, 6) for networks or circuits with (B, ...) parameters."""
    y = rnn.simulate(P["W_rec"], P["W_in"], u, alpha, noise, gen, extra)
    z = torch.einsum("bktn,bon->bkto", y[:, :, -1:], P["W_out"])
    return task.psychometric(task.choice_right(z), *cond)


def colour_sensitivity(p):
    """Motion context: P(right | colour says right) - P(right | colour says left). 0 = ignores colour."""
    return p[..., 0, :, 3:].mean((-1, -2)) - p[..., 0, :, :3].mean((-1, -2))


def planted_circuit(dev):
    """A hand-built 8-node circuit with the paper's motif; it performs the task (tested).

    Gains were picked by a random search on task accuracy only, before any inference run."""
    w = torch.zeros(8, 8, device=dev)
    w[CTX_M, CTX_M] = w[CTX_C, CTX_C] = 0.7
    w[CTX_M, CTX_C] = w[CTX_C, CTX_M] = -0.6
    for i, j in INHIBIT:
        w[i, j] = -1.6
    for i, j in EXCITE:
        w[i, j] = 1.5
    w[CR, CR] = w[CL, CL] = 0.45
    w[CR, CL] = w[CL, CR] = -0.3
    w[MR, ML] = w[ML, MR] = w[RED, GREEN] = w[GREEN, RED] = -0.7
    w_in = torch.cat([torch.eye(6, device=dev), torch.zeros(2, 6, device=dev)])
    w_out = torch.zeros(2, 8, device=dev)
    w_out[0, CR] = w_out[1, CL] = 1.0
    return {"W_rec": w[None], "W_in": w_in[None], "W_out": w_out[None]}


def planted_recovery(p, dev, noise_rule, log, store=None):
    """C0: embed a known circuit in 50 dimensions and see whether inference finds it."""
    g, f = generator(p["seed"] + 1000, dev), {**p["fit"], "noise_rule": noise_rule}
    s = rnn.noise_scale(f["alpha"], f["sigma_rec"], noise_rule)
    C, Q = planted_circuit(dev), random_orthonormal(1, p["rnn"]["N"], 8, g, dev)

    def data(rep):
        u, _, _ = task.make_trials(1, rep, g, dev)
        x = rnn.simulate(C["W_rec"], C["W_in"], u, f["alpha"], s, g)
        y = torch.einsum("bktn,bNn->bktN", x, Q)
        return u, y + p["planted_obs_noise"] * torch.randn(y.shape, generator=g, device=dev), torch.einsum("bktn,bon->bkto", x, C["W_out"])

    fits = latent.fit(*data(p["fit_repeats"]), p["planted_inits"], f, g, log=log, store=store, name="planted")
    u, y, _ = data(p["eval_repeats"])
    r2 = latent.evaluate(fits, u, y, f, g)[0]
    b = r2.argmax()
    w_hat, Q_hat = fits["w_rec"][0, b], fits["Q"][0, b]
    return {"planted_wrec_corr": _flat_corr(w_hat, C["W_rec"][0]).item(), "planted_fit_r2": r2[b].item(),
            "planted_subspace_overlap": ((Q[0].T @ Q_hat) ** 2).sum().item() / 8,
            "planted_node_alignment_min": (Q[0] * Q_hat).sum(0).min().item()}, \
           {"planted_w": C["W_rec"][0], "planted_w_hat": w_hat}


def run_variant(p, dev, noise_rule, log=print, store=None):
    t0 = time.time()
    rc, fc = {**p["rnn"], "noise_rule": noise_rule}, {**p["fit"], "noise_rule": noise_rule}
    a, s = rc["alpha"], rnn.noise_scale(rc["alpha"], rc["sigma_rec"], noise_rule)
    g = generator(p["seed"] + 1, dev)
    m, arr = {"noise_rule": noise_rule, "noise_inside_relu": s}, {}
    trials = lambda B, rep: task.make_trials(B, rep, g, dev, a, rc["sigma_in"])
    readout = lambda y, W: torch.einsum("bktn,bon->bkto", y, W)

    # ---- C1, C2: train the RNNs, test on fresh trials ----
    log(f"[{noise_rule}] training {rc['n_nets']} RNNs")
    P, sign, curve = rnn.train(rc, p["seed"], dev, log, store)
    torch.cuda.synchronize() if dev.type == "cuda" else None
    m["seconds_rnn"] = time.time() - t0
    u, z, cond = trials(rc["n_nets"], p["eval_repeats"])
    y = rnn.simulate(P["W_rec"], P["W_in"], u, a, s, g)
    zh = readout(y, P["W_out"])
    r2, right = rnn.task_r2(zh, z), task.choice_right(z[None])
    acc = (task.choice_right(zh) == right).float().mean(1)
    pc8 = lambda y: (lambda e: e[:, -8:].sum(1) / e.sum(1))(torch.linalg.eigvalsh(torch.stack([torch.cov(v.reshape(-1, v.shape[-1]).T) for v in y])))
    P0, _ = rnn.init_params(rc["n_nets"], rc["N"], p["seed"], dev)
    y0 = rnn.simulate(P0["W_rec"].detach(), P0["W_in"].detach(), u, a, s, g)
    keep = ((r2 >= p["include"]["min_task_r2"]) & (acc >= p["include"]["min_accuracy"])).nonzero()[:, 0][:p["include"]["max_nets"]]
    m.update(n_trained=rc["n_nets"], n_included=len(keep), included=keep, task_r2_mean=r2.mean().item(), task_r2_sd=r2.std().item(),
             task_r2_per_net=r2, accuracy_per_net=acc, task_r2_included_mean=r2[keep].mean().item(),
             pc8_variance_mean=pc8(y)[keep].mean().item(), pc8_variance_per_net=pc8(y), pc8_variance_untrained_mean=pc8(y0).mean().item())
    arr["training_curve"] = curve
    if len(keep) < 2:
        log("fewer than two usable networks: stopping this variant")
        return m, arr, {}
    P = {k: v[keep] for k, v in P.items()}
    R = len(keep)

    # ---- C3, C5-C7: fit circuits, choose the best on one trial set, score on another ----
    log(f"[{noise_rule}] fitting {p['n_inits']} circuits to each of {R} RNNs")
    t1 = time.time()
    u_fit, _, _ = trials(R, p["fit_repeats"])
    y_fit = rnn.simulate(P["W_rec"], P["W_in"], u_fit, a, s, g)
    z_fit = readout(y_fit, P["W_out"])
    C = latent.fit(u_fit, y_fit, z_fit, p["n_inits"], fc, g, log=log, store=store, name="fit")
    m["seconds_fit"] = time.time() - t1

    def fresh(rep):
        uu, zz, cc = trials(R, rep)
        return uu, rnn.simulate(P["W_rec"], P["W_in"], uu, a, s, g), zz, cc

    u_sel, y_sel, _, _ = fresh(p["eval_repeats"])
    order = latent.evaluate(C, u_sel, y_sel, fc, g).nan_to_num(-1e9).argsort(1, descending=True)
    rows = torch.arange(R, device=dev)[:, None]
    top = {k: v[rows, order[:, :p["n_best"]]] for k, v in C.items()}
    best = {k: v[:, 0] for k, v in top.items()}
    u_t, y_t, z_t, cond_t = fresh(p["eval_repeats"])
    r2_top = latent.evaluate(top, u_t, y_t, fc, g)
    y_clean = rnn.simulate(P["W_rec"], P["W_in"], u_t, a, 0.0, g)
    m.update(fit_r2_mean=r2_top[:, 0].mean().item(), fit_r2_sd=r2_top[:, 0].std().item(), fit_r2_per_net=r2_top[:, 0],
             fit_r2_top10_mean=r2_top.mean().item(),
             fit_r2_noise_free_mean=latent.evaluate({k: v[:, :1] for k, v in top.items()}, u_t, y_clean, fc, g, noise=False).mean().item())
    w, wt = best["w_rec"], top["w_rec"]
    inh, exc = _picks(w, INHIBIT), _picks(w, EXCITE)
    m.update(frac_motif=((inh.mean(1) < 0) & (exc.mean(1) > 0)).float().mean().item(),
             frac_motif_all_eight=((inh < 0).all(1) & (exc > 0).all(1)).float().mean().item(),
             inhibition_mean=inh.mean().item(), excitation_mean=exc.mean().item(), key_weights=torch.cat([inh, exc], 1))
    uniq = _flat_corr(wt[:, 1:], w[:, None])
    m.update(uniqueness_r_mean=uniq.mean().item(), uniqueness_r_sd_across_nets=uniq.mean(1).std().item(), uniqueness_r_per_net=uniq.mean(1))
    tot = wt.flatten(0, 1).var(0).sum()
    m["variance_ratio"] = (tot / wt.var(1).sum((1, 2)).mean()).item()

    # ---- C4: does the RNN's own connectivity contain the circuit? ----
    Q = best["Q"]
    r_conj = _flat_corr(latent.conjugate(P["W_rec"], Q), w)
    nq, N, Ne = p["n_random_Q"], rc["N"], int(0.8 * rc["N"])
    Qr = random_orthonormal(nq, N, 8, g, dev)
    c_Q = _flat_corr(latent.conjugate(P["W_rec"][:, None], Qr[None]), w[:, None])
    perms = torch.stack([torch.cat([torch.randperm(Ne, generator=g, device=dev), Ne + torch.randperm(N - Ne, generator=g, device=dev)]) for _ in range(nq)])
    c_perm = torch.stack([_flat_corr(latent.conjugate(P["W_rec"][i][perms[:, :, None], perms[:, None, :]], Q[i]), w[i]) for i in range(R)])
    lab = torch.stack([torch.randperm(8, generator=g, device=dev) for _ in range(nq)])
    cj = latent.conjugate(P["W_rec"], Q)
    c_lab = torch.stack([_flat_corr(cj[i][lab[:, :, None], lab[:, None, :]], w[i]) for i in range(R)])
    q95 = lambda c: c.quantile(0.95, dim=1)
    leak = lambda q: ((P["W_rec"] @ q - q @ latent.conjugate(P["W_rec"], q)).norm(dim=(1, 2)) / (P["W_rec"] @ q).norm(dim=(1, 2)))
    m.update(conj_r_mean=r_conj.mean().item(), conj_r_sd=r_conj.std().item(), conj_r_per_net=r_conj,
             conj_input_r_mean=corr((Q.transpose(1, 2) @ P["W_in"]).flatten(1), best["w_in"].flatten(1)).mean().item(),
             control_random_subspace_mean=c_Q.mean().item(), control_random_subspace_p95=q95(c_Q).mean().item(),
             control_neuron_permutation_mean=c_perm.mean().item(), control_neuron_permutation_p95=q95(c_perm).mean().item(),
             control_label_permutation_mean=c_lab.mean().item(), control_label_permutation_p95=q95(c_lab).mean().item(),
             frac_above_control95=((r_conj > q95(c_Q)) & (r_conj > q95(c_perm)) & (r_conj > q95(c_lab))).float().mean().item(),
             leak_out_of_subspace=leak(Q).mean().item(), leak_random_subspace=leak(Qr[:R] if nq >= R else Q).mean().item())
    arr.update(w_rec_best=w, conj_best=cj, w_rec_top=wt, control_Q=c_Q, control_perm=c_perm, control_label=c_lab,
               W_rec=P["W_rec"], W_in=P["W_in"], W_out=P["W_out"], Q_best=Q, w_in_best=best["w_in"], w_out_best=best["w_out"])

    # ---- C8, C9: connectivity perturbations ----
    log(f"[{noise_rule}] perturbations")
    ub, _, cb = trials(1, p["behaviour_repeats"])
    U = ub.expand(R, -1, -1, -1)
    net = {k: P[k] for k in ("W_rec", "W_in", "W_out")}
    circ = {"W_rec": w, "W_in": best["w_in"], "W_out": best["w_out"]}
    pb_net, pb_circ = (behaviour(x, U, cb, a, s, g) for x in (net, circ))
    arr.update(psy_rnn=pb_net, psy_latent=pb_circ)
    right_colour = lambda q: q[:, 1].mean((1, 2))
    tests = {"ctx": ([(RED, CTX_M), (GREEN, CTX_M)], colour_sensitivity), "sens": ([(CR, RED)], right_colour)}
    for name, (pairs, effect) in tests.items():
        dw = torch.zeros_like(w)
        for i, j in pairs:
            dw[:, i, j] = -w[:, i, j]
        dose = {"rnn": [], "latent": []}
        for d in p["doses"]:
            pn = behaviour({**net, "W_rec": net["W_rec"] + d * latent.perturbation(Q, dw)}, U, cb, a, s, g)
            pc = behaviour({**circ, "W_rec": w + d * dw}, U, cb, a, s, g)
            dose["rnn"].append(effect(pn) - effect(pb_net))
            dose["latent"].append(effect(pc) - effect(pb_circ))
        e_rnn, e_lat = dose["rnn"][-1], dose["latent"][-1]              # last dose = full removal
        want = 1 if name == "ctx" else -1
        size = dw.norm(dim=(1, 2))
        ctl = {"random": [], "within": []}
        for _ in range(p["n_random_perturbations"]):
            x, v = (torch.randn(R, N, generator=g, device=dev) for _ in range(2))
            ctl["random"].append(_rank1_effect(x, v, size, net, U, cb, a, s, g, effect, pb_net))
            x, v = ((Q @ torch.randn(R, 8, 1, generator=g, device=dev))[..., 0] for _ in range(2))
            ctl["within"].append(_rank1_effect(x, v, size, net, U, cb, a, s, g, effect, pb_net))
        cr, cw = torch.stack(ctl["random"], 1), torch.stack(ctl["within"], 1)
        m.update({f"{name}_frac_same_sign": ((e_rnn * want > 0) & (e_lat * want > 0)).float().mean().item(),
                  f"{name}_rnn_effect_median": e_rnn.median().item(), f"{name}_latent_effect_median": e_lat.median().item(),
                  f"{name}_rnn_effect_per_net": e_rnn, f"{name}_latent_effect_per_net": e_lat,
                  f"{name}_grid_corr_mean": corr((pn - pb_net).flatten(1), (pc - pb_circ).flatten(1)).mean().item(),
                  f"{name}_random_control_p95": cr.flatten().quantile(0.95).item(), f"{name}_random_control_p05": cr.flatten().quantile(0.05).item(),
                  f"{name}_within_subspace_control_p95": cw.flatten().quantile(0.95).item(),
                  f"{name}_within_subspace_control_p05": cw.flatten().quantile(0.05).item()})
        arr.update({f"{name}_dose_rnn": torch.stack(dose["rnn"], 1), f"{name}_dose_latent": torch.stack(dose["latent"], 1),
                    f"{name}_ctl_random": cr, f"{name}_ctl_within": cw, f"{name}_psy_rnn": pn, f"{name}_psy_latent": pc})

    # ---- C10, C11: regression decoder vs latent-circuit axis ----
    ctx, mc, _ = cond_t
    on = slice(task.STIM_ON + 1, None)                                   # activity lags input by one step
    u_d, y_d, _, (ctx_d, mc_d, _) = fresh(p["fit_repeats"])
    beta, dec_r2 = [], []
    for i in range(R):
        X = y_d[i, :, on]
        t = mc_d[:, None].expand(-1, X.shape[1]).reshape(-1)
        X = torch.cat([X.reshape(-1, N), torch.ones(t.numel(), 1, device=dev)], 1)
        b = torch.linalg.solve(X.T @ X + 1e-6 * torch.eye(N + 1, device=dev) * len(X), X.T @ t)
        Xt = y_t[i, :, on]
        tt = mc[:, None].expand(-1, Xt.shape[1])
        dec_r2.append(1 - ((Xt @ b[:-1] + b[-1] - tt) ** 2).sum() / (tt ** 2).sum())
        beta.append(b[:-1])
    axes = {"decoder": torch.stack(beta), "latent": Q[:, :, MR] - Q[:, :, ML]}
    axes = {k: v / v.norm(dim=1, keepdim=True) for k, v in axes.items()}
    supp = {}
    for k, v in axes.items():
        pr = torch.einsum("bktn,bn->bkt", y_t[:, :, on], v).mean(2)      # stimulus-period mean, one number per trial
        sl = [(pr[:, ctx == c] * mc[ctx == c]).sum(1) / (mc[ctx == c] ** 2).sum() for c in (0, 1)]
        supp[k] = (sl[1] / sl[0]).abs()                                  # irrelevant / relevant motion response
        full = torch.einsum("bktn,bn->bkt", y_t, v)
        arr[f"proj_{k}"] = torch.stack([torch.stack([full[:, (ctx == c) & (mc == x)].mean(1) for x in mc.unique()], 1) for c in (0, 1)], 1)
    m.update(decoder_r2_mean=torch.stack(dec_r2).mean().item(), decoder_latent_cosine=(axes["decoder"] * axes["latent"]).sum(1),
             suppression_latent_median=supp["latent"].median().item(), suppression_decoder_median=supp["decoder"].median().item(),
             suppression_latent_per_net=supp["latent"], suppression_decoder_per_net=supp["decoder"],
             frac_latent_more_suppressed=(supp["latent"] < supp["decoder"]).float().mean().item())
    gate = (torch.arange(task.T, device=dev) >= task.STIM_ON).float()[None, None, :, None]
    shift = {k: [] for k in axes}
    for size in p["stim_sizes"]:
        for k, v in axes.items():
            q = behaviour(net, U, cb, a, s, g, extra=size * v[:, None, None] * gate)
            shift[k].append((q - pb_net)[:, 0].mean((1, 2)))             # change in P(right), motion context
    i = p["stim_sizes"].index(p["stim_main"])
    L, Dd = shift["latent"][i], shift["decoder"][i]
    m.update(stim_latent_median=L.median().item(), stim_decoder_median=Dd.median().item(), stim_latent_per_net=L, stim_decoder_per_net=Dd,
             frac_latent_stim_larger=(L > Dd).float().mean().item())
    arr.update(stim_latent=torch.stack(shift["latent"], 1), stim_decoder=torch.stack(shift["decoder"], 1), stim_sizes=p["stim_sizes"])

    # ---- C12: permutation control ----
    log(f"[{noise_rule}] fitting {p['n_shuffles']} shuffled-response circuits per RNN")
    t2 = time.time()
    K = u_fit.shape[1]
    perm = torch.rand(R, p["n_shuffles"], K, generator=g, device=dev).argsort(-1)
    Cs = latent.fit(u_fit, y_fit, z_fit, p["n_shuffles"], fc, g, trial_perm=perm, log=log, store=store, name="shuffled")
    c_orig = _flat_corr(C["w_rec"][rows, order[:, 1:]], w[:, None])
    c_shuf = _flat_corr(Cs["w_rec"], w[:, None])
    pv = [float(mannwhitneyu(c_shuf[i].cpu(), c_orig[i].cpu(), alternative="less").pvalue) for i in range(R)]
    acc_s = torch.stack([(task.choice_right(readout(rnn.simulate(Cs["w_rec"][:, f], Cs["w_in"][:, f], u_t, a, s, g), Cs["w_out"][:, f]))
                          == task.choice_right(z_t[None])).float().mean(1) for f in range(p["n_shuffles"])], 1)
    m.update(shuffle_p_values=pv, shuffle_frac_significant=sum(q < 0.05 for q in pv) / R, shuffle_corr_original_mean=c_orig.mean().item(),
             shuffle_corr_shuffled_mean=c_shuf.mean().item(), shuffle_task_accuracy_mean=acc_s.mean().item(), seconds_shuffle=time.time() - t2)
    arr.update(corr_original=c_orig, corr_shuffled=c_shuf)
    m["seconds_total"] = time.time() - t0
    if dev.type == "cuda":
        m["peak_gpu_gb"] = torch.cuda.max_memory_allocated() / 1e9
    return m, arr, {"rnn": P, "circuits_best": best}


def _rank1_effect(x, v, size, net, U, cb, a, s, g, effect, base):
    x, v = x / x.norm(dim=1, keepdim=True), v / v.norm(dim=1, keepdim=True)
    dW = size[:, None, None] * x[:, :, None] * v[:, None, :]
    return effect(behaviour({**net, "W_rec": net["W_rec"] + dW}, U, cb, a, s, g)) - effect(base)


def run(p, dev, out_dir=None, log=print):
    """Primary-variant metrics go at the top level (the claims read those); others are nested."""
    res, arrs = {}, {}
    for v in p["variants"]:
        key = config_key({k: x for k, x in p.items() if k not in ("variants", "primary_variant")})
        store = Store(os.path.join(out_dir, "checkpoints", v), key) if out_dir else None
        m, a, models = run_variant(p, dev, v, log, store)
        m0, a0 = planted_recovery(p, dev, v, log, store)
        m.update(m0)
        a.update(a0)
        res[v], arrs[v] = m, a
        if out_dir:
            torch.save(models, os.path.join(out_dir, f"latent_models_{v}.pt"))
    return combine(res, p["primary_variant"]), {f"{v}__{k}": x for v, d in arrs.items() for k, x in d.items()}


def combine(res, primary):
    """Metrics of the primary variant at the top level, every variant nested below."""
    return {**res.get(primary, {}), "variants": res}
