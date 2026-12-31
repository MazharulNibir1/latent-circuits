#!/usr/bin/env python
"""Extension 1-A pieces. Each command writes one file in results/ and skips itself if that file exists.

  run.py smoke                              timing and memory on the GPU -> results/smoke.json
  run.py plant-e1 | plant-e2                train planted circuits
  run.py fit-e1 --family early --part 0     8-node fits, 10 networks per part
  run.py control-e1 --family early          12-node positive control
  run.py fit-e2 --arm A --deg 45            planted recovery at one mixing angle (--N 200 for the size check)
  run.py oracle-e2                          refit with the true nonlinearity at the angle fixed by the H2b rule
"""
import argparse
import datetime
import os
import resource
import sys
import time

import paths
import torch
import genfit
import planted as pl
from unify import common, exp_latent as el, latent, rnn, task
from unify.common import corr, generator

ANGLES, NET, CONF = [0, 22.5, 45, 67.5, 90], 10, 0.93
CFG = {**common.load_json(os.path.join(paths.HERE, "..", "..", "configs", "latent.json"))["fit"], "noise_rule": "code"}
BIG = dict(inits=100, ctl_inits=30, steps=3000, fit_rep=25, ev=5, beh=20, nrand=30, epochs=CFG["epochs"], need=20, need2=NET, n_best=10)
TINY = dict(inits=3, ctl_inits=2, steps=2, fit_rep=1, ev=1, beh=1, nrand=2, epochs=2, need=2, need2=2, n_best=2)
log = lambda s: print(s, flush=True)
ram_gb = lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6


def save(path, obj):
    torch.save(obj, path + ".tmp")
    os.replace(path + ".tmp", path)


def flat_corr(a, b):
    return corr(a.flatten(-2), b.flatten(-2))


# ---------- planting ----------
def plant_e1(o, S, dev):
    res, c = {}, 2 * S["need"]
    for fi, fam in enumerate(("early", "late", "hybrid")):
        gs = [generator(10000 * (fi + 1) + i, "cpu") for i in range(c)]
        Q, w0 = torch.stack([pl.clustered_Q(60, 12, g) for g in gs]), torch.stack([pl.start_e1(fam, g) for g in gs])
        w = pl.train(w0, Q, *pl.template(fam), S["steps"], 50 + fi, dev, log=log)
        acc, ratio = pl.check(w, Q.to(dev), 60 + fi, dev)
        ok = acc >= 0.9
        if fam != "hybrid":
            ok &= (ratio < 0.3) if fam == "early" else (ratio > 0.8)
        keep = (torch.arange(c, device=dev) if o.tiny else ok.nonzero()[:, 0])[:S["need"]]
        log(f"{fam}: {int(ok.sum())}/{c} pass; median accuracy {acc.median():.3f}, true suppression ratio {ratio.median():.3f}")
        res[fam] = {"w": w[keep].cpu(), "Q": Q[keep.cpu()], "acc": acc.cpu(), "ratio": ratio.cpu(), "n_pass": int(ok.sum()), "seeds": keep.cpu()}
    if not o.tiny and min(res[f]["n_pass"] for f in ("early", "late")) < 12:
        save(o.path + ".failed", res)
        sys.exit("E1 stop rule: fewer than 12 of 40 circuits passed")
    return res


def plant_e2(o, S, dev):
    c, res = 2 * S["need2"], {}
    for ai, (N, deg) in enumerate([(50, d) for d in ANGLES] + [(200, 90)]):
        gs = [generator(70000 + 1000 * ai + i, "cpu") for i in range(c)]
        Q, w0 = torch.stack([pl.mixed_Q(N, 8, deg, g) for g in gs]), torch.stack([pl.start_e2(g) for g in gs])
        w = pl.train(w0, Q, torch.ones(8, 8), torch.zeros(8, 8), S["steps"], 80 + ai, dev, log=log)
        acc, ratio = pl.check(w, Q.to(dev), 90 + ai, dev)
        keep = (torch.arange(c, device=dev) if o.tiny else (acc >= 0.9).nonzero()[:, 0])[:S["need2"]]
        log(f"N={N} {deg} deg: {int((acc >= 0.9).sum())}/{c} pass; median accuracy {acc.median():.3f}")
        res[("A", N, deg)] = {"w": w[keep].cpu(), "Q": Q[keep.cpu()], "acc": acc[keep].cpu(), "acc_all": acc.cpu(), "ratio": ratio[keep].cpu()}
    base = res[("A", 50, 0)]
    n = len(base["w"])
    if n == 0:
        sys.exit("no circuit passed at 0 degrees")
    for ai, deg in enumerate(ANGLES[1:], 1):          # arm B: the weights from 0 degrees, new embedding
        Q = torch.stack([pl.mixed_Q(50, 8, deg, generator(170000 + 1000 * ai + i, "cpu")) for i in range(n)])
        acc, ratio = pl.check(base["w"].to(dev), Q.to(dev), 190 + ai, dev)
        res[("B", 50, deg)] = {"w": base["w"], "Q": Q, "acc": acc.cpu(), "acc_all": acc.cpu(), "ratio": ratio.cpu()}
    return res


# ---------- fitting ----------
def make_data(net, S, seed, dev):
    g = generator(seed, dev)

    def one(rep):
        u, _, cond = task.make_trials(len(net["W_rec"]), rep, g, dev)
        y = rnn.simulate(net["W_rec"], net["W_in"], u, 0.2, pl.NOISE, g)
        return u, y, torch.einsum("bktn,bon->bkto", y, net["W_out"]), cond
    return one(S["fit_rep"]), one(S["ev"]), one(S["ev"])        # fit, selection, test


def choose(C, sel, tst, cfg, g, n_best, Qstar=None):
    order = genfit.evaluate(C, sel[0], sel[1], cfg, g, Qstar).nan_to_num(-1e9).argsort(1, descending=True)[:, :n_best]
    rows = torch.arange(len(order), device=order.device)[:, None]
    top = {k: v[rows, order] for k, v in C.items()}
    best = {k: v[:, 0] for k, v in top.items()}
    r2 = genfit.evaluate({k: v[:, :1] for k, v in top.items()}, tst[0], tst[1], cfg, g, Qstar)[:, 0]
    return best, r2, flat_corr(top["w_rec"][:, 1:], best["w_rec"][:, None]).mean(1)


def fit_e1(o, S, dev):
    P = torch.load(os.path.join(o.out, "plant_e1.pt"), weights_only=False)[o.family]
    sl = slice(o.part * NET, (o.part + 1) * NET)
    w, Qs = P["w"][sl].to(dev), P["Q"][sl].to(dev)
    if len(w) == 0:
        return {"n": 0}
    seed = 1000 * ["early", "late", "hybrid"].index(o.family) + o.part
    net, cfg, g = pl.embed(w, Qs), {**CFG, "epochs": S["epochs"]}, generator(seed + 500000, dev)
    fd, sel, tst = make_data(net, S, seed + 300000, dev)
    C = latent.fit(*fd[:3], S["inits"], cfg, g, log=log)
    b, r2, agree = choose(C, sel, tst, cfg, g, S["n_best"])
    wh, Qh, R = b["w_rec"], b["Q"], len(w)
    inh, exc = el._picks(wh, el.INHIBIT), el._picks(wh, el.EXCITE)
    out = {"n": R, "w_true": w, "w_hat": wh, "Q_hat": Qh, "Q_true": Qs, "r2": r2, "agree": agree, "inh": inh, "exc": exc,
           "motif_c5": (inh.mean(1) < 0) & (exc.mean(1) > 0)}
    x_circ = rnn.simulate(wh, b["w_in"], tst[0], 0.2, pl.NOISE, g)
    for k, x in (("true", tst[1] @ Qs[:, None]), ("proj", tst[1] @ Qh[:, None]), ("circuit", x_circ)):
        out["ratio_" + k] = pl.slope_ratio(x[..., 2] - x[..., 3], x[..., 4] - x[..., 5], tst[3])
    # regression decoder axes (reproduction claim C10), trained on the fit trials
    on, dec = slice(task.STIM_ON + 1, None), []
    X = fd[1][:, :, on].reshape(R, -1, 60)
    X = torch.cat([X, torch.ones_like(X[..., :1])], 2)
    A = X.transpose(1, 2) @ X + 1e-6 * X.shape[1] * torch.eye(61, device=dev)
    for c in (1, 2):
        t = fd[3][c][:, None].expand(-1, task.T - task.STIM_ON - 1).reshape(-1)
        beta = torch.linalg.solve(A, (X.transpose(1, 2) @ t)[..., None])[:, :-1, 0]
        dec.append(torch.einsum("bktn,bn->bkt", tst[1], beta))
    out["ratio_decoder"] = pl.slope_ratio(*dec, tst[3])
    # where the inferred sensory axes land: true sensory or relay neurons (neuron i belongs to node i mod 12)
    node = torch.arange(60, device=dev) % 12
    load = lambda nodes: torch.stack([(Qh[:, node == nd, s] ** 2).sum(1) for s, nd in zip(pl.SENS, nodes)], 1).mean(1)
    out["load_sensory"], out["load_relay"] = load(pl.SENS), load(pl.RELAY)
    # perturbation test: remove the inferred context -> sensory edges in the circuit and, via Q dw Q', in the RNN
    U, _, cond = task.make_trials(1, S["beh"], g, dev)
    U = U.expand(R, -1, -1, -1)
    circ = {"W_rec": wh, "W_in": b["w_in"], "W_out": b["w_out"]}
    beh = lambda p: el.behaviour(p, U, cond, 0.2, pl.NOISE, g)
    dw = torch.zeros_like(wh)
    for i, j in el.INHIBIT:
        dw[:, i, j] = -wh[:, i, j]
    b_net, b_circ = beh(net), beh(circ)
    pred = beh({**circ, "W_rec": wh + dw}) - b_circ
    act = beh({**net, "W_rec": net["W_rec"] + latent.perturbation(Qh, dw)}) - b_net
    rand = []
    for _ in range(S["nrand"]):
        a, v = (torch.nn.functional.normalize(torch.randn(R, 60, generator=g, device=dev), dim=1) for _ in range(2))
        dW = dw.norm(dim=(1, 2))[:, None, None] * a[:, :, None] * v[:, None]
        rand.append((beh({**net, "W_rec": net["W_rec"] + dW}) - b_net).abs().mean((1, 2, 3)))
    out.update(pert_error=(pred - act).abs().mean((1, 2, 3)), pert_pred=pred, pert_actual=act, pert_random=torch.stack(rand, 1), base_net=b_net, base_circuit=b_circ)
    return out


def control_e1(o, S, dev):
    P = torch.load(os.path.join(o.out, "plant_e1.pt"), weights_only=False)[o.family]
    w, Qs = P["w"][:NET].to(dev), P["Q"][:NET].to(dev)
    seed = 1000 * ["early", "late", "hybrid"].index(o.family)
    cfg, g = {**CFG, "epochs": S["epochs"]}, generator(seed + 900000, dev)
    fd, sel, tst = make_data(pl.embed(w, Qs), S, seed + 300000, dev)        # same trials as fit-e1 part 0
    C = genfit.fit(*fd[:3], S["ctl_inits"], cfg, g, n=12, mask=pl.template(o.family)[0], log=log)
    b, r2, agree = choose(C, sel, tst, cfg, g, S["n_best"])
    return {"n": len(w), "w_true": w, "w_hat": b["w_rec"], "r2": r2, "agree": agree, "recovery": flat_corr(b["w_rec"], w)}


def overlap(A, B):
    return ((A.transpose(1, 2) @ B) ** 2).sum((1, 2)) / A.shape[2]


def fit_e2(o, S, dev, oracle=False):
    P = torch.load(os.path.join(o.out, "plant_e2.pt"), weights_only=False)[(o.arm, o.N, o.deg)]
    w, Qs, n = P["w"].to(dev), P["Q"].to(dev), len(P["w"])
    if n == 0:
        log("no circuit passed the accuracy check at this angle; nothing to fit")
        return {"n": 0, "acc_all": P["acc_all"]}
    seed = int(10 * o.deg) + (5000 if o.arm == "B" else 0) + o.N * 10000
    cfg, g, net = {**CFG, "epochs": S["epochs"]}, generator(seed + 700000, dev), pl.embed(w, Qs)
    fd, sel, tst = make_data(net, S, seed + 300000, dev)
    F, qs = S["ctl_inits"] if o.N > 50 else S["inits"], Qs if oracle else None
    C = genfit.fit(*fd[:3], F, cfg, g, Qstar=qs, log=log) if oracle else latent.fit(*fd[:3], F, cfg, g, log=log)
    b, r2, agree = choose(C, sel, tst, cfg, g, S["n_best"], qs)
    wh, Qh = b["w_rec"], b["Q"]
    ev, V = torch.linalg.eigh(torch.stack([torch.cov(v.reshape(-1, o.N).T) for v in tst[1]]))
    pcs = V[:, :, -8:]
    perm = torch.stack([torch.randperm(o.N, generator=g, device=dev) for _ in range(200)])
    ctl = torch.stack([flat_corr(latent.conjugate(net["W_rec"][i][perm[:, :, None], perm[:, None]], Qh[i]), wh[i]) for i in range(n)])
    v = torch.randn(2000, 8, generator=g, device=dev)
    G = torch.relu(v @ Qs.transpose(1, 2)) @ Qs
    return {"n": n, "w_true": w, "w_hat": wh, "Q_hat": Qh, "r2": r2, "agree": agree, "recovery": flat_corr(wh, w),
            "recovery_average_circuit": flat_corr((w.sum(0, keepdim=True) - w) / max(n - 1, 1), w),
            "conj_r": flat_corr(latent.conjugate(net["W_rec"], Qh), wh), "conj_perm_p95": ctl.quantile(0.95, 1),
            "overlap_pcs_W": overlap(pcs, Qs), "overlap_pcs_Qhat": overlap(pcs, Qh), "overlap_Qhat_W": overlap(Qh, Qs),
            "pc8_variance": ev[:, -8:].sum(1) / ev.sum(1), "acc": P["acc"], "acc_all": P["acc_all"],
            "relu_distance": ((G - torch.relu(v)) ** 2).sum((1, 2)) / (torch.relu(v) ** 2).sum(),
            "nodes_per_neuron": ((Qs ** 2).sum(2) ** 2 / (Qs ** 4).sum(2)).mean(1)}


def oracle_e2(o, S, dev):
    """H2b rule: the high-confidence angle with the lowest median recovery; 45 degrees if none is."""
    med = {}
    for d in ANGLES:
        r = torch.load(os.path.join(o.out, f"fit_e2_A_N50_{d}.pt"), weights_only=False)
        if r["n"] >= 5 and r["r2"].median() >= CONF and r["agree"].median() >= CONF:
            med[d] = r["recovery"].median().item()
    o.arm, o.N, o.deg = "A", 50, min(med, key=med.get) if med else 45
    log(f"angle chosen by the fixed rule: {o.deg}")
    return {**fit_e2(o, S, dev, oracle=True), "deg": o.deg, "high_confidence_angles": med}


def smoke(o, S, dev):
    """A few epochs at full batch size: extrapolated minutes per job and peak memory."""
    out, cuda = {}, dev.type == "cuda"
    sync = torch.cuda.synchronize if cuda else (lambda: None)
    cases = {"fit_e1": (60, 8, 100, 12, False), "control_e1": (60, 12, 30, 12, False), "fit_e2": (50, 8, 100, 8, False),
             "oracle_e2": (50, 8, 100, 8, True), "fit_e2_N200": (200, 8, 30, 8, False)}
    for name, (N, n, F, nt, orc) in cases.items():
        gs, F = [generator(i, "cpu") for i in range(S["need2"])], min(F, S["inits"])
        Q = torch.stack([pl.clustered_Q(N, nt, g) for g in gs]).to(dev)
        w = torch.stack([pl.start_e1("late", g) if nt == 12 else pl.start_e2(g) for g in gs]).to(dev)
        fd, _, _ = make_data(pl.embed(w, Q), S, 1, dev)
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        t, ep = [], 2 if o.tiny else 6
        for e in (1, ep):
            sync()
            t0 = time.time()
            C = genfit.fit(*fd[:3], F, {**CFG, "epochs": e}, generator(2, dev), n=n, mask=pl.template("late")[0] if n == 12 else None,
                           Qstar=Q if orc else None, log=lambda s: None)
            finite = bool(torch.isfinite(C["w_rec"]).all())
            sync()
            t.append(time.time() - t0)
        out[name] = {"job_minutes": (t[1] - t[0]) / (ep - 1) * BIG["epochs"] / 60, "fits": len(gs) * F, "finite": finite,
                     "peak_gb": torch.cuda.max_memory_reserved() / 1e9 if cuda else 0.0}
        del fd, C
        if cuda:
            torch.cuda.empty_cache()
        log(f"{name}: {out[name]}")
    k, gs = 2 if o.tiny else 50, [generator(i, "cpu") for i in range(2 if o.tiny else 40)]
    t0 = time.time()
    pl.train(torch.stack([pl.start_e1("late", g) for g in gs]), torch.stack([pl.clustered_Q(60, 12, g) for g in gs]), *pl.template("late"), k, 1, dev, log=lambda s: None)
    out["plant_minutes_per_3000_steps"], out["ram_gb"] = (time.time() - t0) / k * 3000 / 60, ram_gb()
    common.save_json(os.path.join(o.out, "smoke.json"), out)
    fits = [v for v in out.values() if isinstance(v, dict)]
    if not all(v["finite"] for v in fits) or max(v["peak_gb"] for v in fits) > o.max_gb:
        sys.exit("smoke check failed: non-finite weights or memory above the declared job size")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["smoke", "plant-e1", "plant-e2", "fit-e1", "control-e1", "fit-e2", "oracle-e2"])
    ap.add_argument("--family", default="early", choices=["early", "late", "hybrid"])
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--arm", default="A", choices=["A", "B"])
    ap.add_argument("--deg", type=float, default=0)
    ap.add_argument("--N", type=int, default=50)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--tiny", action="store_true", help="CPU plumbing test; numbers mean nothing")
    ap.add_argument("--out", default=os.path.join(paths.HERE, "results"))
    ap.add_argument("--max-gb", type=float, default=12)
    ap.add_argument("--not-after", help="UTC HH:MM on 30 Dec 2026; exit with an error instead of starting later")
    o = ap.parse_args(argv)
    o.deg = int(o.deg) if o.deg == int(o.deg) else o.deg
    if o.not_after:
        h, m = map(int, o.not_after.split(":"))
        if datetime.datetime.now(datetime.timezone.utc) > datetime.datetime(2026, 12, 30, h, m, tzinfo=datetime.timezone.utc):
            sys.exit("past the cut-off for optional jobs; not run")
    if o.device == "cuda" and not torch.cuda.is_available():
        sys.exit("cuda is not available")
    os.makedirs(o.out, exist_ok=True)
    name = {"fit-e1": f"fit_e1_{o.family}_{o.part}", "control-e1": f"control_e1_{o.family}", "fit-e2": f"fit_e2_{o.arm}_N{o.N}_{o.deg}"}.get(o.cmd, o.cmd.replace("-", "_"))
    o.path = os.path.join(o.out, name + ".pt")
    if os.path.exists(o.path):
        return log(f"{name}: already done")
    S, dev, t0 = TINY if o.tiny else BIG, torch.device(o.device), time.time()
    r = {"smoke": smoke, "plant-e1": plant_e1, "plant-e2": plant_e2, "fit-e1": fit_e1, "control-e1": control_e1, "fit-e2": fit_e2, "oracle-e2": oracle_e2}[o.cmd](o, S, dev)
    r = {k: v.cpu() if isinstance(v, torch.Tensor) else v for k, v in r.items()}
    r["_meta"] = {"seconds": time.time() - t0, "peak_gb": torch.cuda.max_memory_reserved() / 1e9 if dev.type == "cuda" else 0, "ram_gb": ram_gb(), "tiny": o.tiny}
    save(o.path, r)
    log(f"{name}: done in {r['_meta']['seconds']:.0f} s, GPU peak {r['_meta']['peak_gb']:.1f} GB, RAM peak {ram_gb():.1f} GB")


if __name__ == "__main__":
    main()
