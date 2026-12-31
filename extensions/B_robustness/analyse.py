"""Turn saved fits into the pre-registered tests of E1 and E2. CPU only.

    python analyse.py            writes results/summary.json (all numbers) and prints a short summary
Main tests use only the "core" recordings (M = 25, 50, all; 30 starts). Everything else is secondary.
"""
import glob
import os
import sys

import numpy as np
import torch
from scipy.stats import wilcoxon

import study
from unify import common, latent
from unify.exp_latent import EXCITE, INHIBIT

CLEAN, REAL = study.CLEAN, study.REAL
FLOOR = 0.05                                  # input/readout weights below this cannot fix a node's scale


def fix_scale(w, w_in, w_out):
    """Rescale nodes so that every input weight (nodes 0-5) and readout weight (6-7) equals 1.
    x_i -> c_i x_i leaves the model unchanged if w_ij -> w_ij c_i / c_j; c = 1/w_in for inputs, c = w_out for choices."""
    c = torch.cat([1 / w_in.clamp_min(FLOOR), w_out.clamp_min(FLOOR)], -1)
    return w * c[..., :, None] / c[..., None, :]


def read(prefix):
    """{(net, M, sub, q, jack): recording} for every saved piece of a set."""
    out = {}
    for f in sorted(glob.glob(os.path.join(study.RES, prefix + "_M*.pt"))):
        b = torch.load(f, map_location="cpu")
        rows = torch.arange(len(b["ds"]))[:, None]
        w, wi, wo = (b[k][rows, b["order"]] for k in ("w_rec", "w_in", "w_out"))
        fixed = fix_scale(w, wi, wo)
        for i, d in enumerate(b["ds"]):
            out[(d["net"], d["M"], d["sub"], tuple(d["q"]), d.get("jack"))] = {
                "raw": w[i], "w": fixed[i], "Q": b["Q_top"][i], "neurons": b["neurons"][i], "val": b["val"][i].max().item(),
                "low_scale": bool((torch.cat([wi[i, 0], wo[i, 0]]) < FLOOR).any()), "choice_match": b["choice_match"][i].item(),
                "r2": b["r2_test"][i, 0].item(), "r2_clean": b["r2_test_clean"][i, 0].item()}
    return out


def r(a, b):
    return common.corr(a.flatten(-2), b.flatten(-2))


def ci(x, n=10000):
    """Mean, SD over networks and 95% bootstrap interval of the mean."""
    x = np.asarray(x, float)
    m = x[np.random.default_rng(0).integers(0, len(x), (n, len(x)))].mean(1)
    return {"mean": x.mean(), "sd": x.std(ddof=1), "lo": np.quantile(m, .025), "hi": np.quantile(m, .975), "per_net": x}


def p_greater(x, bound=0.0):
    d = np.asarray(x, float) - bound
    return 1.0 if np.allclose(d, 0) else float(wilcoxon(d, alternative="greater").pvalue)


def holm(ps):
    out, worst = {}, 0
    for i, (k, p) in enumerate(sorted(ps.items(), key=lambda kv: kv[1])):
        worst = max(worst, min(1.0, p * (len(ps) - i)))
        out[k] = worst
    return out


def agreement(sets, refs, M, q):
    """Per-network scores (averaged over neuron subsets) for one condition."""
    keys = [k for k in sets if k[1] == M and k[3] == q and k[4] is None]
    nets, rows = sorted({k[0] for k in keys}), {}
    allref = torch.stack([refs[i]["w"][0] for i in nets])
    pick = lambda w: torch.stack([w[i, j] for i, j in INHIBIT + EXCITE])
    for k in keys:
        s, ref = sets[k], refs[k[0]]
        c = r(s["w"][0], allref)
        me = nets.index(k[0])
        Q = ref["Q"][0]
        one = {"agree": c[me].item(), "agree_raw": r(s["raw"][0], ref["raw"][0]).item(), "agree_conj": r(s["raw"][0], ref["conj"]).item(),
               "agree_others": c[[j for j in range(len(nets)) if j != me]].mean().item(), "matched_own": float(c.argmax() == me),
               "key_error": (pick(s["w"][0]) - pick(ref["w"][0])).abs().mean().item(),
               "key_signs": (pick(s["w"][0]).sign() == pick(ref["w"][0]).sign()).float().mean().item(),
               "seed_agree": r(s["w"][1:], s["w"][:1]).mean().item(), "r2": s["r2"], "r2_clean": s["r2_clean"],
               "low_scale": float(s["low_scale"]), "choice_match": s["choice_match"]}
        rows.setdefault(k[0], []).append(one)
    return {m: np.array([np.mean([o[m] for o in rows[i]]) for i in nets]) for m in one}


def coverage(sets, jack, refs, M, field="w"):
    """Share of the 64 reference weights inside best fit +/- 2 SE, for the seed-spread and jackknife error bars."""
    out = {}
    for k, s in sets.items():
        reps = [jack[k[:4] + (j,)][field][0] for j in range(study.P["jack"]) if k[:4] + (j,) in jack]
        if k[1] != M or k[3] != REAL or len(reps) < study.P["jack"]:
            continue
        err = (s[field][0] - refs[k[0]][field][0]).abs()
        se = {"seed": s[field].std(0), "jack": jack_se(torch.stack(reps), s[field][0])}
        o = {f"cover_{n}": (err <= 2 * v).float().mean().item() for n, v in se.items()}
        o.update({f"width_{n}": 4 * v.median().item() for n, v in se.items()})
        o.update({f"ratio_{n}": (err.pow(2).mean().sqrt() / v.pow(2).mean().sqrt()).item() for n, v in se.items()})
        out.setdefault(k[0], []).append(o)
    return {m: np.array([np.mean([o[m] for o in out[i]]) for i in sorted(out)]) for m in o} if out else None


def jack_se(reps, full):
    """Delete-a-quarter jackknife: SE^2 = (n-d)/d * mean squared change, (n-d)/d = 3."""
    return (3 * ((reps - full) ** 2).mean(0)).sqrt()


def bias_slope(sets, refs, M):
    """E2 mechanism check: slope of log(raw weight / reference) on log(d_i/d_j) from the reference embedding (predicted 1).
    Uses off-diagonal weights above 0.1 in size with matching sign; one slope per network."""
    xy = {}
    for k, s in sets.items():
        if k[1] != M or k[3] != REAL or k[4] is not None:
            continue
        ref = refs[k[0]]
        d = ref["Q"][0][s["neurons"]].norm(dim=0) * (ref["Q"].shape[1] / len(s["neurons"])) ** 0.5
        ratio, pred = s["raw"][0] / ref["raw"][0], (d[:, None] / d[None]).log()
        ok = (ratio > 0) & (ref["raw"][0].abs() > 0.1) & ~torch.eye(8, dtype=bool)
        xy.setdefault(k[0], []).append((pred[ok], ratio[ok].log()))
    out = []
    for i in sorted(xy):
        x, y = (torch.cat(v) for v in zip(*xy[i]))
        out.append((((x - x.mean()) * (y - y.mean())).sum() / ((x - x.mean()) ** 2).sum()).item())
    return np.array(out)


def main():
    nets, N = study.load("nets"), study.load("nets")["N"]
    refs = {k[0]: v for k, v in read("ref").items()}
    for i, v in refs.items():
        v["conj"] = latent.conjugate(nets["W_rec"][i], v["Q"][0])
    e1, jack, ps, out = read("e1"), read("jack"), {}, {"N": N, "verdicts": {}}
    conds = sorted({(k[1], k[3]) for k in e1})
    A = {c: agreement(e1, refs, *c) for c in conds}
    out["e1"] = {f"M{M}_reps{q[0]}_noise{q[1]}": {m: ci(v) for m, v in a.items()} for (M, q), a in A.items()}
    out["ref_seed_agree"] = ci([r(v["w"][1:], v["w"][:1]).mean().item() for _, v in sorted(refs.items())])
    if (25, CLEAN) in A and (N, CLEAN) in A:
        hi, lo = A[(N, CLEAN)], A[(25, CLEAN)]
        dA, dR = hi["agree"] - lo["agree"], hi["r2"] - lo["r2"]
        out["H1a"] = {"agreement_drop": ci(dA), "r2_drop": ci(dR)}
        out["verdicts"]["H1a"] = bool(dA.mean() >= 0.10 and dR.mean() < 0.05)
        ps["H1a"] = max(p_greater(dA, 0.10), p_greater(-dR, -0.05))
    cov = {M: coverage(e1, jack, refs, M) for M in (25, 50)}
    if all(cov.values()):
        out["H1b"] = {f"M{M}": {m: ci(v) for m, v in c.items()} for M, c in cov.items()}
        out["H1b_raw_weights"] = {f"M{M}": {m: ci(v) for m, v in coverage(e1, jack, refs, M, "raw").items()} for M in cov}
        out["verdicts"]["H1b"] = all(bool(c["cover_seed"].mean() < 0.70 and (c["cover_jack"] - c["cover_seed"]).mean() >= 0.15) for c in cov.values())
        ps["H1b"] = max(max(p_greater(-c["cover_seed"], -0.70), p_greater(c["cover_jack"] - c["cover_seed"], 0.15)) for c in cov.values())
    shuf = read("shuf")
    if shuf:
        out["shuffled"] = {m: ci(v) for m, v in agreement(shuf, refs, N, CLEAN).items()}
    arms = {a: read("e2_" + a) for a in ("P", "R0", "R")}
    if all((0, 25, 0, REAL, None) in s and (0, N, 0, REAL, None) in s for s in arms.values()):
        B = {a: {M: agreement(s, refs, M, REAL) for M in sorted({k[1] for k in s})} for a, s in arms.items()}
        out["e2"] = {a: {f"M{M}": {m: ci(v) for m, v in x.items()} for M, x in b.items()} for a, b in B.items()}
        gain, loss = B["R"][25]["agree"] - B["P"][25]["agree"], B["P"][N]["agree"] - B["R"][N]["agree"]
        out["H2"] = {"gain_M25": ci(gain), "loss_all_neurons": ci(loss), "rescaling_alone_M25": ci(B["P"][25]["agree"] - B["P"][25]["agree_raw"]),
                     "free_vs_penalty_M25": ci(B["R"][25]["agree"] - B["R0"][25]["agree"]), "bias_slope_P": ci(bias_slope(arms["P"], refs, 25))}
        out["verdicts"]["H2"] = bool(gain.mean() >= 0.05 and out["H2"]["gain_M25"]["lo"] > 0 and loss.mean() <= 0.02)
        ps["H2"] = p_greater(gain)
        c = coverage(arms["R"], read("e2jack_R"), refs, 25)
        out["coverage_R_M25"] = c and {m: ci(v) for m, v in c.items()}
        out["tuned"] = {k: str(v) for k, v in study.load("tuned").items()}
    out["p_raw"], out["p_holm"] = ps, holm(ps)
    out["complete"] = {"H1a", "H1b", "H2"} <= set(out["verdicts"])
    common.save_json(os.path.join(study.RES, "summary.json"), out)
    for h, v in out["verdicts"].items():
        nums = {k: f"{x['mean']:.3f} [{x['lo']:.3f}, {x['hi']:.3f}]" for k, x in out[h].items() if "mean" in x}
        print(h, "SUPPORTED" if v else "REFUTED", f"Holm p={out['p_holm'][h]:.3g}", nums)
    print("all main tests present:", out["complete"])


if __name__ == "__main__":
    torch.set_num_threads(2)
    main()
