#!/usr/bin/env python
"""Score H1a, H1b, H2a, H2b by the rules fixed in DESIGN.md. Writes results/summary.json and prints a short summary."""
import os
import sys

import numpy as np
import paths
import torch
from scipy.stats import rankdata, wilcoxon
from unify.common import save_json

ANGLES, CONF, LOST = [0, 22.5, 45, 67.5, 90], 0.93, 0.80


def load(out, name):
    f = os.path.join(out, name + ".pt")
    r = torch.load(f, weights_only=False) if os.path.exists(f) else None
    return r if r and r["n"] else (r if r is not None and name.startswith("fit_e2") else None)


def wilson(k, n, z=1.96):
    p, d = k / n, 1 + z * z / n
    c, h = p + z * z / (2 * n), z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [(c - h) / d, (c + h) / d]


def boot(x, rng, B=10000):
    x = np.asarray(x)
    return np.quantile(np.median(x[rng.integers(len(x), size=(B, len(x)))], axis=1), [0.025, 0.975]).tolist()


def auc(pos, neg):
    r = rankdata(np.concatenate([pos, neg]))[:len(pos)].sum()
    return float((r - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def describe(v, rng):
    v = np.asarray(v, float)
    return {"median": float(np.median(v)), "ci": boot(v, rng), "all": v.tolist()}


def h1a(share):
    return "supported" if share >= 0.5 else "refuted" if share <= 0.1 else "inconclusive"


def e1(out_dir, rng):
    keys = ("r2", "agree", "motif_c5", "ratio_true", "ratio_proj", "ratio_circuit", "ratio_decoder", "pert_error", "load_sensory", "load_relay")
    D, out = {}, {}
    for fam in ("early", "late", "hybrid"):
        parts = [r for r in (load(out_dir, f"fit_e1_{fam}_{p}") for p in (0, 1)) if r]
        if not parts:
            continue
        d = D[fam] = {k: torch.cat([p[k] for p in parts]).double().numpy() for k in keys}
        good = (d["r2"] >= CONF) & (d["motif_c5"] > 0)
        hit = good & (d["ratio_circuit"] < 0.5)
        out[fam] = {"n": len(hit), "parts": len(parts), **{k: describe(v, rng) for k, v in d.items()},
                    "reports_suppression": {"k": int(hit.sum()), "share": float(hit.mean()), "wilson": wilson(hit.sum(), len(hit)), "c5_only_share": float(good.mean())}}
        c = load(out_dir, f"control_e1_{fam}")
        if c:
            out[fam]["control_12_nodes"] = {k: describe(c[k], rng) for k in ("r2", "agree", "recovery")}
    if "late" in D:
        out["H1a"] = h1a(out["late"]["reports_suppression"]["share"]) if out["late"]["parts"] == 2 else "incomplete"
    if {"early", "late"} <= set(D):
        L, E = D["late"], D["early"]
        diff = lambda i, j: auc(L["pert_error"][i], E["pert_error"][j]) - auc(1 - L["r2"][i], 1 - E["r2"][j])
        a, b = np.arange(len(L["r2"])), np.arange(len(E["r2"]))
        ci = np.quantile([diff(rng.integers(len(a), size=len(a)), rng.integers(len(b), size=len(b))) for _ in range(5000)], [0.025, 0.975]).tolist()
        d0 = diff(a, b)
        out["H1b"] = {"auc_perturbation": auc(L["pert_error"], E["pert_error"]), "auc_misfit": auc(1 - L["r2"], 1 - E["r2"]), "difference": d0, "ci": ci,
                      "verdict": "incomplete" if out["H1a"] == "incomplete" or out["early"]["parts"] < 2 else "refuted" if d0 <= 0 else "supported" if ci[0] > 0 else "inconclusive",
                      "note": "only meaningful if H1a is not refuted"}
    return out


def e2(out_dir, rng):
    out, silent, conf = {}, [], []
    for arm, N, deg in [("A", 50, d) for d in ANGLES] + [("B", 50, d) for d in ANGLES[1:]] + [("A", 200, 90)]:
        r = load(out_dir, f"fit_e2_{arm}_N{N}_{deg}")
        if r is None:
            continue
        out[f"{arm}_N{N}_{deg}"] = q = {"n": r["n"], "accuracy_all_candidates": r["acc_all"].tolist()}
        if r["n"] == 0:
            continue
        q.update({k: describe(v, rng) for k, v in r.items() if isinstance(v, torch.Tensor) and v.ndim == 1 and len(v) == r["n"]})
        if (arm, N) == ("A", 50) and r["n"] >= 5 and q["r2"]["median"] >= CONF and q["agree"]["median"] >= CONF:
            conf.append(deg)
            if q["recovery"]["median"] < LOST:
                silent.append(deg)
    done = all(f"A_N50_{d}" in out for d in ANGLES)
    out["H2a"] = {"high_confidence_angles": conf, "silent_failure_angles": silent, "verdict": "incomplete" if not done else
                  "untestable (no high-confidence angle)" if not conf else "supported" if silent else "refuted"}
    o = load(out_dir, "oracle_e2")
    if o:
        g = (o["recovery"] - load(out_dir, f"fit_e2_A_N50_{o['deg']}")["recovery"]).double().numpy()
        m = float(np.median(g))
        out["H2b"] = {"deg": o["deg"], "gain": describe(g, rng), "wilcoxon_p": float(wilcoxon(g).pvalue) if len(g) > 4 else None,
                      "verdict": "supported" if m >= 0.10 else "refuted" if m < 0.05 else "inconclusive"}
    return out


def main(out_dir):
    rng = np.random.default_rng(0)
    s = {"E1": e1(out_dir, rng), "E2": e2(out_dir, rng)}
    save_json(os.path.join(out_dir, "summary.json"), s)
    for f in ("early", "late", "hybrid"):
        if f in s["E1"]:
            q = s["E1"][f]
            print(f"E1 {f}: n={q['n']} r2={q['r2']['median']:.3f} reports suppression {q['reports_suppression']['k']}/{q['n']}")
    for k, q in s["E2"].items():
        if k[0] in "AB" and q["n"]:
            print(f"E2 {k}: n={q['n']} r2={q['r2']['median']:.3f} agree={q['agree']['median']:.3f} recovery={q['recovery']['median']:.3f}")
    print("H1a", s["E1"].get("H1a"), "| H1b", s["E1"].get("H1b", {}).get("verdict"), "| H2a", s["E2"]["H2a"]["verdict"], "| H2b", s["E2"].get("H2b", {}).get("verdict"))
    return s


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(paths.HERE, "results"))
