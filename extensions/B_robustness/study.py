"""Networks, simulated recordings and resumable fitting stages for E1 and E2.

    python study.py STAGE [--cap 2000]      STAGE is a key of STAGES below. Finished pieces are skipped on restart.
"""
import argparse
import itertools
import os
import sys
import time
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "src"))

import torch

import fitter
import trainer
from unify import common, latent, rnn, task

RES = os.path.join(HERE, "results")
CLEAN, REAL = (25, 0.0), (5, 1.0)          # (repeats per condition, noise SD / signal SD)
N_NETS, N_TUNE = 10, 2
P = dict(steps=7500, starts=30, ref_starts=60, jack_starts=10, jack=8, tune_starts=20, n_train=24, net_seed=6000,
         # Amended after the first ladder, (N, lr) = (200, .01), (200, .003), (100, .01), was exhausted: see DESIGN.md
         ladder=[dict(N=200, lr=0.003, cosine=1, spread=1.0)], rnn={})


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def seed_of(*key):
    return zlib.crc32(repr(key).encode())


def fit_cfg():
    c = common.load_json(os.path.join(HERE, "..", "..", "configs", "latent.json"))
    return {**c["fit"], "noise_rule": c["primary_variant"]}, c


def path(name):
    return os.path.join(RES, name + ".pt")


def save(name, obj):
    os.makedirs(RES, exist_ok=True)
    torch.save(obj, path(name) + ".tmp")
    os.replace(path(name) + ".tmp", path(name))


def load(name):
    return torch.load(path(name), map_location="cpu")


# ---------------------------------------------------------------- networks
def is_active(y):
    """Units whose SD is above 1% of the network's largest: silent units would not be recorded."""
    sd = y.flatten(1, 2).std(1)
    return sd > 0.01 * sd.amax(1, keepdim=True)


def train_nets(dev):
    """First 12 networks passing the reproduction's inclusion rule: 10 for results, then 2 for tuning only.
    Judged on the task and active units only."""
    if os.path.exists(path("nets")):
        return
    c, tried = fit_cfg()[1], []
    for rung in P["ladder"]:
        N = rung["N"]
        rc = {**c["rnn"], **rung, "n_nets": P["n_train"], "noise_rule": c["primary_variant"], **P["rnn"]}
        W, _, _ = trainer.train(rc, P["net_seed"], dev, log)
        g = common.generator(P["net_seed"] + 999, dev)
        u, z, _ = task.make_trials(P["n_train"], c["eval_repeats"], g, dev, rc["alpha"], rc["sigma_in"])
        s = rnn.noise_scale(rc["alpha"], rc["sigma_rec"], rc["noise_rule"])
        y = rnn.simulate(W["W_rec"], W["W_in"], u, rc["alpha"], s, g)
        zh = torch.einsum("bktn,bon->bkto", y, W["W_out"])
        r2, acc = rnn.task_r2(zh, z), (task.choice_right(zh) == task.choice_right(z[None])).float().mean(1)
        act = is_active(y)
        ok = (r2 >= c["include"]["min_task_r2"]) & (acc >= c["include"]["min_accuracy"]) & (act.sum(1) >= N // 4)
        tried.append({**rung, "task_r2": r2.cpu(), "accuracy": acc.cpu(), "active": act.sum(1).cpu(), "passed": int(ok.sum())})
        log(f"{rung}: {int(ok.sum())}/{len(ok)} pass; median r2 {r2.median():.3f}, active units {act.sum(1).float().median():.0f}")
        if ok.sum() >= N_NETS + N_TUNE:
            keep = ok.nonzero()[:N_NETS + N_TUNE, 0]
            return save("nets", {**{k: v[keep].cpu() for k, v in W.items()}, "active": act[keep].cpu(), "N": N, "tried": tried})
    save("nets_failed_amended", tried)
    sys.exit("Too few usable networks on every rung")


# ---------------------------------------------------------------- recordings
def record(nets, d, dev, cfg):
    """Simulate one recording. d: net, M, sub, q=(repeats, noise), optional jack, shuffle, ref.
    Neurons depend only on (net, M, sub), so clean and realistic recordings of a subset share neurons.
    Activity is multiplied by sqrt(N/M): a choice of units that keeps the latent circuit's own noise comparable."""
    N, i, M, (reps, sd) = nets["N"], d["net"], d["M"], d["q"]
    S = torch.arange(N)
    if M < N:
        a = nets["active"][i].nonzero()[:, 0]
        S = a[torch.randperm(len(a), generator=torch.Generator().manual_seed(seed_of("neurons", i, M, d["sub"])))[:M]]
        if len(S) < M:
            raise ValueError(f"network {i} has only {len(a)} active units, {M} wanted")
    W = {k: nets[k][i:i + 1].to(dev) for k in ("W_rec", "W_in", "W_out")}
    g = torch.Generator(device=dev).manual_seed(seed_of("trials", i, M, d["sub"], d["q"], bool(d.get("ref"))))
    s, out, sig = rnn.noise_scale(cfg["alpha"], cfg["sigma_rec"], cfg["noise_rule"]), {"neurons": S}, None
    for part, r in (("fit", reps), ("val", 1 if sd else 5), ("test", 5)):
        u, _, _ = task.make_trials(1, r, g, dev, cfg["alpha"])
        y = rnn.simulate(W["W_rec"], W["W_in"], u, cfg["alpha"], s, g)[0]
        z, y = y @ W["W_out"][0].T, y[..., S.to(dev)] * (N / len(S)) ** 0.5
        sig = y.flatten(0, 1).std(0) if sig is None else sig
        if part == "test":
            out["test_clean"] = (u[0], y, z)
        out[part] = (u[0], y + sd * sig * torch.randn(y.shape, generator=g, device=dev), z)
    h = torch.Generator().manual_seed(seed_of("resample", i, M, d["sub"], d["q"], d.get("jack"), d.get("shuffle")))
    if d.get("shuffle"):
        u, y, z = out["fit"]
        out["fit"] = (u, y[torch.randperm(len(y), generator=h).to(dev)], z)
    if d.get("jack") is not None:                             # drop a quarter of neurons and of trials
        n = torch.randperm(len(S), generator=h)[len(S) // 4:].sort().values
        t = torch.randperm(len(out["fit"][0]), generator=h)[len(out["fit"][0]) // 4:].to(dev)
        c = (len(S) / len(n)) ** 0.5
        out = {k: (v[0], v[1][..., n.to(dev)] * c, v[2]) for k, v in out.items() if k != "neurons"}
        out["fit"], out["neurons"] = tuple(v[t] for v in out["fit"]), S[n]
    return out


def fit_piece(name, nets, ds, starts, dev, arm):
    """Fit one batch of equally sized recordings; keep every start's weights and the ten best embeddings."""
    if os.path.exists(path(name)):
        return
    t, cfg = time.time(), fit_cfg()[0]
    rec = [record(nets, d, dev, cfg) for d in ds]
    part = lambda k: tuple(torch.stack([r[k][j] for r in rec]) for j in range(3))
    log(f"{name}: {len(ds)} recordings x {starts} starts, {len(rec[0]['neurons'])} neurons")
    # the seed depends on the recordings, not the arm: arms share starting points, trial order and latent noise
    C = fitter.fit(*part("fit"), starts, cfg, P["steps"], seed_of("fit", ds), arm["kind"], arm.get("lr"), arm.get("l_y"), arm.get("lam"), log)
    g = common.generator(1, dev)
    u, y, _ = part("val")
    val = latent.evaluate(C, u, y, cfg, g).nan_to_num(-1e9)
    order = val.argsort(1, descending=True)[:, :10]
    top = {k: v[torch.arange(len(ds), device=dev)[:, None], order] for k, v in C.items()}
    out = {"val": val, "order": order, "Q_top": top["Q"], "w_rec": C["w_rec"],
           "w_in": torch.diagonal(C["w_in"][:, :, :6], dim1=2, dim2=3), "w_out": torch.diagonal(C["w_out"][..., -2:], dim1=2, dim2=3)}
    for k in ("test", "test_clean"):
        u, y, z = part(k)
        out["r2_" + k] = latent.evaluate(top, u, y, cfg, g)
    b = {k: v[:, 0] for k, v in top.items()}
    x = rnn.simulate(b["w_rec"], b["w_in"], u, cfg["alpha"], rnn.noise_scale(cfg["alpha"], cfg["sigma_rec"], cfg["noise_rule"]), g)
    zh = torch.einsum("bktn,bon->bkto", x, b["w_out"])
    out["choice_match"] = (task.choice_right(zh) == task.choice_right(z)).float().mean(1)
    save(name, {**{k: v.cpu() for k, v in out.items()}, "neurons": [r["neurons"] for r in rec], "ds": ds, "arm": arm, "seconds": time.time() - t})
    log(f"{name}: done in {time.time() - t:.0f} s; median best val r2 {val.amax(1).median():.3f}")


def run_set(name, ds, starts, dev, cap, arm=None):
    """Split recordings into equally shaped batches of at most `cap` fits (fewer when many neurons are recorded)."""
    nets, groups = load("nets"), {}
    for d in ds:
        d = {**d, "M": nets["N"] if d["M"] == "all" else d["M"]}
        if d["M"] < nets["N"] or d["sub"] == 0:
            groups.setdefault((d["M"], d["q"]), []).append(d)
    for (M, q), v in groups.items():
        size = max(1, int(cap * min(1, 60 / M)) // starts)
        for b in range(0, len(v), size):
            fit_piece(f"{name}_M{M}_r{q[0]}_s{q[1]}_{b // size}", nets, v[b:b + size], starts, dev, arm or {"kind": "orth"})


# ---------------------------------------------------------------- stages
def grid(Ms, qs, nets=None, subs=2, **kw):
    return [dict(net=i, M=M, sub=s, q=q, **kw) for M in Ms for q in qs for i in (nets or range(N_NETS)) for s in range(1 if M == "all" else subs)]


def jackknife(Ms):
    return [dict(d, jack=j) for d in grid(Ms, [REAL]) for j in range(P["jack"])]


def tuned():
    t = load("tuned")
    return {"P": {"kind": "orth", **t["P"]}, "R": {"kind": "relax", **t["R"]}, "R0": {"kind": "relax", "lr": t["R"]["lr"], "lam": 0.0}}


def tune(dev, cap):
    """Nine settings per arm on the two tuning networks, chosen by validation r2 on the recorded (noisy) data."""
    grids = {"P": ("orth", "lr", (0.01, 0.02, 0.04), "l_y", (0.5, 1.0, 2.0)),
             "R": ("relax", "lr", (0.01, 0.02, 0.04), "lam", (1e-4, 1e-3, 1e-2))}
    best, base = {}, grid([25], [REAL], range(N_NETS, N_NETS + N_TUNE), 4)
    for arm, (kind, k1, v1, k2, v2) in grids.items():
        score = {}
        for a, b in itertools.product(v1, v2):
            n = f"tune_{arm}_{a}_{b}"
            run_set(n, base, P["tune_starts"], dev, max(cap, len(base) * P["tune_starts"]), {"kind": kind, k1: a, k2: b})
            score[(a, b)] = load(f"{n}_M25_r5_s1.0_0")["val"].amax(1).mean().item()
        a, b = max(score, key=score.get)
        best[arm], best["scores_" + arm] = {k1: a, k2: b}, score
        log(f"tuned {arm}: {best[arm]} (val r2 {score[(a, b)]:.4f}, range {min(score.values()):.4f} to {max(score.values()):.4f})")
    save("tuned", best)


def e2(dev, cap, Ms):
    for a, arm in tuned().items():
        run_set(f"e2_{a}", grid(Ms, [REAL]), P["starts"], dev, cap, arm)


STAGES = {
    "nets": lambda dev, cap: train_nets(dev),
    "e1_ref": lambda dev, cap: run_set("ref", grid(["all"], [CLEAN], ref=True), P["ref_starts"], dev, cap),
    "e1_clean": lambda dev, cap: run_set("e1", grid([25, 50, "all"], [CLEAN]), P["starts"], dev, cap),
    "e1_real": lambda dev, cap: run_set("e1", grid([25, 50, "all"], [REAL]), P["starts"], dev, cap),
    "e1_shuffle": lambda dev, cap: run_set("shuf", grid(["all"], [CLEAN], shuffle=True), P["starts"], dev, cap),
    "e1_jack": lambda dev, cap: run_set("jack", jackknife([25, 50]), P["jack_starts"], dev, cap),
    "e2_tune": tune,
    "e2_fit": lambda dev, cap: e2(dev, cap, [25, 50, "all"]),
    "e2_jack": lambda dev, cap: run_set("e2jack_R", jackknife([25]), P["jack_starts"], dev, cap, tuned()["R"]),
    # full version only (secondary results)
    "x_sizes": lambda dev, cap: run_set("e1", grid([12, 100], [CLEAN, REAL]), P["starts"], dev, cap),
    "x_noise": lambda dev, cap: run_set("e1", grid([50], [(5, 0.5), (5, 2.0), (1, 1.0), (25, 1.0)]), P["starts"], dev, cap),
    "x_starts": lambda dev, cap: run_set("e1s100", grid([25, 50], [REAL]), 100, dev, cap),
    "x_e2": lambda dev, cap: e2(dev, cap, [12, 100]),
}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=list(STAGES))
    ap.add_argument("--cap", type=int, default=2000)
    a = ap.parse_args()
    if not torch.cuda.is_available():
        sys.exit("No GPU visible")
    torch.set_num_threads(2)
    STAGES[a.stage](torch.device("cuda"), a.cap)
    log(f"stage {a.stage} finished; peak GPU {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
