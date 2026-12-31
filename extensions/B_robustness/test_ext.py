import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyse
import fitter
import study
import trainer
from unify import exp_latent, latent, rnn, task

torch.set_num_threads(2)
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CFG = study.fit_cfg()[0]


def problem(R=2, F=3, K=5, M=12, dtype=torch.float64):
    g = torch.Generator(device=DEV).manual_seed(0)
    u, y, z = (torch.rand(R, K, 20, m, generator=g, device=DEV).to(dtype) for m in (6, M, 2))
    p = {k: v.detach().to(dtype).requires_grad_() for k, v in latent.init(R * F, M, 8, g, DEV).items()}
    p["S"] = (0.2 * torch.randn(R * F, 8, 8, generator=g, device=DEV)).to(dtype).requires_grad_()
    return p, u, y, z


@pytest.mark.parametrize("kind", ["orth", "relax"])
def test_gradients_match_autograd_through_the_reproduction_model(kind):
    p, u, y, z = problem()
    R, F, l_y, lam = 2, 3, torch.linspace(.5, 2, 6, device=DEV).double(), torch.linspace(0, .1, 6, device=DEV).double()
    mz, ny, g = fitter.loss_and_grads(p, u, y, z, F, CFG, kind, l_y, lam)
    B, yb, zb = R * F, y.repeat_interleave(F, 0), z.repeat_interleave(F, 0)
    w_in = torch.cat([torch.diag_embed(p["w_in"]), torch.zeros(B, 2, 6, device=DEV).double()], 1)
    w_out = torch.cat([torch.zeros(B, 2, 6, device=DEV).double(), torch.diag_embed(p["w_out"])], 2)
    x = rnn.simulate(p["w_rec"], w_in, u.repeat_interleave(F, 0), CFG["alpha"], 0.0, None)
    C, K = fitter.embedding(p, 8, kind)
    sse = ((yb - torch.einsum("bktn,bmn->bktm", x, C)) ** 2).sum((1, 2, 3))
    ny2 = sse / ((yb - yb.mean((1, 2), keepdim=True)) ** 2).sum((1, 2, 3))
    mz2 = ((torch.einsum("bktn,bon->bkto", x, w_out) - zb) ** 2).sum((1, 2, 3)) / (5 * 20)
    loss = mz2 + l_y * ny2
    if kind == "relax":
        G = C.transpose(1, 2) @ C
        assert torch.allclose(torch.diagonal(G, dim1=1, dim2=2), torch.ones(B, 8, device=DEV).double())
        loss = loss + lam * 12 / 2 * (torch.triu(G, 1) ** 2).sum((1, 2))
    names = ["B", "w_rec", "w_in", "w_out"] + (["S"] if kind == "relax" else [])
    auto = torch.autograd.grad(loss.sum(), [p[k] for k in names])
    assert torch.allclose(mz, mz2) and torch.allclose(ny, ny2)
    for k, a in zip(names, auto):
        assert torch.allclose(g[k], a, rtol=1e-8, atol=1e-12), k


def test_relaxed_model_starts_at_the_published_one():
    p, u, y, z = problem()
    p["S"] = torch.zeros_like(p["S"]).requires_grad_()
    one, zero = torch.ones(6, device=DEV).double(), torch.zeros(6, device=DEV).double()
    a, b = (fitter.loss_and_grads(p, u, y, z, 3, CFG, k, one, zero) for k in ("orth", "relax"))
    assert torch.allclose(a[1], b[1]) and all(torch.allclose(a[2][k], b[2][k]) for k in a[2])


def test_adam_matches_torch():
    a = torch.randn(3, 4, 4, device=DEV)
    b, p = a.clone().requires_grad_(), {"a": a.clone()}
    mine, ref = fitter.Adam(p, torch.full((3,), .02, device=DEV), 1e-3), torch.optim.Adam([b], lr=.02, weight_decay=1e-3)
    for i in range(20):
        g = torch.sin(b.detach() * (i + 1))
        b.grad = g.clone()
        ref.step()
        mine.step({"a": g})
    assert torch.allclose(p["a"], b.detach(), atol=1e-5)


def test_large_penalty_keeps_columns_orthogonal():
    _, u, y, z = problem(dtype=torch.float32)
    off = []
    for lam in (0.0, 100.0):
        Q = fitter.fit(u, y, z, 3, CFG, 60, 0, "relax", lam=lam, log=lambda s: None)["Q"].flatten(0, 1)
        G = Q.transpose(1, 2) @ Q
        assert torch.allclose(torch.diagonal(G, dim1=1, dim2=2), torch.ones(6, 8, device=DEV), atol=1e-4)
        off.append(torch.triu(G, 1).abs().max().item())
    assert off[1] < 0.02 < off[0]


def test_fixing_node_scale_removes_only_the_rescaling():
    C = {k: v[0].cpu() for k, v in exp_latent.planted_circuit(torch.device("cpu")).items()}
    w, wi, wo = C["W_rec"], torch.diagonal(C["W_in"][:6]) * 0.7, torch.diagonal(C["W_out"][:, 6:]) * 1.3
    c = torch.tensor([.5, 2, 1.5, .8, 1, 3, .6, 1.2])
    a = analyse.fix_scale(w, wi, wo)
    b = analyse.fix_scale(w * c[:, None] / c[None], wi * c[:6], wo / c[6:])
    assert torch.allclose(a, b, atol=1e-5) and not torch.allclose(a, w)


def test_jackknife_se_is_right_for_a_sample_mean():
    g = torch.Generator().manual_seed(0)
    est = []
    for _ in range(400):
        x = torch.randn(200, generator=g)
        reps = torch.stack([x[torch.randperm(200, generator=g)[50:]].mean() for _ in range(8)])
        est.append(analyse.jack_se(reps, x.mean()) ** 2)
    assert abs(torch.stack(est).mean().sqrt().item() * 200 ** 0.5 - 1) < 0.08


def test_whole_pipeline_on_tiny_networks(tmp_path, monkeypatch, capsys):
    """Every core stage, a restart, and the analysis. Numbers are meaningless; only the plumbing is checked."""
    monkeypatch.setattr(study, "RES", str(tmp_path))
    monkeypatch.setattr(study, "P", dict(steps=3, starts=11, ref_starts=11, jack_starts=10, jack=2, tune_starts=10, n_train=12, rnn={}, ladder=[]))
    monkeypatch.setattr(study, "log", lambda *a: None)
    nets = {"N": 60, "active": torch.ones(12, 60, dtype=torch.bool)}
    W, _ = rnn.init_params(12, 60, 0, torch.device("cpu"), radius=0.8)
    study.save("nets", {**nets, **{k: v.detach() for k, v in W.items()}})
    a = study.record(study.load("nets"), dict(net=0, M=25, sub=0, q=study.CLEAN), DEV, CFG)
    b = study.record(study.load("nets"), dict(net=0, M=25, sub=0, q=study.REAL), DEV, CFG)
    j = study.record(study.load("nets"), dict(net=0, M=25, sub=0, q=study.REAL, jack=0), DEV, CFG)
    assert torch.equal(a["neurons"], b["neurons"]) and len(j["neurons"]) == 19 and len(j["fit"][0]) == 270 and len(b["fit"][0]) == 360
    noise = (b["test"][1] - b["test_clean"][1]).std((0, 1)) / b["fit"][1].std((0, 1))
    assert (noise < 1).all() and (noise > 0.55).all()               # noise SD = signal SD, so 1/sqrt(2) of the total
    monkeypatch.setattr(study, "N_NETS", 3)
    monkeypatch.setattr(study, "CLEAN", (1, 0.0))
    monkeypatch.setattr(analyse, "CLEAN", (1, 0.0))
    for s in ("e1_ref", "e1_clean", "e1_real", "e1_shuffle", "e1_jack", "e2_tune", "e2_fit", "e2_jack"):
        study.STAGES[s](DEV, 400)
    files = {f: os.path.getmtime(tmp_path / f) for f in os.listdir(tmp_path)}
    study.STAGES["e1_clean"](DEV, 400)                              # restart: nothing is refitted
    assert files == {f: os.path.getmtime(tmp_path / f) for f in os.listdir(tmp_path)}
    analyse.main()
    assert "all main tests present: True" in capsys.readouterr().out


def test_network_training_applies_the_inclusion_rule_and_ladder(tmp_path, monkeypatch):
    monkeypatch.setattr(study, "RES", str(tmp_path))
    monkeypatch.setattr(study, "log", lambda *a: None)
    monkeypatch.setattr(study, "P", dict(n_train=13, net_seed=1, rnn={"epochs": 1, "train_repeats": 1}, ladder=[dict(N=20, lr=.01), dict(N=24, lr=.003, cosine=1, spread=1.0)]))
    with pytest.raises(SystemExit):                                 # one epoch cannot pass
        study.train_nets(DEV)
    assert [t["N"] for t in study.load("nets_failed_amended")] == [20, 24] and not os.path.exists(study.path("nets"))
    fc, c = study.fit_cfg()
    monkeypatch.setattr(study, "fit_cfg", lambda: (fc, {**c, "include": {"min_task_r2": -1e9, "min_accuracy": 0}}))
    study.train_nets(DEV)
    n = study.load("nets")
    assert n["N"] == 20 and n["W_rec"].shape == (12, 20, 20) and n["active"].shape == (12, 20)


def test_trainer_takes_the_same_steps_as_the_reproduction():
    rc = {**study.fit_cfg()[1]["rnn"], "N": 20, "n_nets": 2, "epochs": 2, "train_repeats": 3, "noise_rule": "code"}
    ref, _, _ = rnn.train(rc, 3, DEV, log=lambda s: None)
    mine, _, _ = trainer.train(rc, 3, DEV, log=lambda s: None)
    assert all(torch.allclose(ref[k], mine[k], atol=2e-5) for k in ref)


def test_trainer_schedule_and_clipping_reach_only_their_own_networks():
    rc = {**study.fit_cfg()[1]["rnn"], "N": 20, "n_nets": 1, "epochs": 2, "train_repeats": 3, "noise_rule": "code", "sigma_rec": 0.0}
    a, _, _ = trainer.train(rc, 3, DEV, log=lambda s: None)
    b, _, _ = trainer.train(rc, 3, DEV, log=lambda s: None, lr=[.01, .01, .01], cosine=[0, 1, 0], clip=[float("inf"), float("inf"), .01], copies=3)
    d = [(b["W_rec"][i] - a["W_rec"][0]).abs().max().item() for i in range(3)]
    assert d[0] < 2e-5 < min(d[1:])


def test_initial_weights_match_the_reproduction_unless_spread_is_set():
    ref, _ = rnn.init_params(2, 30, 5, DEV)
    a, b = (trainer.init_params(2, 30, 5, DEV, s)[0] for s in (None, 0.5))
    assert all(torch.allclose(ref[k], a[k], atol=1e-5) for k in ref) and not torch.allclose(a["W_in"], b["W_in"], atol=1e-3)
    rel = lambda N, s: (lambda w: (w.std() / w.mean()).item())(trainer.init_params(1, N, 5, DEV, s)[0]["W_in"])
    assert rel(400, None) < 0.06 and abs(rel(400, 0.141) - 0.141) < 0.01
