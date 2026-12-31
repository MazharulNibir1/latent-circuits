"""Brief CPU tests, in one process. One thread: multithreaded MKL fails on batched 200 x 200 solves on this CPU (SLASWP error)."""
import numpy as np
import pytest
import torch

torch.set_num_threads(1)
import paths  # noqa: F401
import analyse
import genfit
import planted as pl
import run
from unify import latent, rnn, task
from unify.common import generator

cpu, quiet = torch.device("cpu"), dict(log=lambda s: None)


def test_generalised_fit_matches_reproduction():
    g = generator(0, cpu)
    u, _, _ = task.make_trials(2, 1, g, cpu)
    y, z, c = torch.rand(2, 72, 75, 10), torch.rand(2, 72, 75, 2), {**run.CFG, "epochs": 2}
    a, b = latent.fit(u, y, z, 3, c, generator(1, cpu), **quiet), genfit.fit(u, y, z, 3, c, generator(1, cpu), **quiet)
    assert all(torch.allclose(a[k], b[k], atol=1e-5) for k in a)
    assert torch.allclose(latent.evaluate(a, u, y, c, generator(2, cpu)), genfit.evaluate(a, u, y, c, generator(2, cpu)), atol=1e-4)


def test_clustered_embedding_is_exact_and_mixing_is_not():
    g = generator(0, cpu)
    w, w_in = pl.start_e2(g)[None], pl.io(8)[0][None]
    u, _, _ = task.make_trials(1, 1, g, cpu)
    x = rnn.simulate(w, w_in, u, .2, 0., g)
    for deg, exact in ((0, True), (90, False)):
        Q = pl.mixed_Q(50, 8, deg, g)[None]
        assert torch.allclose(Q[0].T @ Q[0], torch.eye(8), atol=1e-5)
        P = pl.embed(w, Q)
        y = rnn.simulate(P["W_rec"], P["W_in"], u, .2, 0., g)
        assert torch.allclose(y, x @ Q.transpose(1, 2)[:, None], atol=1e-3) == exact
        assert torch.allclose(y @ Q[:, None], genfit.simulate(w, w_in, u, .2, 0., g, Q), atol=1e-3)     # Fact 1


def test_families_differ_only_in_context_target():
    E, L = pl.template("early")[0], pl.template("late")[0]
    assert E.sum() == L.sum() and (E != L).nonzero()[:, 1].max() < 2
    for fam in ("early", "late"):
        g = generator(3, cpu)
        Q = torch.stack([pl.clustered_Q(60, 12, g) for _ in range(6)])
        clean = torch.stack([pl.start_e1(fam, g, jitter=0.0)] * 6)
        acc, ratio = pl.check(clean, Q, 0, cpu, 2)          # the unjittered circuit does the task by the intended mechanism
        assert acc.median() > .9
        assert ratio.max() < .3 if fam == "early" else ratio.min() > .8
        A, S = pl.template(fam)                             # training keeps the forbidden links at zero and the signs fixed
        w = pl.train(torch.stack([pl.start_e1(fam, g) for _ in range(6)]), Q, A, S, 3, 0, cpu, bs=32, **quiet)
        assert (w[:, A == 0] == 0).all() and (w * S >= 0).all()


def test_scoring_rules():
    assert [analyse.h1a(s) for s in (.5, .3, .1)] == ["supported", "inconclusive", "refuted"]
    assert analyse.auc(np.array([3., 4]), np.array([1., 2])) == 1 and analyse.auc(np.ones(3), np.ones(3)) == .5


def test_whole_pipeline_tiny(tmp_path):
    t = ["--tiny", "--device", "cpu", "--out", str(tmp_path)]
    for c in (["smoke"], ["plant-e1"], ["plant-e2"], *[["fit-e1", "--family", f, "--part", "0"] for f in ("early", "late", "hybrid")],
              ["control-e1", "--family", "late"], *[["fit-e2", "--deg", str(d)] for d in run.ANGLES], ["fit-e2", "--arm", "B", "--deg", "45"],
              ["fit-e2", "--deg", "90", "--N", "200"], ["oracle-e2"]):
        run.main([*c, *t])
    s = analyse.main(str(tmp_path))
    assert s["E1"]["H1a"] == "incomplete" and "verdict" in s["E2"]["H2b"]
    with pytest.raises(SystemExit):
        run.main(["plant-e1", "--not-after", "00:00", *t])
