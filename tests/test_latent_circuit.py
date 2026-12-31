"""Task, RNN and latent-circuit inference."""
import math

import torch

from unify import exp_latent as el, latent, rnn, task
from unify.common import corr, generator, random_orthonormal

CFG = dict(n=8, alpha=0.2, sigma_rec=0.15, batch_size=128, lr=0.02, weight_decay=0.001, l_y=1.0, noise_rule="code", epochs=1)


def test_task_definition(dev):
    u, z, (ctx, mc, cc) = task.make_trials(1, 2, generator(0, dev), dev, sigma_in=0.0)
    assert u.shape == (1, 144, 75, 6) and len(mc.unique()) == 6
    k = int(((ctx == 0) & (mc > 0.15) & (cc < -0.15)).nonzero()[0])         # motion right, colour green, attend motion
    assert torch.allclose(u[0, k, 10], torch.tensor([1.2, .2, .2, .2, .2, .2], device=dev))
    assert torch.allclose(u[0, k, 40], torch.tensor([.2, .2, .8, .6, .6, .8], device=dev))
    assert torch.allclose(z[k, -1], torch.tensor([1.2, 0.2], device=dev))   # follows motion, not colour
    k2 = int(((ctx == 1) & (mc > 0.15) & (cc < -0.15)).nonzero()[0])
    assert torch.allclose(z[k2, -1], torch.tensor([0.2, 1.2], device=dev))


def test_psychometric_layout(dev):
    ctx, mc, cc = task.conditions(3, dev)
    p = task.psychometric((mc > 0).float(), ctx, mc, cc)
    assert p.shape == (2, 6, 6) and (p[:, 3:] == 1).all() and (p[:, :3] == 0).all()
    p = task.psychometric((cc > 0).float(), ctx, mc, cc)
    assert el.colour_sensitivity(p).item() == 1


def test_noise_rules_differ_by_factor_five():
    assert math.isclose(rnn.noise_scale(.2, .15, "paper") / rnn.noise_scale(.2, .15, "code"), 5)


def test_rnn_steady_state_matches_linear_solution(dev):
    """With all units active and constant input, y* = (I - W)^-1 W_in u."""
    g = generator(0, dev)
    W, B = 0.02 * torch.rand(1, 20, 20, generator=g, device=dev), torch.rand(1, 20, 6, generator=g, device=dev)
    y = rnn.simulate(W, B, torch.ones(1, 1, 400, 6, device=dev), 0.2, 0.0, g)[0, 0, -1]
    want = torch.linalg.solve(torch.eye(20, device=dev) - W[0], B[0].sum(1))
    assert torch.allclose(y, want, rtol=1e-4)


def test_dale_law_and_masks_survive_training(dev):
    cfg = dict(n_nets=2, N=50, alpha=.2, sigma_rec=.15, sigma_in=.01, train_repeats=2, epochs=3, batch_size=72, lr=.01,
               weight_decay=.001, lambda_r=.05, lambda_orth=1.0, noise_rule="code")
    P, sign, _ = rnn.train(cfg, 0, dev, log=lambda s: None)
    assert (P["W_rec"] * sign >= 0).all() and (P["W_in"] >= 0).all() and (P["W_out"] >= 0).all()
    assert (torch.diagonal(P["W_rec"], dim1=1, dim2=2) == 0).all() and (P["W_out"][:, :, 40:] == 0).all()
    P0, _ = rnn.init_params(1, 50, 0, dev)
    assert abs(torch.linalg.eigvals(P0["W_rec"][0].detach()).abs().max().item() - 1.5) < 1e-3


def test_batched_networks_are_independent(dev):
    """The gradient of network 0 is the same alone as in a batch, and all parameters receive gradient."""
    P, _ = rnn.init_params(3, 50, 0, dev)
    u, z, _ = task.make_trials(3, 1, generator(0, dev), dev)
    def grads(sel):
        Q = {k: v.detach()[sel].clone().requires_grad_(True) for k, v in P.items()}
        zh = torch.einsum("bktn,bon->bkto", rnn.simulate(Q["W_rec"], Q["W_in"], u[sel], .2, 0.0, None), Q["W_out"])
        ((((zh - z) ** 2).mean((1, 2, 3))) + rnn.orthogonality_penalty(Q)).sum().backward()
        return {k: v.grad[0] for k, v in Q.items()}
    one, many = grads([0]), grads([0, 1, 2])
    for k in one:
        assert one[k].abs().sum() > 0 and torch.allclose(one[k], many[k], rtol=1e-3, atol=1e-6)


def test_cayley_is_orthonormal_and_differentiable(dev):
    B = torch.rand(4, 50, 50, device=dev, dtype=torch.float64, requires_grad=True)
    Q = latent.cayley(B, 8)
    assert torch.allclose(Q.transpose(1, 2) @ Q, torch.eye(8, device=dev, dtype=torch.float64).expand(4, 8, 8), atol=1e-10)
    A = (B - B.transpose(1, 2))[0]
    I = torch.eye(50, device=dev, dtype=torch.float64)
    assert torch.allclose(Q[0], ((I + A) @ torch.linalg.inv(I - A))[:, :8])
    (Q ** 3).sum().backward()
    assert B.grad.abs().sum() > 0


def test_fast_loss_equals_direct_loss(dev):
    g = generator(3, dev)
    Q, x, y = random_orthonormal(1, 50, 8, g, dev)[0].double(), torch.randn(500, 8, device=dev).double(), torch.randn(500, 50, device=dev).double()
    fast = (y ** 2).sum() - 2 * (Q * (y.T @ x)).sum() + (x ** 2).sum()
    assert torch.allclose(fast, ((y - x @ Q.T) ** 2).sum())


def test_perturbation_mapping_identity(dev):
    """Changing W by Q dw Q^T changes the conjugated matrix by exactly dw, with rank one per source node."""
    g = generator(4, dev)
    Q, W = random_orthonormal(1, 50, 8, g, dev), torch.randn(1, 50, 50, generator=g, device=dev)
    dw = torch.zeros(1, 8, 8, device=dev)
    dw[0, el.RED, el.CTX_M], dw[0, el.GREEN, el.CTX_M] = 0.7, 0.4
    dW = latent.perturbation(Q, dw)
    assert torch.allclose(latent.conjugate(W + dW, Q) - latent.conjugate(W, Q), dw, atol=1e-5)
    assert torch.linalg.matrix_rank(dW[0], rtol=1e-4) == 1


def test_planted_circuit_solves_task_by_suppression(dev):
    g = generator(5, dev)
    C = el.planted_circuit(dev)
    u, z, cond = task.make_trials(1, 20, g, dev)
    s = rnn.noise_scale(.2, .15, "code")
    p = el.behaviour(C, u, cond, .2, s, g)
    acc = (p[0, 0, 3:].mean() + 1 - p[0, 0, :3].mean() + p[0, 1, :, 3:].mean() + 1 - p[0, 1, :, :3].mean()) / 4
    assert acc > 0.9
    cut = {k: v.clone() for k, v in C.items()}
    cut["W_rec"][0, [el.RED, el.GREEN], el.CTX_M] = 0
    assert el.colour_sensitivity(el.behaviour(cut, u, cond, .2, s, g)) > el.colour_sensitivity(p) + 0.2


def test_inference_recovers_planted_circuit(dev):
    p = dict(seed=0, rnn=dict(N=50), fit={**CFG, "epochs": 150}, planted_obs_noise=0.02, planted_inits=20, fit_repeats=25, eval_repeats=5)
    m, _ = el.planted_recovery(p, dev, "code", lambda s: None)
    assert m["planted_subspace_overlap"] > 0.8 and m["planted_wrec_corr"] > 0.7


def test_shuffled_targets_use_other_trials(dev):
    """With an identity permutation the control path must give the same fit as the main path."""
    g = generator(6, dev)
    u, _, _ = task.make_trials(1, 1, g, dev)
    y, z = torch.rand(1, 72, 75, 50, device=dev), torch.rand(1, 72, 75, 2, device=dev)
    kw = dict(cfg={**CFG, "epochs": 2}, log=lambda s: None)
    a = latent.fit(u, y, z, 2, gen=generator(7, dev), **kw)
    b = latent.fit(u, y, z, 2, gen=generator(7, dev), trial_perm=torch.arange(72, device=dev).expand(1, 2, 72), **kw)
    assert torch.allclose(a["w_rec"], b["w_rec"], atol=1e-4)
