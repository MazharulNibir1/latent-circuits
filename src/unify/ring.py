"""Ring attractor (review Fig 1c, Box 2 and Box 3).

    tau dr/dt = -r + [ W r + I ]_+          W_ij = (J0 + J1 cos(th_i - th_j)) / N

J0 < 0 is uniform inhibition, J1 > 0 is local excitation. The review gives no
equations or parameters for this model; the cosine form is a standard textbook
choice and the parameters are ours.

Closed-form bump (derived here, checked in tests). Try r = A [cos(th) - cos(thc)]_+.
With the Fourier averages (N -> infinity)
    f0 = (sin thc - thc cos thc) / pi            mean of r is A f0
    f1 = (thc - sin(2 thc)/2) / (2 pi)           mean of r cos(th) is A f1
self-consistency of the cosine part gives the width,  J1 f1(thc) = 1,
and of the constant part gives the height, A = -I0 / (cos thc + J0 f0).
A localised bump (thc < pi) needs J1 > 2.
"""
import math

import torch
from scipy.optimize import brentq


def angles(N, dev, dtype=torch.float64):
    return torch.arange(N, device=dev, dtype=dtype) * 2 * math.pi / N


def cosine_weights(N, J0, J1, dev, dtype=torch.float64, shift=0.0):
    """Circulant weights; `shift` offsets each cell's projection around the ring."""
    th = angles(N, dev, dtype)
    return (J0 + J1 * torch.cos(th[:, None] - th[None, :] - shift)) / N


def von_mises_weights(N, J0, J1, kappa, dev, dtype=torch.float64):
    """Same architecture with a local excitation profile of adjustable width.

    The profile exp(kappa (cos d - 1)) is scaled so its first Fourier coefficient
    equals that of J1 cos(d); larger kappa means narrower connections.
    """
    th = angles(N, dev, dtype)
    d = th[:, None] - th[None, :]
    k = torch.exp(kappa * (torch.cos(d) - 1))
    c1 = 2 * (k[0] * torch.cos(d[0])).mean()
    return (J0 + J1 * k / c1) / N


def bump_theory(J0, J1, I0):
    """Return (half-width thc, amplitude A, peak rate) of the stationary bump."""
    f1 = lambda t: (t - math.sin(2 * t) / 2) / (2 * math.pi)
    thc = brentq(lambda t: J1 * f1(t) - 1, 1e-6, math.pi)
    f0 = (math.sin(thc) - thc * math.cos(thc)) / math.pi
    A = -I0 / (math.cos(thc) + J0 * f0)
    return thc, A, A * (1 - math.cos(thc))


def simulate(W, I, steps, dt, tau=1.0, r0=None, record=False):
    """Euler integration. I is (batch, N) or a function step -> (batch, N)."""
    get = I if callable(I) else (lambda k: I)
    r = torch.zeros_like(get(0)) if r0 is None else r0.clone()
    out = []
    for k in range(steps):
        r = r + dt / tau * (-r + torch.relu(r @ W.T + get(k)))
        if record:
            out.append(r)
    return torch.stack(out, 1) if record else r


def population_vector(r, th):
    """Angle and strength (0 = flat, 1 = single active cell) of the bump."""
    z = (r * torch.exp(1j * th)).sum(-1)
    return torch.angle(z), z.abs() / r.sum(-1).clamp_min(1e-12)


def ang_diff(a, b):
    return torch.remainder(a - b + math.pi, 2 * math.pi) - math.pi


def count_bumps(r, frac=0.1):
    """Number of contiguous groups of active cells around the ring."""
    on = r > frac * r.max(-1, keepdim=True).values
    return (on & ~torch.roll(on, 1, -1)).sum(-1)


def simulate_rotation(velocity, p, dev, th0=None, landmark=None):
    """Head-direction ring plus left and right rotation rings.

        ds+-/dt = -s+- + (1 +- beta v)_+ r           rotation cells copy the bump,
                                                      gain set by angular velocity
        dr/dt   = -r + [ W_hd r + W_+ s+ + W_- s- + I0 ]_+

    W_+- are the local excitatory weights displaced by +-delta (each sends
    activity to one side). At v = 0 the pushes cancel; at v != 0 they do not.
    velocity: (batch, steps). Returns decoded heading (batch, steps).
    """
    N, dtype = p["N"], torch.float64
    th = angles(N, dev, dtype)
    f = p["rotation_fraction"]
    W_hd = cosine_weights(N, p["J0"], p["J1"] * (1 - f), dev)
    Wp = cosine_weights(N, 0.0, p["J1"] * f / 2, dev, shift=p["delta"])
    Wm = cosine_weights(N, 0.0, p["J1"] * f / 2, dev, shift=-p["delta"])
    B, T = velocity.shape
    th0 = torch.zeros(B, device=dev, dtype=dtype) if th0 is None else th0
    r = torch.relu(torch.cos(th[None] - th0[:, None]))
    sp, sm = r.clone(), r.clone()
    warm = int(p["warmup"] / p["dt"])
    out = []
    for k in range(-warm, T):
        v = velocity[:, k:k + 1] if k >= 0 else torch.zeros(B, 1, device=dev, dtype=dtype)
        I = p["I0"]
        if landmark is not None and k >= 0:
            I = I + landmark(k, th)
        elif k < 0:                      # hold the starting heading during warm-up
            I = I + p["cue"] * torch.cos(th[None] - th0[:, None])
        dr = -r + torch.relu(r @ W_hd.T + sp @ Wp.T + sm @ Wm.T + I)
        dsp = -sp + torch.relu(1 + p["beta"] * v) * r
        dsm = -sm + torch.relu(1 - p["beta"] * v) * r
        r, sp, sm = r + p["dt"] * dr, sp + p["dt"] * dsp, sm + p["dt"] * dsm
        if k >= 0:
            out.append(population_vector(r, th)[0])
    return torch.stack(out, 1)


def unwrap(a):
    """Remove 2 pi jumps along the time axis."""
    d = ang_diff(a[:, 1:], a[:, :-1])
    return torch.cat([a[:, :1], a[:, :1] + d.cumsum(1)], 1)
