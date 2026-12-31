"""Context-dependent decision task (primary paper, Methods).

Six inputs:  0 motion-context cue   1 colour-context cue
             2 motion right  3 motion left   4 colour red  5 colour green
Two outputs: 0 right choice  1 left choice
Right motion and red both mean "choose right".

Timing in 40 ms steps (75 steps = 3 s): cue 320-1000 ms, stimulus from 1200 ms,
decision period = last 750 ms.
"""
import torch

T, CUE_ON, CUE_OFF, STIM_ON, DEC_ON = 75, 8, 25, 30, 56
COHERENCES = (-0.2, -0.12, -0.04, 0.04, 0.12, 0.2)
CUE, BASE, HIGH, LOW = 1.2, 0.2, 1.2, 0.2


def conditions(repeats, dev):
    """All 2 x 6 x 6 conditions, repeated. Returns context (0 motion, 1 colour), mc, cc."""
    c = torch.tensor(COHERENCES, device=dev)
    ctx, mc, cc = torch.meshgrid(torch.arange(2.0, device=dev), c, c, indexing="ij")
    return tuple(v.reshape(-1).repeat(repeats) for v in (ctx.long(), mc, cc))


def make_trials(batch, repeats, gen, dev, alpha=0.2, sigma_in=0.01):
    """Return u (batch, K, T, 6), target (K, T, 2), and the condition vectors (K,).

    The cue adds 1.0 to the 0.2 baseline, giving the 1.2 / 0.2 levels in the paper
    text. (The released code adds 1.2, giving 1.4; we follow the text.)
    Input noise is sqrt(2/alpha) sigma_in per step; inputs are rectified as in the code.
    """
    ctx, mc, cc = conditions(repeats, dev)
    K = len(ctx)
    u = torch.full((K, T, 6), BASE, device=dev)
    u[torch.arange(K, device=dev), CUE_ON:CUE_OFF, ctx] = CUE
    stim = torch.stack([(1 + mc) / 2, (1 - mc) / 2, (1 + cc) / 2, (1 - cc) / 2], -1)
    u[:, STIM_ON:, 2:] += stim[:, None]
    noise = torch.randn(batch, K, T, 6, generator=gen, device=dev)
    u = torch.relu(u[None] + (2 / alpha) ** 0.5 * sigma_in * noise)
    right = torch.where(ctx == 0, mc, cc) > 0
    z = torch.full((K, T, 2), LOW, device=dev)
    z[right, DEC_ON:, 0] = HIGH
    z[~right, DEC_ON:, 1] = HIGH
    return u, z, (ctx, mc, cc)


def loss_mask(dev):
    """Errors count during the cue and during the last 750 ms (paper text)."""
    m = torch.zeros(T, device=dev)
    m[CUE_ON:CUE_OFF] = 1
    m[DEC_ON:] = 1
    return m


def choice_right(z):
    """Choice = sign of the output difference at the end of the trial."""
    return (z[..., -1, 0] > z[..., -1, 1]).float()


def psychometric(right, ctx, mc, cc):
    """P(choose right) on the (context, motion, colour) grid: (..., K) -> (..., 2, 6, 6).

    Relies on the ordering produced by `conditions`.
    """
    K = right.shape[-1]
    return right.reshape(*right.shape[:-1], K // 72, 2, 6, 6).mean(-4)
