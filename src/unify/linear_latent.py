"""Latent circuit in a linear network (review Box 4, Eqs 1-3)."""
import torch


def embed(A, Q):
    """J = Q A Q^T = sum_ij A_ij q_i q_j^T."""
    return Q @ A @ Q.transpose(-1, -2)


def edge_pattern(Q, i, j):
    """High-dimensional image q_i q_j^T of the latent connection j -> i."""
    return Q[..., :, i, None] * Q[..., None, :, j]


def flow(M, x0, times):
    """Exact solution x(t) = expm(M t) x0; returns (B, T, dim)."""
    return torch.stack([(torch.linalg.matrix_exp(M * t) @ x0[..., None])[..., 0] for t in times], 1)
