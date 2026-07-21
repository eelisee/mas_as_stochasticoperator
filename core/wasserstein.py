"""Empirical Wasserstein-1 estimators (Definition: Wasserstein-1
distance / KR duality).

Three interchangeable modes operating on embedded samples e(y):
  M1 - exact Optimal Transport (POT EMD solver)
  M2 - Sinkhorn (entropic regularisation)
  M3 - Kantorovich-Rubinstein dual critic (small Lipschitz neural network)
"""

from __future__ import annotations

import numpy as np


def wasserstein_exact(EY: np.ndarray, EY_prime: np.ndarray) -> float:
    """M1: Exact optimal transport (EMD) under the Euclidean ground metric.

    W_1(mu, nu) = min_gamma sum_ij gamma_ij d(y_i, y'_j), with uniform
    marginals (empirical measures, main.tex Definition: Wasserstein-1 distance).
    """
    import ot  # lazy: crashes on macOS at module-level in forked/background contexts
    n, m = EY.shape[0], EY_prime.shape[0]
    a = np.full(n, 1.0 / n)
    b = np.full(m, 1.0 / m)
    M = ot.dist(EY, EY_prime, metric="euclidean")
    return float(ot.emd2(a, b, M))


def wasserstein_sinkhorn(
    EY: np.ndarray, EY_prime: np.ndarray, epsilon: float = 0.1, max_iter: int = 1000
) -> float:
    """M2: Entropic-regularised (Sinkhorn) approximation of W_1 — pure NumPy."""
    n, m = EY.shape[0], EY_prime.shape[0]
    diff = EY[:, np.newaxis, :] - EY_prime[np.newaxis, :, :]
    C = np.sqrt((diff ** 2).sum(axis=-1))
    K = np.exp(-C / epsilon)
    a = np.ones(n) / n
    b = np.ones(m) / m
    u = np.ones(n)
    for _ in range(max_iter):
        v = b / (K.T @ u)
        u_new = a / (K @ v)
        if np.max(np.abs(u_new - u)) < 1e-9 * max(np.max(np.abs(u_new)), 1e-12):
            u = u_new
            break
        u = u_new
    v = b / (K.T @ u)
    T = u[:, None] * K * v[None, :]
    return float(np.sum(T * C))


def wasserstein_kr_dual(
    EY: np.ndarray,
    EY_prime: np.ndarray,
    hidden_dim: int = 64,
    epochs: int = 100,
    lr: float = 1e-3,
    spectral_norm: bool = True,
    seed: int = 0,
) -> float:
    """M3: Kantorovich-Rubinstein dual critic.

    Trains a small 1-Lipschitz network g (enforced via spectral
    normalisation, optionally with a gradient penalty) to maximise
        E_mu[g] - E_nu[g]
    which converges to W_1(mu, nu) by KR duality.
    """
    import torch
    import torch.nn as nn
    import torch.nn.utils.parametrizations as parametrizations

    torch.manual_seed(seed)

    d = EY.shape[1]
    x = torch.tensor(EY, dtype=torch.float32)
    y = torch.tensor(EY_prime, dtype=torch.float32)

    def make_linear(in_f, out_f):
        layer = nn.Linear(in_f, out_f)
        if spectral_norm:
            layer = parametrizations.spectral_norm(layer)
        return layer

    critic = nn.Sequential(
        make_linear(d, hidden_dim),
        nn.ReLU(),
        make_linear(hidden_dim, hidden_dim),
        nn.ReLU(),
        make_linear(hidden_dim, 1),
    )

    optimizer = torch.optim.Adam(critic.parameters(), lr=lr)

    gp_weight = 0.0 if spectral_norm else 10.0

    for _ in range(epochs):
        optimizer.zero_grad()
        loss = -(critic(x).mean() - critic(y).mean())

        if gp_weight > 0.0:
            n = min(x.shape[0], y.shape[0])
            eps = torch.rand(n, 1)
            interp = (eps * x[:n] + (1 - eps) * y[:n]).requires_grad_(True)
            scores = critic(interp)
            grads = torch.autograd.grad(
                outputs=scores,
                inputs=interp,
                grad_outputs=torch.ones_like(scores),
                create_graph=True,
            )[0]
            gp = ((grads.norm(2, dim=1) - 1) ** 2).mean()
            loss = loss + gp_weight * gp

        loss.backward()
        optimizer.step()

    with torch.no_grad():
        estimate = critic(x).mean() - critic(y).mean()
    return float(estimate.item())


def compute_wasserstein(
    EY: np.ndarray,
    EY_prime: np.ndarray,
    method: str = "exact",
    **kwargs,
) -> float:
    """Dispatch to one of M1/M2/M3 by name (configs/sampling.yaml: wasserstein.method)."""
    if method == "exact":
        return wasserstein_exact(EY, EY_prime)
    if method == "sinkhorn":
        return wasserstein_sinkhorn(EY, EY_prime, **kwargs)
    if method == "kr_dual":
        return wasserstein_kr_dual(EY, EY_prime, **kwargs)
    raise ValueError(f"Unknown Wasserstein estimator method: {method}")
