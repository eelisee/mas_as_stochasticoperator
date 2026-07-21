"""Empirical Lipschitz ratio and aggregation.
    r_hat_k(x, x') = W_hat(mu_hat_k(x), mu_hat_k(x')) / d_X(x, x')
    L_hat_k        = max_{(x,x') in P} r_hat_k(x, x')
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class InputPair:
    """Input Pair."""

    x: str
    x_prime: str
    pair_type: str
    metadata: dict = field(default_factory=dict)


@dataclass
class EmbeddedDistribution:
    """Embedded Distribution."""

    embeddings: np.ndarray  # shape (S, d)


@dataclass
class LipschitzResult:
    """Lipschitz Result."""

    r_hat: float
    wasserstein: float
    input_distance: float
    metric_name: str
    temperature: float
    agent_role: str
    task: str
    pair_type: str = ""
    samples: int = 0
    pair_id: str = ""
    seed: int = 0


def compute_ratio(wasserstein: float, input_distance: float) -> float:
    """r_hat = W / D (main.tex Sec. 6: Empirical Lipschitz Ratio).

    If d_X(x, x') = 0 the ratio is undefined; we return +inf to flag the
    pair as a degenerate (zero-distance) input pair.
    """
    if input_distance == 0.0:
        return float("inf") if wasserstein > 0.0 else 0.0
    return wasserstein / input_distance


def aggregate_lipschitz(results: list[LipschitzResult]) -> dict:
    """L_hat_k = max_{(x,x') in P} r_hat_k(x, x').
    plus the role-level statistics required by F1.1 (median, p95, max).
    """
    ratios = np.array([r.r_hat for r in results if np.isfinite(r.r_hat)], dtype=float)
    if ratios.size == 0:
        return {
            "L_hat": float("nan"),
            "median": float("nan"),
            "p95": float("nan"),
            "max": float("nan"),
            "n": 0,
        }
    return {
        "L_hat": float(np.max(ratios)),
        "median": float(np.median(ratios)),
        "p95": float(np.percentile(ratios, 95)),
        "max": float(np.max(ratios)),
        "n": int(ratios.size),
    }
