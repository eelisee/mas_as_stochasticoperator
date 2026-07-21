"""Monte Carlo sampling of T_k(x).

Stateless and experiment-agnostic callers supply a
``generate_fn(x, temperature, seed) -> str`` that is a wrapper for an agent's
deterministic prompt encoding + stochastic decoding.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from core.embeddings import embed_batch
from core.wasserstein import compute_wasserstein

GenerateFn = Callable[[str, float, int], str]


@dataclass
class SampleSet:
    """Model Output Sample Set."""

    input_text: str
    outputs: list[str] = field(default_factory=list)


def sample_outputs(
    generate_fn: GenerateFn,
    x: str,
    temperature: float,
    seed_base: int,
    n: int,
    start_index: int = 0,
) -> list[str]:
    """Draw n samples y_1, ..., y_n ~ T_k(x, tau).

    Each draw uses a distinct seed (seed_base + index) so that repeated
    calls are reproducible yet exhibit Monte Carlo variation.
    """
    return [
        generate_fn(x, temperature, seed_base + start_index + i)
        for i in range(n)
    ]


def adaptive_sample_pair(
    generate_fn: GenerateFn,
    x: str,
    x_prime: str,
    temperature: float,
    seed_base: int,
    sampling_cfg: dict,
    wasserstein_method: str = "exact",
    wasserstein_kwargs: dict | None = None,
    embedding_model: str | None = None,
) -> tuple[SampleSet, SampleSet, int, float]:
    """Adaptive Monte Carlo sampling for a pair (x, x').

    Increases the shared sample size S for both T_k(x) and T_k(x') until
    |W_S - W_{S-1}| < epsilon or S_max is reached.

    Returns (sample_set_x, sample_set_x_prime, S_final, W_final).
    """
    wasserstein_kwargs = wasserstein_kwargs or {}
    s_init = sampling_cfg["S_init"]
    s_max = sampling_cfg["S_max"]
    s_step = sampling_cfg["S_step"]
    epsilon = sampling_cfg["epsilon"]

    outputs_x: list[str] = []
    outputs_xp: list[str] = []
    prev_w: float | None = None
    s_current = 0

    while True:
        n_new = s_init if s_current == 0 else s_step
        s_target = min(s_current + n_new, s_max)
        n_new = s_target - s_current

        if n_new <= 0:
            break

        outputs_x.extend(
            sample_outputs(generate_fn, x, temperature, seed_base, n_new, start_index=s_current)
        )
        outputs_xp.extend(
            sample_outputs(generate_fn, x_prime, temperature, seed_base + 1_000_000, n_new, start_index=s_current)
        )
        s_current = s_target

        EY = embed_batch(outputs_x, model_name=embedding_model)
        EYp = embed_batch(outputs_xp, model_name=embedding_model)
        w_current = compute_wasserstein(EY, EYp, method=wasserstein_method, **wasserstein_kwargs)

        if prev_w is not None and abs(w_current - prev_w) < epsilon:
            prev_w = w_current
            break

        prev_w = w_current

        if s_current >= s_max:
            break

    return (
        SampleSet(input_text=x, outputs=outputs_x),
        SampleSet(input_text=x_prime, outputs=outputs_xp),
        s_current,
        float(prev_w),
    )
