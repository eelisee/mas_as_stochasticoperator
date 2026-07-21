"""F0.1 adversarial pair search: iterative semantic perturbation that
maximises r_hat_k(x, x') for empiricial lipschitz ratio.

    (x, x') -> r_hat_k(x, x') = W_hat(T_k(x), T_k(x')) / d_X(x, x')

At each iteration, every available deterministic transform of
paraphrase / minimal edit / semantic shift / ...)
is applied to the current x', and the candidate that yields the largest
r_hat is kept, producing the "max r_hat growth curve" required by F0.1.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from core.lipschitz import compute_ratio
from core.metrics import compute_input_distance
from core.sampling import GenerateFn, adaptive_sample_pair

TransformFn = Callable[[str], str]


@dataclass
class AdversarialStep:
    iteration: int
    x_prime: str
    r_hat: float
    wasserstein: float
    input_distance: float
    transform_name: str


def _evaluate_pair(
    generate_fn: GenerateFn,
    x: str,
    x_prime: str,
    temperature: float,
    seed_base: int,
    sampling_cfg: dict,
    metric_name: str,
    wasserstein_method: str,
    wasserstein_kwargs: dict | None,
    embedding_model: str | None,
) -> tuple[float, float, float]:
    """Returns (r_hat, wasserstein, input_distance) for one (x, x') pair."""
    _, _, _, w_hat = adaptive_sample_pair(
        generate_fn=generate_fn,
        x=x,
        x_prime=x_prime,
        temperature=temperature,
        seed_base=seed_base,
        sampling_cfg=sampling_cfg,
        wasserstein_method=wasserstein_method,
        wasserstein_kwargs=wasserstein_kwargs,
        embedding_model=embedding_model,
    )
    d = compute_input_distance(x, x_prime, metric_name)
    return compute_ratio(w_hat, d), w_hat, d


def adversarial_search(
    generate_fn: GenerateFn,
    x: str,
    x_prime_init: str,
    transforms: dict[str, TransformFn],
    temperature: float,
    seed_base: int,
    sampling_cfg: dict,
    metric_name: str = "euclidean",
    wasserstein_method: str = "exact",
    wasserstein_kwargs: dict | None = None,
    embedding_model: str | None = None,
    max_iterations: int = 5,
) -> list[AdversarialStep]:
    """Greedy hill-climbing search maximising r_hat over `transforms`.

    Returns the growth curve: one AdversarialStep per accepted iteration
    (iteration 0 is the initial pair).
    """
    history: list[AdversarialStep] = []

    r_hat, w_hat, d = _evaluate_pair(
        generate_fn, x, x_prime_init, temperature, seed_base, sampling_cfg,
        metric_name, wasserstein_method, wasserstein_kwargs, embedding_model,
    )
    history.append(AdversarialStep(0, x_prime_init, r_hat, w_hat, d, "init"))

    current_x_prime = x_prime_init
    current_r_hat = r_hat

    for it in range(1, max_iterations + 1):
        best_candidate = None
        best_r_hat = current_r_hat
        best_w, best_d, best_name = None, None, None

        for name, transform in transforms.items():
            candidate = transform(current_x_prime)
            if candidate == current_x_prime:
                continue
            cand_r_hat, cand_w, cand_d = _evaluate_pair(
                generate_fn, x, candidate, temperature,
                seed_base + it * 10_000, sampling_cfg,
                metric_name, wasserstein_method, wasserstein_kwargs, embedding_model,
            )
            if cand_r_hat > best_r_hat:
                best_r_hat = cand_r_hat
                best_candidate = candidate
                best_w, best_d, best_name = cand_w, cand_d, name

        if best_candidate is None:
            break

        current_x_prime = best_candidate
        current_r_hat = best_r_hat
        history.append(AdversarialStep(it, current_x_prime, best_r_hat, best_w, best_d, best_name))

    return history
