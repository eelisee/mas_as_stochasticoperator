"""Universal pipeline:

FOR each task:
  FOR each agent role:
    FOR each input pair (x, x'):
      1. Sample outputs:        Y = T_k(x) x S, Y' = T_k(x') x S
      2. Embed outputs:         EY = e(Y), EY' = e(Y')
      3. Compute Wasserstein:   W = OT(EY, EY')
      4. Compute input distance: D = d_X(x, x')
      5. Ratio:                 r_hat = W / D
      6. Store result

This module is shared by experiments F0.1-F1.4.
"""

from __future__ import annotations

import time
from pathlib import Path

import yaml

from core.lipschitz import InputPair, LipschitzResult, compute_ratio
from core.metrics import compute_input_distance
from core.sampling import GenerateFn, adaptive_sample_pair
from pair_generation import code_pairs, qa_pairs, summarisation_pairs

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAMPLING_CONFIG_PATH = PROJECT_ROOT / "configs" / "sampling.yaml"
METRICS_CONFIG_PATH = PROJECT_ROOT / "configs" / "metrics.yaml"
TASKS_CONFIG_PATH = PROJECT_ROOT / "configs" / "tasks.yaml"

# Maps task name -> pair-generation module.
TASK_PAIR_MODULES = {
    "summarisation": summarisation_pairs,
    "multi_hop_qa": qa_pairs,
    "code_generation": code_pairs,
}


def load_sampling_config() -> dict:
    with open(SAMPLING_CONFIG_PATH, "r") as f:
        return yaml.safe_load(f)


def load_metrics_config() -> dict:
    with open(METRICS_CONFIG_PATH, "r") as f:
        return yaml.safe_load(f)


def load_tasks_config() -> dict:
    with open(TASKS_CONFIG_PATH, "r") as f:
        return yaml.safe_load(f)["tasks"]


def get_pairs(task: str, pair_types: list[str] | None = None) -> list[InputPair]:
    return TASK_PAIR_MODULES[task].generate_pairs(pair_types)


def iter_task_roles(tasks_cfg: dict):
    """Yield (task_name, role) for every agent in every task's pipeline."""
    for task_name, task_cfg in tasks_cfg.items():
        for step in task_cfg["pipeline"]:
            yield task_name, step["role"]


def evaluate_pairs(
    generate_fn: GenerateFn,
    pairs: list[InputPair],
    agent_role: str,
    task: str,
    temperature: float,
    metric_names: list[str],
    sampling_cfg: dict,
    wasserstein_method: str = "exact",
    wasserstein_kwargs: dict | None = None,
    embedding_model: str | None = None,
    seed_base: int = 0,
) -> list[LipschitzResult]:
    """Steps 1-6 of the universal loop for a fixed (task, agent, temperature)
    and every (pair, metric) combination.

    Sampling (steps 1-3) is performed once per pair under metric "euclidean"
    convergence (the default d_Y), and reused across all requested input
    metrics for step 4, since W_hat does not depend on d_X.
    """

    print(
        f"[evaluate_pairs] task={task} agent={agent_role} temperature={temperature} "
        f"metrics={metric_names} n_pairs={len(pairs)}",
        flush=True,
    )

    def _evaluate_one(pair_idx: int, pair: InputPair) -> list[LipschitzResult]:
        seed = seed_base + pair_idx
        start = time.perf_counter()

        _, _, n_samples, w_hat = adaptive_sample_pair(
            generate_fn=generate_fn,
            x=pair.x,
            x_prime=pair.x_prime,
            temperature=temperature,
            seed_base=seed,
            sampling_cfg=sampling_cfg,
            wasserstein_method=wasserstein_method,
            wasserstein_kwargs=wasserstein_kwargs,
            embedding_model=embedding_model,
        )

        pair_results = []
        for metric_name in metric_names:
            d = compute_input_distance(pair.x, pair.x_prime, metric_name)
            r_hat = compute_ratio(w_hat, d)
            pair_results.append(
                LipschitzResult(
                    r_hat=r_hat,
                    wasserstein=w_hat,
                    input_distance=d,
                    metric_name=metric_name,
                    temperature=temperature,
                    agent_role=agent_role,
                    task=task,
                    pair_type=pair.pair_type,
                    samples=n_samples,
                    pair_id=f"{pair.metadata.get('base_id', pair_idx)}::{pair.pair_type}",
                    seed=seed,
                )
            )

        elapsed = time.perf_counter() - start
        r_hat_str = ", ".join(f"{m}={r.r_hat:.3f}" for m, r in zip(metric_names, pair_results))
        print(
            f"  [{task}/{agent_role}] pair {pair_idx + 1}/{len(pairs)} "
            f"({pair.pair_type}, id={pair.metadata.get('base_id', pair_idx)}): "
            f"S={n_samples} W_hat={w_hat:.4f} r_hat=[{r_hat_str}] ({elapsed:.1f}s)",
            flush=True,
        )
        return pair_results

    results: list[LipschitzResult] = []
    for pair_idx, pair in enumerate(pairs):
        results.extend(_evaluate_one(pair_idx, pair))
    return results
