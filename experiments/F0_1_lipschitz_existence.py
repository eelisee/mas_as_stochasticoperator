"""F0.1 - Lipschitz existence.

For each (task, role), run an adversarial semantic-perturbation search
(pair_generation/adversarial_search.py) starting from each base pair,
producing the max r_hat growth curve, and report whether
L_hat_k = max r_hat < infinity (boundedness).
"""

from __future__ import annotations

import argparse

import pandas as pd

from agents.factory import build_single_agent_runner
from core.logging_utils import LOGS_DIR
from experiments._common import (
    get_pairs,
    iter_task_roles,
    load_sampling_config,
    load_tasks_config,
    TASK_PAIR_MODULES,
)
from pair_generation.adversarial_search import adversarial_search

EXPERIMENT_NAME = "F0_1_lipschitz_existence"
DEFAULT_TEMPERATURE = 0.7
DEFAULT_METRIC = "euclidean"
DEFAULT_MAX_ITERATIONS = 3


def run(
    temperature: float = DEFAULT_TEMPERATURE,
    metric: str = DEFAULT_METRIC,
    max_iterations: int = DEFAULT_MAX_ITERATIONS,
    seed_base: int = 0,
) -> pd.DataFrame:
    sampling_cfg = load_sampling_config()["sampling"]
    tasks_cfg = load_tasks_config()

    task_roles = list(iter_task_roles(tasks_cfg))
    rows = []
    for i, (task, role) in enumerate(task_roles, start=1):
        # initial pairs (one per base item, "paraphrase" as the seed perturbation)
        pairs = get_pairs(task, pair_types=["paraphrase"] if task != "code_generation" else ["paraphrase_specs"])
        transforms = TASK_PAIR_MODULES[task].PAIR_GENERATORS
        generate_fn = build_single_agent_runner(task, role)
        print(f"[F0_1] ({i}/{len(task_roles)}) task={task} role={role} -> "
              f"{len(pairs)} adversarial searches, max_iterations={max_iterations}", flush=True)

        def _search_one(pair_idx, pair):
            history = adversarial_search(
                generate_fn=generate_fn,
                x=pair.x,
                x_prime_init=pair.x_prime,
                transforms=transforms,
                temperature=temperature,
                seed_base=seed_base + pair_idx * 100,
                sampling_cfg=sampling_cfg,
                metric_name=metric,
                max_iterations=max_iterations,
            )
            best_r_hat = max((step.r_hat for step in history), default=float("nan"))
            print(f"  [{task}/{role}] pair {pair.metadata.get('base_id', pair_idx)}: "
                  f"{len(history)} iterations, best r_hat={best_r_hat:.3f}", flush=True)
            return [
                {
                    "task": task,
                    "agent": role,
                    "pair_id": pair.metadata.get("base_id", pair_idx),
                    "iteration": step.iteration,
                    "transform": step.transform_name,
                    "r_hat": step.r_hat,
                    "wasserstein": step.wasserstein,
                    "input_distance": step.input_distance,
                }
                for step in history
            ]

        for pair_idx, pair in enumerate(pairs):
            rows.extend(_search_one(pair_idx, pair))

    return pd.DataFrame(rows)


def boundedness_report(df: pd.DataFrame) -> pd.DataFrame:
    """L_hat_k = max over the growth curve; bounded iff finite (always true
    for a finite-sample estimator, but flagged explicitly per F0.1)."""
    rows = []
    for (task, role), group in df.groupby(["task", "agent"]):
        l_hat = group["r_hat"].max()
        rows.append(
            {
                "task": task,
                "agent": role,
                "L_hat": float(l_hat),
                "bounded": bool(pd.notna(l_hat) and l_hat < float("inf")),
                "contractive": bool(l_hat < 1.0),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="F0.1 Lipschitz existence (adversarial search)")
    parser.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    parser.add_argument("--metric", type=str, default=DEFAULT_METRIC)
    parser.add_argument("--max-iterations", type=int, default=DEFAULT_MAX_ITERATIONS)
    parser.add_argument("--seed-base", type=int, default=0)
    args = parser.parse_args()

    df = run(
        temperature=args.temperature,
        metric=args.metric,
        max_iterations=args.max_iterations,
        seed_base=args.seed_base,
    )
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    growth_path = LOGS_DIR / f"{EXPERIMENT_NAME}_growth.csv"
    df.to_csv(growth_path, index=False)

    report = boundedness_report(df)
    report_path = LOGS_DIR / f"{EXPERIMENT_NAME}_boundedness.csv"
    report.to_csv(report_path, index=False)

    print(f"Wrote {len(df)} growth-curve rows to {growth_path}")
    print(f"Wrote boundedness report to {report_path}")


if __name__ == "__main__":
    main()
