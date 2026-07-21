"""F1.1 - Role constants.

Aggregate r_hat per agent role across all tasks and pair types at a fixed
temperature and metric, computing median, 95th percentile, and max (= L_hat_k).
"""

from __future__ import annotations

import argparse

from agents.factory import build_single_agent_runner
from core.lipschitz import LipschitzResult
from core.logging_utils import write_csv, write_summary
from experiments._common import (
    evaluate_pairs,
    get_pairs,
    iter_task_roles,
    load_sampling_config,
    load_tasks_config,
)

EXPERIMENT_NAME = "F1_1_role_constants"
DEFAULT_TEMPERATURE = 0.7
DEFAULT_METRIC = "euclidean"


def run(
    temperature: float = DEFAULT_TEMPERATURE,
    metric: str = DEFAULT_METRIC,
    seed_base: int = 0,
    tasks: list[str] | None = None,
    pair_types: list[str] | None = None,
) -> list[LipschitzResult]:
    sampling_cfg = load_sampling_config()["sampling"]
    tasks_cfg = load_tasks_config()

    task_roles = list(iter_task_roles(tasks_cfg))
    if tasks:
        task_roles = [(t, r) for t, r in task_roles if t in tasks]

    results: list[LipschitzResult] = []
    for i, (task, role) in enumerate(task_roles, start=1):
        pairs = get_pairs(task, pair_types)
        print(f"[F1_1] ({i}/{len(task_roles)}) task={task} role={role} -> {len(pairs)} pairs", flush=True)
        generate_fn = build_single_agent_runner(task, role)
        results.extend(
            evaluate_pairs(
                generate_fn=generate_fn,
                pairs=pairs,
                agent_role=role,
                task=task,
                temperature=temperature,
                metric_names=[metric],
                sampling_cfg=sampling_cfg,
                seed_base=seed_base,
            )
        )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="F1.1 Role constants")
    parser.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    parser.add_argument("--metric", type=str, default=DEFAULT_METRIC)
    parser.add_argument("--seed-base", type=int, default=0)
    parser.add_argument("--tasks", type=str, nargs="*", default=None,
                        help="restrict to these task names (e.g. multi_hop_qa)")
    parser.add_argument("--pair-types", type=str, nargs="*", default=None,
                        help="pair types to generate (e.g. same_answer_rephrase coreferent_rename river_city_change)")
    parser.add_argument("--output-suffix", type=str, default="",
                        help="append suffix to output filenames to avoid overwriting the main run")
    args = parser.parse_args()

    name = EXPERIMENT_NAME + (f"_{args.output_suffix}" if args.output_suffix else "")
    results = run(
        temperature=args.temperature,
        metric=args.metric,
        seed_base=args.seed_base,
        tasks=args.tasks,
        pair_types=args.pair_types,
    )
    csv_path = write_csv(results, name)
    summary_path = write_summary(results, name, group_by=["task", "agent"])
    print(f"Wrote {len(results)} rows to {csv_path}")
    print(f"Wrote role-constant summary to {summary_path}")


if __name__ == "__main__":
    main()
