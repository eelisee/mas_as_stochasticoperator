"""F1.3 - Submultiplicativity.

Compute, per task:
    product_of_step_constants = prod_k L_hat_k
    full_pass_constant        = L_hat_P
and return their ratio (main.tex Proposition: Lipschitz bound under a static
schedule, L_P <= prod_t ell_{k_t}).
"""

from __future__ import annotations

import argparse

import pandas as pd

from agents.factory import build_pipeline_runner, build_single_agent_runner
from core.lipschitz import aggregate_lipschitz
from core.logging_utils import LOGS_DIR
from experiments._common import evaluate_pairs, get_pairs, load_sampling_config, load_tasks_config

EXPERIMENT_NAME = "F1_3_submultiplicativity"
DEFAULT_TEMPERATURE = 0.7
DEFAULT_METRIC = "euclidean"


def run(
    temperature: float = DEFAULT_TEMPERATURE,
    metric: str = DEFAULT_METRIC,
    seed_base: int = 0,
    tasks: list[str] | None = None,
) -> pd.DataFrame:
    sampling_cfg = load_sampling_config()["sampling"]
    tasks_cfg = load_tasks_config()

    rows = []
    for task, task_cfg in tasks_cfg.items():
        if tasks and task not in tasks:
            continue
        pairs = get_pairs(task)
        print(f"[F1_3] task={task} -> {len(pairs)} pairs", flush=True)

        step_l_hats = {}
        for step in task_cfg["pipeline"]:
            role = step["role"]
            print(f"[F1_3]   step role={role}", flush=True)
            generate_fn = build_single_agent_runner(task, role)
            results = evaluate_pairs(
                generate_fn=generate_fn,
                pairs=pairs,
                agent_role=role,
                task=task,
                temperature=temperature,
                metric_names=[metric],
                sampling_cfg=sampling_cfg,
                seed_base=seed_base,
            )
            step_l_hats[role] = aggregate_lipschitz(results)["L_hat"]

        product_l = 1.0
        for l_hat in step_l_hats.values():
            product_l *= l_hat

        print(f"[F1_3]   full pipeline", flush=True)
        pipeline_fn = build_pipeline_runner(task)
        pipeline_results = evaluate_pairs(
            generate_fn=pipeline_fn,
            pairs=pairs,
            agent_role="pipeline",
            task=task,
            temperature=temperature,
            metric_names=[metric],
            sampling_cfg=sampling_cfg,
            seed_base=seed_base,
        )
        l_p = aggregate_lipschitz(pipeline_results)["L_hat"]

        ratio = product_l / l_p if l_p else float("nan")
        rows.append(
            {
                "task": task,
                **{f"L_hat[{role}]": v for role, v in step_l_hats.items()},
                "product_of_step_constants": product_l,
                "full_pass_constant": l_p,
                "ratio_product_over_full": ratio,
            }
        )

    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="F1.3 Submultiplicativity")
    parser.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    parser.add_argument("--metric", type=str, default=DEFAULT_METRIC)
    parser.add_argument("--seed-base", type=int, default=0)
    parser.add_argument("--tasks", type=str, nargs="*", default=None,
                        help="restrict to these tasks (e.g. multi_hop_qa)")
    parser.add_argument("--output-suffix", type=str, default="",
                        help="append suffix to output filename to avoid overwriting the main run")
    args = parser.parse_args()

    df = run(temperature=args.temperature, metric=args.metric,
             seed_base=args.seed_base, tasks=args.tasks)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    name = EXPERIMENT_NAME + (f"_{args.output_suffix}" if args.output_suffix else "")
    csv_path = LOGS_DIR / f"{name}.csv"
    df.to_csv(csv_path, index=False)
    print(f"Wrote {len(df)} rows to {csv_path}")
    print(df)


if __name__ == "__main__":
    main()
