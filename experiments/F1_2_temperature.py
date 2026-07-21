"""F1.2 - Temperature sweep.

tau in [0.1, 1.5] (configs/sampling.yaml: temperatures). For each (task,
role), compute L_hat_k(tau) and fit a curve L_k(tau).
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from agents.factory import build_single_agent_runner
from core.lipschitz import LipschitzResult, aggregate_lipschitz
from core.logging_utils import LOGS_DIR, write_csv
from experiments._common import (
    evaluate_pairs,
    get_pairs,
    iter_task_roles,
    load_sampling_config,
    load_tasks_config,
)

EXPERIMENT_NAME = "F1_2_temperature"
DEFAULT_METRIC = "euclidean"


def run(
    temperatures: list[float] | None = None,
    metric: str = DEFAULT_METRIC,
    seed_base: int = 0,
    tasks: list[str] | None = None,
) -> list[LipschitzResult]:
    sampling_cfg_all = load_sampling_config()
    sampling_cfg = sampling_cfg_all["sampling"]
    temperatures = temperatures or sampling_cfg_all["temperatures"]
    tasks_cfg = load_tasks_config()

    task_roles = list(iter_task_roles(tasks_cfg))
    if tasks:
        task_roles = [(t, r) for t, r in task_roles if t in tasks]
    results: list[LipschitzResult] = []
    for i, (task, role) in enumerate(task_roles, start=1):
        pairs = get_pairs(task)
        generate_fn = build_single_agent_runner(task, role)
        for j, tau in enumerate(temperatures, start=1):
            print(f"[F1_2] task/role ({i}/{len(task_roles)})={task}/{role} "
                  f"temperature ({j}/{len(temperatures)})={tau} -> {len(pairs)} pairs", flush=True)
            results.extend(
                evaluate_pairs(
                    generate_fn=generate_fn,
                    pairs=pairs,
                    agent_role=role,
                    task=task,
                    temperature=tau,
                    metric_names=[metric],
                    sampling_cfg=sampling_cfg,
                    seed_base=seed_base,
                )
            )
    return results


def fit_curve(results: list[LipschitzResult]) -> pd.DataFrame:
    """Fit L_hat_k(tau) per (task, role) with a degree-1 polynomial,
    reporting the slope and intercept."""
    rows = []
    df = pd.DataFrame(
        [
            {
                "task": r.task,
                "agent": r.agent_role,
                "temperature": r.temperature,
                "r_hat": r.r_hat,
            }
            for r in results
            if np.isfinite(r.r_hat)
        ]
    )
    for (task, role), group in df.groupby(["task", "agent"]):
        l_per_temp = group.groupby("temperature")["r_hat"].max()
        taus = l_per_temp.index.to_numpy(dtype=float)
        l_hats = l_per_temp.to_numpy(dtype=float)
        if len(taus) >= 2:
            slope, intercept = np.polyfit(taus, l_hats, 1)
        else:
            slope, intercept = float("nan"), float(l_hats[0]) if len(l_hats) else float("nan")
        row = {"task": task, "agent": role, "slope": slope, "intercept": intercept}
        for tau, l_hat in zip(taus, l_hats):
            row[f"L_hat(tau={tau})"] = l_hat
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="F1.2 Temperature sweep")
    parser.add_argument("--metric", type=str, default=DEFAULT_METRIC)
    parser.add_argument("--seed-base", type=int, default=0)
    parser.add_argument(
        "--temperatures", type=float, nargs="*", default=None,
        help="override configs/sampling.yaml::temperatures",
    )
    parser.add_argument("--tasks", type=str, nargs="*", default=None,
                        help="restrict to these tasks (e.g. multi_hop_qa)")
    parser.add_argument("--output-suffix", type=str, default="",
                        help="append suffix to output filenames to avoid overwriting the main run")
    args = parser.parse_args()

    results = run(temperatures=args.temperatures, metric=args.metric,
                  seed_base=args.seed_base, tasks=args.tasks)
    name = EXPERIMENT_NAME + (f"_{args.output_suffix}" if args.output_suffix else "")
    csv_path = write_csv(results, name)
    curve_df = fit_curve(results)
    curve_path = LOGS_DIR / f"{name}_curves.csv"
    curve_df.to_csv(curve_path, index=False)
    print(f"Wrote {len(results)} rows to {csv_path}")
    print(f"Wrote L_k(tau) curve fits to {curve_path}")


if __name__ == "__main__":
    main()
