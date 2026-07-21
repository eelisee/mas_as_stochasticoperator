"""F0.3 - Metric stability.

Run across all input metrics d_X and compute, per (task, role):
  - sign(L_hat_k - 1) stability across metrics
  - variance of L_hat_k across metrics
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from agents.factory import build_single_agent_runner
from core.lipschitz import LipschitzResult
from core.logging_utils import LOGS_DIR, write_csv
from experiments._common import (
    evaluate_pairs,
    get_pairs,
    iter_task_roles,
    load_metrics_config,
    load_sampling_config,
    load_tasks_config,
)

EXPERIMENT_NAME = "F0_3_metric_tractability"
DEFAULT_TEMPERATURE = 0.7


def _active_metrics() -> list[str]:
    metrics_cfg = load_metrics_config()["input_metrics"]
    active = list(metrics_cfg["active"])
    if not metrics_cfg.get("dependency_tree", {}).get("enabled", False):
        active = [m for m in active if m != "dependency_tree"]
    return active


def run(
    temperature: float = DEFAULT_TEMPERATURE,
    metrics: list[str] | None = None,
    seed_base: int = 0,
) -> list[LipschitzResult]:
    sampling_cfg = load_sampling_config()["sampling"]
    tasks_cfg = load_tasks_config()
    metrics = metrics or _active_metrics()

    task_roles = list(iter_task_roles(tasks_cfg))
    results: list[LipschitzResult] = []
    for i, (task, role) in enumerate(task_roles, start=1):
        pairs = get_pairs(task)
        print(f"[F0_3] ({i}/{len(task_roles)}) task={task} role={role} -> {len(pairs)} pairs, "
              f"metrics={metrics}", flush=True)
        generate_fn = build_single_agent_runner(task, role)
        results.extend(
            evaluate_pairs(
                generate_fn=generate_fn,
                pairs=pairs,
                agent_role=role,
                task=task,
                temperature=temperature,
                metric_names=metrics,
                sampling_cfg=sampling_cfg,
                seed_base=seed_base,
            )
        )
    return results


def stability_report(results: list[LipschitzResult]) -> pd.DataFrame:
    rows = []
    df = pd.DataFrame(
        [
            {"task": r.task, "agent": r.agent_role, "metric": r.metric_name, "r_hat": r.r_hat}
            for r in results
        ]
    )
    for (task, role), group in df.groupby(["task", "agent"]):
        l_per_metric = group.groupby("metric")["r_hat"].apply(
            lambda s: np.max(s[np.isfinite(s)]) if np.isfinite(s).any() else np.nan
        )
        signs = np.sign(l_per_metric - 1.0)
        rows.append(
            {
                "task": task,
                "agent": role,
                "L_hat_mean": float(np.nanmean(l_per_metric)),
                "L_hat_var": float(np.nanvar(l_per_metric)),
                "sign_stable": bool(np.nanmin(signs) == np.nanmax(signs)),
                **{f"L_hat[{m}]": v for m, v in l_per_metric.items()},
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="F0.3 Metric stability")
    parser.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    parser.add_argument("--seed-base", type=int, default=0)
    parser.add_argument("--metrics", type=str, nargs="*", default=None)
    args = parser.parse_args()

    results = run(temperature=args.temperature, metrics=args.metrics, seed_base=args.seed_base)
    csv_path = write_csv(results, EXPERIMENT_NAME)
    report = stability_report(results)
    report_path = LOGS_DIR / f"{EXPERIMENT_NAME}_stability.csv"
    report.to_csv(report_path, index=False)
    print(f"Wrote {len(results)} rows to {csv_path}")
    print(f"Wrote metric-stability report to {report_path}")


if __name__ == "__main__":
    main()
