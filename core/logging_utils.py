"""Logging schema and reproducibility helper functions.

Every run is keyed by (model, task, agent, temperature, metric, pair_id, seed).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from core.lipschitz import LipschitzResult, aggregate_lipschitz

PROJECT_ROOT = Path(__file__).resolve().parent.parent
LOGS_DIR = PROJECT_ROOT / "logs"


def results_to_dataframe(results: list[LipschitzResult]) -> pd.DataFrame:
    """Logging schema."""
    rows = []
    for r in results:
        rows.append(
            {
                "task": r.task,
                "agent": r.agent_role,
                "pair_type": r.pair_type,
                "pair_id": r.pair_id,
                "metric": r.metric_name,
                "temperature": r.temperature,
                "wasserstein": r.wasserstein,
                "input_distance": r.input_distance,
                "ratio": r.r_hat,
                "samples": r.samples,
                "seed": r.seed,
            }
        )
    return pd.DataFrame(rows)


def write_csv(results: list[LipschitzResult], experiment_name: str) -> Path:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    df = results_to_dataframe(results)
    path = LOGS_DIR / f"{experiment_name}.csv"
    df.to_csv(path, index=False)
    return path


def write_summary(
    results: list[LipschitzResult], experiment_name: str, group_by: list[str] | None = None
) -> Path:
    """Aggregated statistics (median, p95, max=L_hat) per group, default
    grouped by agent role (F1.1: Role constants)."""
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    group_by = group_by or ["task", "agent"]

    df = results_to_dataframe(results)
    summary_rows = []
    if df.empty:
        summary_df = pd.DataFrame(
            columns=group_by + ["L_hat", "median", "p95", "max", "n"]
        )
    else:
        for keys, group in df.groupby(group_by):
            keys = keys if isinstance(keys, tuple) else (keys,)
            group_results = [
                r for r in results
                if all(getattr(r, "task" if k == "task" else
                               "agent_role" if k == "agent" else
                               "pair_type" if k == "pair_type" else
                               "metric_name" if k == "metric" else
                               "temperature") == v
                       for k, v in zip(group_by, keys))
            ]
            stats = aggregate_lipschitz(group_results)
            row = dict(zip(group_by, keys))
            row.update(stats)
            summary_rows.append(row)
        summary_df = pd.DataFrame(summary_rows)

    path = LOGS_DIR / f"{experiment_name}_summary.csv"
    summary_df.to_csv(path, index=False)
    return path
