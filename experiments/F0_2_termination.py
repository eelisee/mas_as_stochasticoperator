"""F0.2 - Termination.

Run the pipeline with feedback loops (the code_generation repair loop) and measure:
  - tau_H: hitting time of the halting set
  - termination rate: fraction of runs that reach the "success" halting
    condition before exhausting the repair budget.
"""

from __future__ import annotations

import argparse
from itertools import product

import pandas as pd

from agents.roles.tester import is_failure
from core.logging_utils import LOGS_DIR
from experiments._common import get_pairs, load_sampling_config, load_tasks_config

EXPERIMENT_NAME = "F0_2_termination"
DEFAULT_TASK = "code_generation"
DEFAULT_TEMPERATURE = 0.7
DEFAULT_N_SEEDS = 3


def run(
    task: str = DEFAULT_TASK,
    temperature: float = DEFAULT_TEMPERATURE,
    n_seeds: int = DEFAULT_N_SEEDS,
    seed_base: int = 0,
) -> pd.DataFrame:
    from agents.factory import build_pipeline_config

    tasks_cfg = load_tasks_config()
    task_cfg = tasks_cfg[task]
    repair_cfg = task_cfg.get("repair_loop", {})
    if not repair_cfg.get("enabled", False):
        raise ValueError(f"Task '{task}' has no repair loop configured (F0.2 requires one)")

    max_iterations = repair_cfg.get("max_iterations", 3)
    condition_slot = repair_cfg.get("condition_slot", "z2")

    pairs = get_pairs(task, pair_types=["paraphrase_specs"])
    pipeline = build_pipeline_config(task)

    jobs = list(product(pairs, range(n_seeds)))
    print(f"[F0_2] task={task} -> {len(pairs)} pairs x {n_seeds} seeds = {len(jobs)} runs "
          f"(max_iterations={max_iterations})", flush=True)

    def _run_one(pair, seed_idx):
        x = pair.x
        seed = seed_base + seed_idx * 1000
        state = pipeline.run(x, temperature, seed)
        tau_h = state.get("_repair_iterations", 0)
        success = not is_failure(state.get(condition_slot, ""))
        print(f"  [{task}] pair={pair.metadata.get('base_id')} seed={seed}: "
              f"tau_H={tau_h} success={success}", flush=True)
        return {
            "task": task,
            "pair_id": pair.metadata.get("base_id"),
            "seed": seed,
            "tau_H": tau_h,
            "success": success,
            "max_iterations": max_iterations,
        }

    rows = [_run_one(pair, seed_idx) for pair, seed_idx in jobs]

    return pd.DataFrame(rows)


def termination_summary(df: pd.DataFrame) -> dict:
    return {
        "n_runs": len(df),
        "termination_rate": float(df["success"].mean()) if len(df) else float("nan"),
        "tau_H_mean": float(df["tau_H"].mean()) if len(df) else float("nan"),
        "tau_H_max": float(df["tau_H"].max()) if len(df) else float("nan"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="F0.2 Termination")
    parser.add_argument("--task", type=str, default=DEFAULT_TASK)
    parser.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    parser.add_argument("--n-seeds", type=int, default=DEFAULT_N_SEEDS)
    parser.add_argument("--seed-base", type=int, default=0)
    args = parser.parse_args()

    df = run(task=args.task, temperature=args.temperature, n_seeds=args.n_seeds, seed_base=args.seed_base)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = LOGS_DIR / f"{EXPERIMENT_NAME}.csv"
    df.to_csv(csv_path, index=False)

    summary = termination_summary(df)
    print(f"Wrote {len(df)} rows to {csv_path}")
    print(f"Termination summary: {summary}")


if __name__ == "__main__":
    main()
