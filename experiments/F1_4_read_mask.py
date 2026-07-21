"""F1.4 -- Read mask sensitivity.

Sweep |R_k|, the number of upstream slots the final agent of each pipeline
is allowed to read, and measure how L_hat_k changes.

For each task, the final pipeline agent (read_mask = [z0, z1, ..., z_{n-1}])
is evaluated with read masks {z0}, {z0, z1}, ..., {z0, ..., z_{n-1}}. Slots
outside the candidate mask are blanked (set to the empty string) before
prompt encoding, so only z0 (the perturbed input) and the masked context
slots are visible to the agent.

Context slots (z1, ..., z_{n-1}) are precomputed once per base input x with a
fixed seed and held constant across the (x, x') comparison, isolating the
effect of read-mask size on sensitivity to the perturbation in z0.
"""

from __future__ import annotations

import argparse

import pandas as pd

from agents.factory import build_agent, build_pipeline_config, load_models_config
from core.lipschitz import aggregate_lipschitz
from core.logging_utils import LOGS_DIR
from core.model_interface import generate
from experiments._common import evaluate_pairs, get_pairs, load_sampling_config, load_tasks_config

EXPERIMENT_NAME = "F1_4_read_mask"
DEFAULT_TEMPERATURE = 0.7
DEFAULT_METRIC = "euclidean"
CONTEXT_SEED = 999


def _precompute_context(task: str, x: str, temperature: float) -> dict:
    """Run the upstream pipeline on x with a fixed seed to obtain z1, ..., z_{n-1}."""
    pipeline = build_pipeline_config(task)
    upstream = pipeline.agents[:-1]
    state = {"z0": x}
    for k, agent in enumerate(upstream):
        state[agent.write_slot] = agent.step(state, temperature, CONTEXT_SEED + k)
    return state


def _make_masked_generate_fn(final_agent, context_keys: list[str], fixed_context: dict):
    def generate_fn(x: str, temperature: float, seed: int) -> str:
        read_state = {"z0": x}
        for k in context_keys:
            read_state[k] = fixed_context.get(k, "") if k in final_agent.read_mask else ""
        prompt = final_agent.prompt_encode(read_state)
        raw = generate(model=final_agent.model, prompt=prompt, temperature=temperature, seed=seed)
        return final_agent.decode(raw)

    return generate_fn


def run(
    temperature: float = DEFAULT_TEMPERATURE,
    metric: str = DEFAULT_METRIC,
    seed_base: int = 0,
) -> pd.DataFrame:
    sampling_cfg = load_sampling_config()["sampling"]
    tasks_cfg = load_tasks_config()
    models_cfg = load_models_config()

    rows = []
    for task, task_cfg in tasks_cfg.items():
        pairs = get_pairs(task, pair_types=["paraphrase"] if task != "code_generation" else ["paraphrase_specs"])
        final_step = task_cfg["pipeline"][-1]
        full_read_mask = final_step["read_mask"]
        context_keys = [k for k in full_read_mask if k != "z0"]

        role_models = models_cfg.get("role_models", {})
        final_agent = build_agent(final_step["role"], role_models.get(final_step["role"], models_cfg["default_model"]))

        print(f"[F1_4] task={task} agent={final_step['role']} -> {len(pairs)} pairs, "
              f"precomputing context for {len(full_read_mask)} read-mask sizes", flush=True)

        # precompute fixed context per base pair (using x only)
        contexts = {
            pair.metadata.get("base_id", i): _precompute_context(task, pair.x, temperature)
            for i, pair in enumerate(pairs)
        }

        for r_size in range(1, len(full_read_mask) + 1):
            candidate_mask = full_read_mask[:r_size]
            final_agent.read_mask = candidate_mask
            print(f"[F1_4]   read_mask_size={r_size}/{len(full_read_mask)} mask={candidate_mask}", flush=True)

            def _evaluate_one(i: int, pair, candidate_mask=candidate_mask):
                fixed_context = contexts[pair.metadata.get("base_id", i)]
                generate_fn = _make_masked_generate_fn(final_agent, context_keys, fixed_context)
                return evaluate_pairs(
                    generate_fn=generate_fn,
                    pairs=[pair],
                    agent_role=final_step["role"],
                    task=task,
                    temperature=temperature,
                    metric_names=[metric],
                    sampling_cfg=sampling_cfg,
                    seed_base=seed_base + i,
                )

            results = []
            for i, pair in enumerate(pairs):
                results.extend(_evaluate_one(i, pair))

            l_hat = aggregate_lipschitz(results)["L_hat"]
            rows.append(
                {
                    "task": task,
                    "agent": final_step["role"],
                    "read_mask_size": r_size,
                    "read_mask": ",".join(candidate_mask),
                    "L_hat": l_hat,
                }
            )

    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="F1.4 Read mask sensitivity")
    parser.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    parser.add_argument("--metric", type=str, default=DEFAULT_METRIC)
    parser.add_argument("--seed-base", type=int, default=0)
    args = parser.parse_args()

    df = run(temperature=args.temperature, metric=args.metric, seed_base=args.seed_base)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = LOGS_DIR / f"{EXPERIMENT_NAME}.csv"
    df.to_csv(csv_path, index=False)
    print(f"Wrote {len(df)} rows to {csv_path}")
    print(df)


if __name__ == "__main__":
    main()
