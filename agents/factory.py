"""Build PipelineConfig instances from configs/tasks.yaml + configs/models.yaml.

This is the only place that wires task configuration to concrete agent
roles. core/ and agents/roles/* remain experiment-agnostic.
"""

from __future__ import annotations

from pathlib import Path

import yaml

from agents.configuration import Agent, PipelineConfig, RepairLoop
from agents.roles import (
    coder,
    critic,
    generator,
    planner,
    refiner,
    repair_coder,
    retriever,
    synthesiser,
    tester,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TASKS_CONFIG_PATH = PROJECT_ROOT / "configs" / "tasks.yaml"
MODELS_CONFIG_PATH = PROJECT_ROOT / "configs" / "models.yaml"

ROLE_BUILDERS = {
    "generator": generator.build_agent,
    "critic": critic.build_agent,
    "refiner": refiner.build_agent,
    "planner": planner.build_agent,
    "retriever": retriever.build_agent,
    "synthesiser": synthesiser.build_agent,
    "coder": coder.build_agent,
    "tester": tester.build_agent,
    "repair_coder": repair_coder.build_agent,
}


def _load_yaml(path: Path) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def load_tasks_config() -> dict:
    return _load_yaml(TASKS_CONFIG_PATH)["tasks"]


def load_models_config() -> dict:
    return _load_yaml(MODELS_CONFIG_PATH)


def build_agent(role: str, model: str) -> Agent:
    if role not in ROLE_BUILDERS:
        raise ValueError(f"Unknown agent role: {role}")
    return ROLE_BUILDERS[role](model)


def build_pipeline_config(task_name: str, role_models: dict | None = None) -> PipelineConfig:
    """Construct the PipelineConfig for `task_name`.

    `role_models` overrides configs/models.yaml::role_models for this run
    (used by experiments that vary the model per role).
    """
    tasks_cfg = load_tasks_config()
    models_cfg = load_models_config()

    if task_name not in tasks_cfg:
        raise ValueError(f"Unknown task: {task_name}")

    task_cfg = tasks_cfg[task_name]
    resolved_role_models = dict(models_cfg.get("role_models", {}))
    if role_models:
        resolved_role_models.update(role_models)

    agents: list[Agent] = []
    for step in task_cfg["pipeline"]:
        role = step["role"]
        model = resolved_role_models.get(role, models_cfg["default_model"])
        agent = build_agent(role, model)
        # honour the read_mask declared in tasks.yaml (overrides role default)
        agent.read_mask = step["read_mask"]
        agent.write_slot = step["slot"]
        agents.append(agent)

    repair_loop = None
    repair_cfg = task_cfg.get("repair_loop", {})
    if repair_cfg.get("enabled", False):
        repair_model = resolved_role_models.get("repair_coder", models_cfg["default_model"])
        repair_agent = repair_coder.build_agent(repair_model, write_slot="z1")
        retest_agent = build_agent("tester", resolved_role_models.get("tester", models_cfg["default_model"]))
        repair_loop = RepairLoop(
            repair_agent=repair_agent,
            retest_agent=retest_agent,
            target_slot="z1",
            condition_slot=repair_cfg.get("condition_slot", "z2"),
            is_failure=tester.is_failure,
            max_iterations=repair_cfg.get("max_iterations", 3),
        )

    return PipelineConfig(agents=agents, repair_loop=repair_loop)


def build_single_agent_runner(task_name: str, role: str, model: str | None = None):
    """Return a `generate_fn(x, temperature, seed) -> str` for a single agent
    acting on read_mask=[z0] (used by per-role Lipschitz experiments.
    """
    models_cfg = load_models_config()
    model = model or models_cfg.get("role_models", {}).get(role, models_cfg["default_model"])
    agent = build_agent(role, model)
    agent.read_mask = ["z0"]

    def generate_fn(x: str, temperature: float, seed: int) -> str:
        return agent.step({"z0": x}, temperature, seed)

    return generate_fn


def build_pipeline_runner(task_name: str, role_models: dict | None = None):
    """Return a `generate_fn(x, temperature, seed) -> str` for the full
    round operator P (main.tex Definition: Round operator), executing the
    pipeline and returning the task's output slot.
    """
    task_cfg = load_tasks_config()[task_name]
    output_slot = task_cfg["output_slot"]
    pipeline = build_pipeline_config(task_name, role_models=role_models)

    def generate_fn(x: str, temperature: float, seed: int) -> str:
        final_state = pipeline.run(x, temperature, seed)
        return final_state.get(output_slot, "")

    return generate_fn
