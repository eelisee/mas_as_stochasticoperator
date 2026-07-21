"""Retriever agent (multi-hop QA pipeline, slot z2, reads z0, z1).
Planner -> Retriever -> Synthesiser.
"""

from __future__ import annotations

from agents.configuration import Agent
from agents.roles._common import identity_decode, make_prompt_encoder

PROMPT_TEMPLATE = (
    "/no_think\n"
    "Given the question and the plan below, provide the relevant facts "
    "needed to address each step of the plan, drawing on your own "
    "knowledge.\n\n"
    "Question:\n{z0}\n\n"
    "Plan:\n{z1}\n\n"
    "Retrieved information:"
)


def build_agent(model: str) -> Agent:
    return Agent(
        role="retriever",
        model=model,
        prompt_encode=make_prompt_encoder(PROMPT_TEMPLATE),
        read_mask=["z0", "z1"],
        write_slot="z2",
        decode=identity_decode,
    )
