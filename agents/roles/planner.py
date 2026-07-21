"""Planner agent (multi-hop QA pipeline, slot z1, reads z0).
Planner -> Retriever -> Synthesiser.
"""

from __future__ import annotations

from agents.configuration import Agent
from agents.roles._common import identity_decode, make_prompt_encoder

PROMPT_TEMPLATE = (
    "/no_think\n"
    "Decompose the following multi-hop question into an ordered list of "
    "sub-questions or reasoning steps required to answer it.\n\n"
    "Question:\n{z0}\n\n"
    "Plan:"
)


def build_agent(model: str) -> Agent:
    return Agent(
        role="planner",
        model=model,
        prompt_encode=make_prompt_encoder(PROMPT_TEMPLATE),
        read_mask=["z0"],
        write_slot="z1",
        decode=identity_decode,
    )
