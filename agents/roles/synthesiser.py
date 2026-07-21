"""Synthesiser agent (multi-hop QA pipeline, slot z3, reads z0, z1, z2).
Planner -> Retriever -> Synthesiser.
"""

from __future__ import annotations

from agents.configuration import Agent
from agents.roles._common import identity_decode, make_prompt_encoder

PROMPT_TEMPLATE = (
    "/no_think\n"
    "Using the plan and the retrieved information below, produce the final "
    "answer to the question. Be concise and direct.\n\n"
    "Question:\n{z0}\n\n"
    "Plan:\n{z1}\n\n"
    "Retrieved information:\n{z2}\n\n"
    "Final answer:"
)


def build_agent(model: str) -> Agent:
    return Agent(
        role="synthesiser",
        model=model,
        prompt_encode=make_prompt_encoder(PROMPT_TEMPLATE),
        read_mask=["z0", "z1", "z2"],
        write_slot="z3",
        decode=identity_decode,
    )
