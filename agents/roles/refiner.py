"""Refiner agent (summarisation pipeline, slot z3, reads z0, z1, z2).

Generator -> Critic -> Refiner.
"""

from __future__ import annotations

from agents.configuration import Agent
from agents.roles._common import identity_decode, make_prompt_encoder

PROMPT_TEMPLATE = (
    "/no_think\n"
    "Revise the candidate summary using the critique to produce an improved "
    "summary of the original text.\n\n"
    "Original text:\n{z0}\n\n"
    "Candidate summary:\n{z1}\n\n"
    "Critique:\n{z2}\n\n"
    "Revised summary:"
)


def build_agent(model: str) -> Agent:
    return Agent(
        role="refiner",
        model=model,
        prompt_encode=make_prompt_encoder(PROMPT_TEMPLATE),
        read_mask=["z0", "z1", "z2"],
        write_slot="z3",
        decode=identity_decode,
    )
