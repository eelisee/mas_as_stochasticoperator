"""Critic agent (summarisation pipeline, slot z2, reads z0, z1).
Generator -> Critic -> Refiner.
"""

from __future__ import annotations

from agents.configuration import Agent
from agents.roles._common import identity_decode, make_prompt_encoder

PROMPT_TEMPLATE = (
    "/no_think\n"
    "You are a critical reviewer. Given the original text and a candidate "
    "summary, identify any issues with the summary's accuracy, completeness, "
    "and clarity.\n\n"
    "Original text:\n{z0}\n\n"
    "Candidate summary:\n{z1}\n\n"
    "Critique:"
)


def build_agent(model: str) -> Agent:
    return Agent(
        role="critic",
        model=model,
        prompt_encode=make_prompt_encoder(PROMPT_TEMPLATE),
        read_mask=["z0", "z1"],
        write_slot="z2",
        decode=identity_decode,
    )
