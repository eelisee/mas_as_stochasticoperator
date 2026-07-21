"""Generator agent (summarisation pipeline, slot z1, reads z0).
Generator -> Critic -> Refiner.
"""

from __future__ import annotations

from agents.configuration import Agent
from agents.roles._common import identity_decode, make_prompt_encoder

PROMPT_TEMPLATE = (
    "/no_think\n"
    "Summarize the following text concisely and accurately.\n\n"
    "Text:\n{z0}\n\n"
    "Summary:"
)


def build_agent(model: str) -> Agent:
    return Agent(
        role="generator",
        model=model,
        prompt_encode=make_prompt_encoder(PROMPT_TEMPLATE),
        read_mask=["z0"],
        write_slot="z1",
        decode=identity_decode,
    )
