"""Coder agent (code-generation pipeline, slot z1, reads z0).
Coder -> Tester -> Repair_coder.
"""

from __future__ import annotations

from agents.configuration import Agent
from agents.roles._common import make_prompt_encoder, strip_code_fences

PROMPT_TEMPLATE = (
    "/no_think\n"
    "Write Python code that implements the following specification. "
    "Output only the code, in a single ```python``` fenced block.\n\n"
    "Specification:\n{z0}\n\n"
    "Code:"
)


def build_agent(model: str) -> Agent:
    return Agent(
        role="coder",
        model=model,
        prompt_encode=make_prompt_encoder(PROMPT_TEMPLATE),
        read_mask=["z0"],
        write_slot="z1",
        decode=strip_code_fences,
    )
