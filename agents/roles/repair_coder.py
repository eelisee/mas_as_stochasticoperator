"""Repair-coder agent (code-generation pipeline, slot z3, reads z0, z1, z2).
Coder -> Tester -> Repair_coder.
Also used as the repair-loop agent that rewrites z1.
"""

from __future__ import annotations

from agents.configuration import Agent
from agents.roles._common import make_prompt_encoder, strip_code_fences

PROMPT_TEMPLATE = (
    "/no_think\n"
    "The following code was reviewed against the specification and may "
    "contain bugs. Fix the code based on the test report. Output only the "
    "corrected code, in a single ```python``` fenced block.\n\n"
    "Specification:\n{z0}\n\n"
    "Code:\n{z1}\n\n"
    "Test report:\n{z2}\n\n"
    "Fixed code:"
)


def build_agent(model: str, write_slot: str = "z3") -> Agent:
    """`write_slot` is "z3" for the final pipeline slot, or "z1" when this
    agent is reused inside the repair loop to overwrite the coder's slot.
    """
    return Agent(
        role="repair_coder",
        model=model,
        prompt_encode=make_prompt_encoder(PROMPT_TEMPLATE),
        read_mask=["z0", "z1", "z2"],
        write_slot=write_slot,
        decode=strip_code_fences,
    )
