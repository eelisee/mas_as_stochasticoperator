"""Tester agent (code-generation pipeline, slot z2, reads z0, z1).
Coder -> Tester -> Repair_coder.
"""

from __future__ import annotations

from agents.configuration import Agent
from agents.roles._common import identity_decode, make_prompt_encoder

PROMPT_TEMPLATE = (
    "/no_think\n"
    "Review the following code against the specification. State whether it "
    "PASSES or FAILS as the first word of your response, then explain any "
    "bugs or missing requirements.\n\n"
    "Specification:\n{z0}\n\n"
    "Code:\n{z1}\n\n"
    "Test report:"
)


def build_agent(model: str) -> Agent:
    return Agent(
        role="tester",
        model=model,
        prompt_encode=make_prompt_encoder(PROMPT_TEMPLATE),
        read_mask=["z0", "z1"],
        write_slot="z2",
        decode=identity_decode,
    )


def is_failure(test_report: str) -> bool:
    """Failure predicate for the repair loop."""
    return "fail" in test_report.strip().lower()[:20]
