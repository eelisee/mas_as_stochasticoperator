"""Shared helpers for role prompt encoding/decoding:
Agent interface; main.tex Definition: Agent -- pi^-, T^lm_tau, pi^+).
"""

from __future__ import annotations

import re
from typing import Callable


class _BlankMissing(dict):
    """dict that renders any unset format key as the empty string."""

    def __missing__(self, key):
        return ""


def make_prompt_encoder(template: str) -> Callable[[dict], str]:
    """Build a deterministic pi^- that fills `template` from read slots.

    Slots that are None (not yet written) or absent from `read_state`
    entirely (e.g. when an agent is run with a restricted read_mask, as in
    build_single_agent_runner / F1.4) are rendered as the empty string.
    """

    def encode(read_state: dict) -> str:
        safe = _BlankMissing({k: ("" if v is None else v) for k, v in read_state.items()})
        return template.format_map(safe)

    return encode


_CODE_FENCE_RE = re.compile(r"```(?:[a-zA-Z0-9_+-]*\n)?(.*?)```", re.DOTALL)


def strip_code_fences(text: str) -> str:
    """pi^+ for code-producing agents: extract code from ```...``` fences if present."""
    text = text.strip()
    match = _CODE_FENCE_RE.search(text)
    if match:
        return match.group(1).strip()
    return text


def identity_decode(text: str) -> str:
    """pi^+ for text-producing agents: trim surrounding whitespace."""
    return text.strip()
