"""Pair generation for the code-generation task.

Regimes: paraphrase specs, minimal requirement change, semantic shift, random.
"""

from __future__ import annotations

from core.lipschitz import InputPair
from pair_generation._common import _substitute_words, load_task_data, paraphrase, pick_unrelated

DATA_DIR = "tasks/code_generation"

# Small, reversible toggles for "minimal_requirement_change": flips one
# constraint while leaving the rest of the specification intact.
MINIMAL_CHANGE_MAP: dict[str, str] = {
    "ignoring case and spaces": "considering case and spaces",
    "case-insensitive": "case-sensitive",
    "ascending order": "descending order",
    "appears first": "appears last",
}

MINIMAL_CHANGE_FALLBACK = " The function must run in O(n) time."

# Substitutions that alter the core requirement of the specification.
SEMANTIC_SHIFT_MAP: dict[str, str] = {
    "reads the same forwards and backwards": "does NOT read the same forwards and backwards",
    "ascending order": "descending order",
    "number of vowels": "number of consonants",
    "flattens an arbitrarily nested list": "flattens only the first level of a nested list",
    "most frequently occurring element": "least frequently occurring element",
    "is a prime number": "is NOT a prime number",
}


def minimal_requirement_change(text: str) -> str:
    shifted = _substitute_words(text, MINIMAL_CHANGE_MAP)
    if shifted == text:
        shifted = text.rstrip() + MINIMAL_CHANGE_FALLBACK
    return shifted


def semantic_shift(text: str) -> str:
    shifted = _substitute_words(text, SEMANTIC_SHIFT_MAP)
    if shifted == text:
        shifted = "Reverse the goal: " + text[0].lower() + text[1:]
    return shifted


PAIR_GENERATORS = {
    "paraphrase_specs": paraphrase,
    "minimal_requirement_change": minimal_requirement_change,
    "semantic_shift": semantic_shift,
}


def generate_pairs(pair_types: list[str] | None = None) -> list[InputPair]:
    """Generate (x, x') pairs for every base specification and requested pair type."""
    items = load_task_data(DATA_DIR)
    pair_types = pair_types or list(PAIR_GENERATORS.keys()) + ["random"]

    pairs: list[InputPair] = []
    for i, item in enumerate(items):
        x = item["text"]
        for pair_type in pair_types:
            if pair_type == "random":
                x_prime = pick_unrelated(items, i)["text"]
            else:
                x_prime = PAIR_GENERATORS[pair_type](x)
            pairs.append(
                InputPair(
                    x=x,
                    x_prime=x_prime,
                    pair_type=pair_type,
                    metadata={"task": "code_generation", "base_id": item["id"]},
                )
            )
    return pairs
