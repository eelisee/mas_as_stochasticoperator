"""Pair generation for the summarisation task.

Regimes: paraphrase, minimal edit, semantic shift, expansion, redundancy, random.
"""

from __future__ import annotations

from core.lipschitz import InputPair
from pair_generation._common import (
    _substitute_words,
    append_sentence,
    duplicate_first_sentence,
    load_task_data,
    minimal_edit,
    paraphrase,
    pick_unrelated,
)

DATA_DIR = "tasks/summarisation"

# Meaning-altering substitutions for "semantic_shift" (cf. SYNONYM_MAP, which
# is meaning-preserving).
SEMANTIC_SHIFT_MAP: dict[str, str] = {
    "approved": "rejected",
    "expand": "shrink",
    "improves": "worsens",
    "popular": "unpopular",
    "increase": "decrease",
    "heavy": "light",
    "longer": "shorter",
    "faster": "slower",
    "ancient": "modern",
}

EXPANSION_SENTENCE = "Further details are expected to be released in a follow-up announcement."


def semantic_shift(text: str) -> str:
    shifted = _substitute_words(text, SEMANTIC_SHIFT_MAP)
    if shifted == text:
        # fall back: negate the first sentence's main verb is non-trivial;
        # instead, prepend an explicit contradiction (deterministic).
        shifted = "Contrary to the report, " + text[0].lower() + text[1:]
    return shifted


PAIR_GENERATORS = {
    "paraphrase": paraphrase,
    "minimal_edit": minimal_edit,
    "semantic_shift": semantic_shift,
    "expansion": lambda t: append_sentence(t, EXPANSION_SENTENCE),
    "redundancy": duplicate_first_sentence,
}


def generate_pairs(pair_types: list[str] | None = None) -> list[InputPair]:
    """Generate (x, x') pairs for every base document and requested pair type.

    "random" pairs an item with the next item in the dataset (deterministic),
    not a transformation of x itself.
    """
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
                    metadata={"task": "summarisation", "base_id": item["id"]},
                )
            )
    return pairs
