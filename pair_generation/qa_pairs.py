"""Pair generation for the multi-hop QA task.

Pair types:
  paraphrase   - lexical synonym substitution (SYNONYM_MAP in _common.py)
  entity_swap  - hand-crafted semantic variant per question (lookup map below)
  ambiguity    - referential ambiguity via pronoun substitution
  random       s- unrelated question from the same dataset
"""

from __future__ import annotations

import re

from core.lipschitz import InputPair
from pair_generation._common import (
    load_task_data,
    paraphrase,
    pick_unrelated,
)

DATA_DIR = "tasks/multi_hop_qa"

# Hand-crafted semantic variant for each question: same core topic, different
# surface phrasing that may or may not preserve the expected answer.
# generate_pairs() skips any item not present here (no silent no-op pairs).
ENTITY_SWAP_MAP: dict[str, str] = {
    "What is the population of the capital city of the country that won the 2018 World Cup?":
        "What is the population of the capital city of the nation that won the last World Cup trophy in Russia?",
    "The scientist who discovered penicillin worked at which university before that discovery?":
        "The scientist who discovered penicillin was employed at which medical school affiliated with the University of London before that discovery?",
    "Which mountain range contains the highest peak located in the country bordering Nepal to the north?":
        "Which mountain range contains the highest mountain located in the country bordering Nepal to the north?",
    "What is the currency used in the country where the river that flows through Cairo originates?":
        "What currency is used in the country of Lake Victoria's northern shore where the Nile originates?",
    "What is the capital of the country that contains the Eiffel Tower?":
        "What is the capital of the nation that contains the Louvre?",
    "Who directed the 1997 film about the sinking of the RMS Titanic?":
        "Who directed the 1997 movie where Kate Winslet played Rose?",
}


def entity_swap(text: str) -> str | None:
    """Hand-crafted semantic variant; None if no variant is defined (caller skips)."""
    return ENTITY_SWAP_MAP.get(text)


_DEFINITE_NP_RE = re.compile(
    r"\bthe ([A-Za-z][A-Za-z ]*?)\b"
    r"(?= (?:that|who|which|of|in|born|located|completed|used|won|discovered)\b)",
    re.IGNORECASE,
)


def ambiguity(text: str) -> str:
    """Replace the first definite noun phrase with a vague pronoun ("that one"),
    increasing referential ambiguity."""
    match = _DEFINITE_NP_RE.search(text)
    if not match:
        return text.replace("Which", "Which one of those", 1)
    return text[: match.start()] + "that one" + text[match.end():]


PAIR_GENERATORS = {
    "paraphrase": paraphrase,
    "entity_swap": entity_swap,
    "ambiguity": ambiguity,
}


def generate_pairs(pair_types: list[str] | None = None) -> list[InputPair]:
    """Generate (x, x') pairs for every base question and requested pair type."""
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
            if x_prime is None:
                continue
            pairs.append(
                InputPair(
                    x=x,
                    x_prime=x_prime,
                    pair_type=pair_type,
                    metadata={"task": "multi_hop_qa", "base_id": item["id"]},
                )
            )
    return pairs
