"""Shared helper functions for deterministic pair generation.

All transformations below are functions of the input text with no model
calls, no randomness. This keeps pair generation reproducible from the
dataset alone, independent of seeds.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_task_data(data_dir: str) -> list[dict]:
    path = PROJECT_ROOT / data_dir / "data.json"
    with open(path, "r") as f:
        return json.load(f)


# A small, fixed synonym table used for deterministic "paraphrase" pairs.
# Substitution is whole-word, case-preserving for the first letter only.
SYNONYM_MAP: dict[str, str] = {
    "approved": "endorsed",
    "new": "fresh",
    "plan": "scheme",
    "expand": "enlarge",
    "reduce": "lower",
    "showing": "demonstrating",
    "improves": "enhances",
    "found": "discovered",
    "popular": "well-known",
    "says": "states",
    "issued": "released",
    "predicting": "forecasting",
    "advised": "recommended",
    "announced": "revealed",
    "available": "obtainable",
    "opened": "unveiled",
    "featuring": "showcasing",
    "discovered": "uncovered",
    "country": "nation",
    "city": "town",
    "company": "firm",
    "scientist": "researcher",
    "university": "college",
    "mountain": "peak",
    "river": "stream",
    "bridge": "crossing",
    "function": "method",
    "returns": "outputs",
    "input": "given",
    "list": "sequence",
    "string": "text",
    "integer": "whole number",
    "write": "implement",
    "merges": "combines",
    "flattens": "unnests",
    "frequently": "commonly",
    "film": "movie",
    "directed": "helmed",
}

# Fixed entity substitution table for "entity_swap" pairs.
ENTITY_MAP: dict[str, str] = {
    "Maria": "Elena",
    "200": "150",
    "30": "25",
    "12": "15",
}


def _substitute_words(text: str, mapping: dict[str, str]) -> str:
    """Whole-word, case-aware substitution using a fixed dictionary."""
    result = text
    for src, dst in mapping.items():
        pattern = re.compile(rf"\b{re.escape(src)}\b")

        def repl(match: re.Match, dst: str = dst) -> str:
            token = match.group(0)
            if token[0].isupper():
                return dst[0].upper() + dst[1:]
            return dst

        result = pattern.sub(repl, result)
    return result


def paraphrase(text: str) -> str:
    """Deterministic lexical paraphrase via fixed synonym substitution."""
    return _substitute_words(text, SYNONYM_MAP)


def entity_swap(text: str) -> str:
    """Deterministic entity/number substitution via a fixed mapping."""
    return _substitute_words(text, ENTITY_MAP)


def minimal_edit(text: str) -> str:
    """Change a single token: the first number found, or otherwise the
    first occurrence of "the"/"a" is duplicated as a minimal edit."""
    match = re.search(r"\b\d+\b", text)
    if match:
        n = int(match.group(0))
        return text[: match.start()] + str(n + 1) + text[match.end():]

    match = re.search(r"\bthe\b", text)
    if match:
        return text[: match.start()] + "a" + text[match.end():]

    return text + "."


def append_sentence(text: str, sentence: str) -> str:
    """Deterministic expansion: append a fixed elaborating sentence."""
    return text.rstrip() + " " + sentence


def duplicate_first_sentence(text: str) -> str:
    """Deterministic redundancy: repeat the first sentence."""
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    if not sentences:
        return text
    return sentences[0] + " " + sentences[0] + " " + " ".join(sentences[1:])


def pick_unrelated(items: list[dict], index: int) -> dict:
    """Deterministically pick an unrelated item for "random" pairs:
    the item at position (index + 1) mod len(items)."""
    return items[(index + 1) % len(items)]
