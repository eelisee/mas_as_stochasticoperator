"""Input metric d_X and output metric d_Y implementations.

All metrics are switchable via config only.
"""

from __future__ import annotations

import re
from typing import Callable

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from core.embeddings import embed, embed_batch

# Lightweight regex-based entity extractor used for entity_jaccard.
# Captures capitalised word sequences and standalone numbers as a stand-in
# for a full NER pipeline (configs/metrics.yaml: entity_jaccard.backend=regex).
_ENTITY_RE = re.compile(r"\b[A-Z][a-zA-Z]*(?:\s+[A-Z][a-zA-Z]*)*\b|\b\d+(?:\.\d+)?\b")

# Embedding-based metrics
def euclidean_distance(x: str, x_prime: str, embedding_model: str | None = None) -> float:
    """d_X(x, x') = || e(x) - e(x') ||_2 (main.tex Definition 2.1 / Example)."""
    ex, exp = embed_batch([x, x_prime], model_name=embedding_model)
    return float(np.linalg.norm(ex - exp))


def cosine_distance(x: str, x_prime: str, embedding_model: str | None = None) -> float:
    """1 - cosine similarity between e(x) and e(x')."""
    ex, exp = embed_batch([x, x_prime], model_name=embedding_model)
    num = float(np.dot(ex, exp))
    denom = float(np.linalg.norm(ex) * np.linalg.norm(exp))
    if denom == 0.0:
        return 0.0
    return 1.0 - num / denom


# Lexical metrics
def tfidf_cosine_distance(x: str, x_prime: str, max_features: int = 5000) -> float:
    """1 - cosine similarity of TF-IDF vectors fit on the pair (x, x')."""
    vectorizer = TfidfVectorizer(max_features=max_features)
    matrix = vectorizer.fit_transform([x, x_prime])
    if matrix.shape[1] == 0:
        return 0.0
    a, b = matrix.toarray()
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0.0:
        return 0.0
    return 1.0 - float(np.dot(a, b)) / denom


def _tokenize(text: str) -> list[str]:
    return text.split()


def levenshtein_distance(x: str, x_prime: str, level: str = "token") -> float:
    """Normalised edit distance.

    level="token": edit distance over whitespace tokens, normalised by the
    longer sequence's length.
    """
    if level == "token":
        a, b = _tokenize(x), _tokenize(x_prime)
    else:
        a, b = list(x), list(x_prime)

    if len(a) == 0 and len(b) == 0:
        return 0.0

    n, m = len(a), len(b)
    dp = np.zeros((n + 1, m + 1), dtype=np.int64)
    dp[:, 0] = np.arange(n + 1)
    dp[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            dp[i, j] = min(
                dp[i - 1, j] + 1,      # deletion
                dp[i, j - 1] + 1,      # insertion
                dp[i - 1, j - 1] + cost,  # substitution
            )
    edit = float(dp[n, m])
    return edit / max(n, m)


def entity_jaccard_distance(x: str, x_prime: str, backend: str = "regex") -> float:
    """1 - Jaccard similarity of extracted entity sets."""
    if backend != "regex":
        raise NotImplementedError(f"entity_jaccard backend '{backend}' not implemented")

    ents_x = {m.group(0) for m in _ENTITY_RE.finditer(x)}
    ents_xp = {m.group(0) for m in _ENTITY_RE.finditer(x_prime)}

    if not ents_x and not ents_xp:
        return 0.0

    union = ents_x | ents_xp
    intersection = ents_x & ents_xp
    return 1.0 - len(intersection) / len(union)


def dependency_tree_distance(x: str, x_prime: str, enabled: bool = False) -> float:
    """Optional stub.

    Disabled by default in configs/metrics.yaml. Raises if invoked while
    disabled so that misconfiguration is caught explicitly rather than
    silently degrading.
    """
    if not enabled:
        raise NotImplementedError(
            "dependency_tree metric is disabled (configs/metrics.yaml: "
            "input_metrics.dependency_tree.enabled=false)"
        )
    raise NotImplementedError("dependency_tree metric requires a spaCy parser model")


# Output metric d_Y
def output_distance(y: str, y_prime: str, embedding_model: str | None = None) -> float:
    """d_Y(y, y') = || e(y) - e(y') ||_2."""
    return euclidean_distance(y, y_prime, embedding_model=embedding_model)


def embed_outputs(outputs: list[str], embedding_model: str | None = None) -> np.ndarray:
    """Embed a sample set Y into R^{S x d} for Wasserstein computation."""
    return embed_batch(outputs, model_name=embedding_model)


# Registry
INPUT_METRICS: dict[str, Callable[..., float]] = {
    "euclidean": euclidean_distance,
    "cosine": cosine_distance,
    "tfidf_cosine": tfidf_cosine_distance,
    "levenshtein": levenshtein_distance,
    "entity_jaccard": entity_jaccard_distance,
    "dependency_tree": dependency_tree_distance,
}


def compute_input_distance(x: str, x_prime: str, metric_name: str, **kwargs) -> float:
    """d_X(x, x') dispatched by metric_name (configs/metrics.yaml)."""
    if metric_name not in INPUT_METRICS:
        raise ValueError(f"Unknown input metric: {metric_name}")
    return INPUT_METRICS[metric_name](x, x_prime, **kwargs)
