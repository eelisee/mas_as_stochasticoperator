"""Embedding interface e: X x Y -> R^d.
"""

from __future__ import annotations

import hashlib
import threading
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "configs" / "metrics.yaml"
CACHE_DIR = PROJECT_ROOT / "cache" / "embeddings"

_lock = threading.Lock()
_model_registry: dict = {}
_config_cache: dict | None = None


def _load_config() -> dict:
    global _config_cache
    if _config_cache is None:
        with open(CONFIG_PATH, "r") as f:
            _config_cache = yaml.safe_load(f)
    return _config_cache


def _get_model(model_name: str):
    """Load and cache a SentenceTransformer model by name."""
    with _lock:
        if model_name not in _model_registry:
            from sentence_transformers import SentenceTransformer

            _model_registry[model_name] = SentenceTransformer(model_name)
        return _model_registry[model_name]


def _text_key(text: str, model_name: str) -> str:
    payload = f"{model_name}|{text}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def embed(text: str, model_name: str | None = None, normalize: bool | None = None) -> np.ndarray:
    """Embed a single string into R^d: e(x)."""
    return embed_batch([text], model_name=model_name, normalize=normalize)[0]


def embed_batch(
    texts: Sequence[str],
    model_name: str | None = None,
    normalize: bool | None = None,
) -> np.ndarray:
    """Embed a batch of strings, returning shape (len(texts), d).

    Disk-cached per (model_name, text) so repeated evaluations are free.
    """
    cfg = _load_config()["embedding"]
    model_name = model_name or cfg["model_name"]
    if normalize is None:
        normalize = cfg.get("normalize", True)

    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    results: list[np.ndarray | None] = [None] * len(texts)
    to_compute: list[int] = []

    for i, text in enumerate(texts):
        key = _text_key(text, model_name)
        path = CACHE_DIR / f"{key}.npy"
        if path.exists():
            results[i] = np.load(path)
        else:
            to_compute.append(i)

    if to_compute:
        model = _get_model(model_name)
        batch = [texts[i] for i in to_compute]
        embeddings = model.encode(
            batch, normalize_embeddings=normalize, convert_to_numpy=True
        )
        for idx, vec in zip(to_compute, embeddings):
            results[idx] = vec.astype(np.float64)
            key = _text_key(texts[idx], model_name)
            np.save(CACHE_DIR / f"{key}.npy", results[idx])

    return np.stack(results, axis=0)
