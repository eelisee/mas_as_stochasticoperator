"""Unified LLM API: Ollama backend with caching.
Safety switch: when config.ALLOW_MODEL_CALLS is False (the default), any
call that would require a live Ollama request raises ModelCallsDisabledError.
Cache hits are always allowed regardless of the switch, so the full analysis
pipeline runs without any ollama access.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import threading
import time
from pathlib import Path
from typing import Optional

import requests
import yaml

from config import ALLOW_MODEL_CALLS, ModelCallsDisabledError

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = PROJECT_ROOT / "cache"
LOGS_DIR = PROJECT_ROOT / "logs"
CACHE_DB_PATH = CACHE_DIR / "generation_cache.sqlite3"
LOG_PATH = LOGS_DIR / "generation_log.jsonl"
CONFIG_PATH = PROJECT_ROOT / "configs" / "models.yaml"

_lock = threading.Lock()
_config_cache: Optional[dict] = None


def _load_config() -> dict:
    global _config_cache
    if _config_cache is None:
        with open(CONFIG_PATH, "r") as f:
            _config_cache = yaml.safe_load(f)
    return _config_cache


def _ensure_dirs() -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)


def _get_db() -> sqlite3.Connection:
    _ensure_dirs()
    conn = sqlite3.connect(CACHE_DB_PATH, timeout=30)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS generations (
            cache_key TEXT PRIMARY KEY,
            model TEXT NOT NULL,
            prompt_hash TEXT NOT NULL,
            temperature REAL NOT NULL,
            seed INTEGER NOT NULL,
            output TEXT NOT NULL,
            created_at REAL NOT NULL
        )
        """
    )
    conn.commit()
    return conn


def _cache_key(model: str, prompt: str, temperature: float, seed: int) -> str:
    """cache_key = hash(model + prompt + temperature + seed) (2.1.5)."""
    payload = f"{model}|{prompt}|{temperature!r}|{seed}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _prompt_hash(prompt: str) -> str:
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:16]


def _log_call(model: str, prompt: str, temperature: float, seed: int,
               latency: float, cache_hit: bool) -> None:
    _ensure_dirs()
    record = {
        "model": model,
        "prompt_hash": _prompt_hash(prompt),
        "temperature": temperature,
        "seed": seed,
        "latency": latency,
        "cache_hit": cache_hit,
        "timestamp": time.time(),
    }
    with _lock:
        with open(LOG_PATH, "a") as f:
            f.write(json.dumps(record) + "\n")


class OllamaError(RuntimeError):
    """Raised when the Ollama backend is unreachable after all retries."""


def _call_ollama(model: str, prompt: str, temperature: float, seed: int) -> str:
    cfg = _load_config()["ollama"]
    url = cfg["base_url"].rstrip("/") + cfg["endpoint"]
    payload = {
        "model": model,
        "prompt": prompt,
        "temperature": temperature,
        "seed": seed,
        "stream": False,
    }
    max_retries = cfg.get("max_retries", 3)
    backoff_base = cfg.get("backoff_base", 2.0)
    timeout = cfg.get("timeout", 120)

    last_exc: Optional[Exception] = None
    for attempt in range(max_retries):
        try:
            resp = requests.post(url, json=payload, timeout=timeout)
            resp.raise_for_status()
            data = resp.json()
            return data.get("response", "")
        except (requests.RequestException, ValueError) as exc:
            last_exc = exc
            if attempt < max_retries - 1:
                time.sleep(backoff_base ** attempt)

    # NEVER silently degrade to another backend (2.1.7)
    raise OllamaError(
        f"Ollama unreachable at {url} after {max_retries} attempts: {last_exc}"
    )


def generate(model: str, prompt: str, temperature: float, seed: int) -> str:
    """Deterministic generation through the local Ollama runtime.

    Identical (prompt, model, temperature, seed) produces identical
    outputs and is served from the cache.
    """
    key = _cache_key(model, prompt, temperature, seed)
    conn = _get_db()
    try:
        start = time.perf_counter()
        row = conn.execute(
            "SELECT output FROM generations WHERE cache_key = ?", (key,)
        ).fetchone()
        if row is not None:
            latency = time.perf_counter() - start
            _log_call(model, prompt, temperature, seed, latency, cache_hit=True)
            return row[0]

        # Guard: abort before any ollama call when model calls are disabled.
        if not ALLOW_MODEL_CALLS:
            raise ModelCallsDisabledError(
                "Cache miss and ALLOW_MODEL_CALLS=false.  "
                "Set ALLOW_MODEL_CALLS=true to permit Ollama generation requests.  "
                "See config.py."
            )

        output = _call_ollama(model, prompt, temperature, seed)
        latency = time.perf_counter() - start

        conn.execute(
            "INSERT OR REPLACE INTO generations "
            "(cache_key, model, prompt_hash, temperature, seed, output, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (key, model, _prompt_hash(prompt), temperature, seed, output, time.time()),
        )
        conn.commit()
        _log_call(model, prompt, temperature, seed, latency, cache_hit=False)
        return output
    finally:
        conn.close()
