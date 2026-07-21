"""Central safety switch for the empirical package.

Set ALLOW_MODEL_CALLS=true in the environment (or flip the default below)
to permit outbound Ollama generation requests.  The default is False,
making every analysis path that touches only cached data runnable
without any running LLM backend.

    ALLOW_MODEL_CALLS=false  (default)
        core/model_interface.generate() raises ModelCallsDisabledError
        before calling the network. All experiments (F0.1–F1.4),
        the reporting scripts, and the subanalysis scripts still work
        because they replay cached outputs from cache/generation_cache.sqlite3
        and cache/embeddings/*.npy.

    ALLOW_MODEL_CALLS=true
        Normal operation: cache miss leads to Ollama HTTP call, which then writes to cache.
        Set this only when re-running generation (requires a local Ollama
        server with the model pulled).
"""

import os

ALLOW_MODEL_CALLS: bool = os.environ.get("ALLOW_MODEL_CALLS", "false").lower() in (
    "1", "true", "yes",
)


class ModelCallsDisabledError(RuntimeError):
    """Raised when generate() is invoked with ALLOW_MODEL_CALLS=false."""
