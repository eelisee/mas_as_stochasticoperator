"""Pre-populate the embedding disk cache for matched_floor_check.py, in a
process where the SentenceTransformer model load happens as the very first
heavy import -- before pandas/matplotlib/scipy touch the process.

Rationale: running the full analysis directly hung inside dlopen of
libtensorflow_framework (absl::Mutex "Lock blocking", i.e. a real deadlock
in transformers' TF auto-detection on macOS), triggered on the first
embedding cache miss. That happened only once pandas/scipy/matplotlib were
already loaded in-process; loading the model first, alone, does not hang.
This script isolates the risky step so the main analysis script -- which
never touches matplotlib -- then finds every text already cached and never
needs to import sentence-transformers/torch at all. Read-only: writes only
to cache/embeddings/*.npy (the existing disk embedding cache) and
scratch/. No generation calls.
"""
from __future__ import annotations

import os

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")
os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from core.embeddings import embed_batch  # noqa: E402

print("Warming model with a dummy embed call (first heavy import in this process)...", flush=True)
embed_batch(["__warmup__"])
print("Model loaded OK.", flush=True)

# --- only now import the heavier / unrelated stack ---
import hashlib  # noqa: E402
import sqlite3  # noqa: E402
import urllib.parse  # noqa: E402
from pathlib import Path  # noqa: E402

import pandas as pd  # noqa: E402

from agents.factory import build_agent  # noqa: E402
from experiments._common import get_pairs  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
F1_1_CSV = PROJECT_ROOT / "logs" / "F1_1_role_constants.csv"
DB_PATH = PROJECT_ROOT / "cache" / "generation_cache.sqlite3"

MODEL = "llama3.1:8b"
TEMPERATURE = 0.7


def _cache_key(model: str, prompt: str, temperature: float, seed: int) -> str:
    payload = f"{model}|{prompt}|{temperature!r}|{seed}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _ro_connection() -> sqlite3.Connection:
    quoted = urllib.parse.quote(str(DB_PATH))
    return sqlite3.connect(f"file:{quoted}?mode=ro", uri=True)


def _fetch_outputs(conn, model, prompt, temperature, seed_base, n):
    outputs = []
    for i in range(n):
        key = _cache_key(model, prompt, temperature, seed_base + i)
        row = conn.execute("SELECT output FROM generations WHERE cache_key = ?", (key,)).fetchone()
        if row is not None:
            outputs.append(row[0].strip())
    return outputs


def main() -> None:
    df = pd.read_csv(F1_1_CSV)
    conn = _ro_connection()
    pairs_by_task: dict[str, list] = {}

    all_texts: set[str] = set()
    seen: set[tuple] = set()
    n_records = 0
    for _, row in df.iterrows():
        key = (row["task"], row["agent"], row["pair_type"], row["pair_id"])
        if key in seen:
            continue
        seen.add(key)

        task, role, pair_type = row["task"], row["agent"], row["pair_type"]
        base_id = row["pair_id"].split("::")[0]
        pair_seed = int(row["seed"])
        s_final = int(row["samples"])

        if task not in pairs_by_task:
            pairs_by_task[task] = get_pairs(task)
        pairs = pairs_by_task[task]
        p = next(
            (pp for pp in pairs
             if pp.metadata.get("base_id") == base_id and pp.pair_type == pair_type),
            None,
        )
        if p is None:
            continue

        agent = build_agent(role, MODEL)
        agent.read_mask = ["z0"]
        prompt_x = agent.prompt_encode({"z0": p.x})
        prompt_xp = agent.prompt_encode({"z0": p.x_prime})

        outputs_x = _fetch_outputs(conn, MODEL, prompt_x, TEMPERATURE, pair_seed, s_final)
        outputs_xp = _fetch_outputs(conn, MODEL, prompt_xp, TEMPERATURE, pair_seed + 1_000_000, s_final)
        all_texts.update(outputs_x)
        all_texts.update(outputs_xp)
        n_records += 1

    conn.close()
    all_texts.discard("")
    texts = sorted(all_texts)
    print(f"Collected {len(texts)} distinct output texts across {n_records} records.", flush=True)

    CHUNK = 64
    for i in range(0, len(texts), CHUNK):
        chunk = texts[i:i + CHUNK]
        embed_batch(chunk)
        print(f"  embedded {min(i + CHUNK, len(texts))}/{len(texts)}", flush=True)

    print("Done warming embedding cache.", flush=True)


if __name__ == "__main__":
    main()
