"""Reconstruct a standalone, downloadable dataset from the cached LLM generations.

Every experiment (F0.1-F1.4) that samples T_k(x) writes its raw outputs into
cache/generation_cache.sqlite3, keyed only by a hash of
(model, prompt, temperature, seed) -- the prompt text and its (task, agent,
pair) identity are never stored alongside the output. This script recovers
that identity the same way scripts/noise_floor_baseline.py and
scratch/matched_floor_check.py already do for their own checks: it replays
the per-pair experiment manifests under logs/ (which record task, agent,
pair_type, pair_id, temperature, samples, seed), rebuilds the exact prompt
for each (pair, side) via get_pairs() + agent.prompt_encode(), recomputes the
cache keys for seed_base..seed_base+S-1 (x) and seed_base+1_000_000..+S-1
(x'), and looks up the resulting rows. No model calls are made -- everything
is read from the local cache (ALLOW_MODEL_CALLS stays False).

Only manifests that log per-record (task, agent, pair_type, pair_id,
temperature, samples, seed) can be replayed this way; F0.1/F0.2/F1.3/F1.4
only log aggregated statistics and are not covered.

Outputs (tracked in git, not scratch/):
  dataset/generations.csv   one row per individual LLM generation
  dataset/pairs.csv         one row per (task, pair_type, base_id): x, x'
  console summary with the cache match rate

Usage (no model calls required):
  PYTHONPATH=. python3 scripts/build_generation_dataset.py
"""
from __future__ import annotations

import os

# Must be set before "ot" (POT) or sentence-transformers/transformers is
# imported anywhere -- see scratch/matched_floor_check.py for why.
os.environ.setdefault("POT_BACKEND_DISABLE_TENSORFLOW", "1")
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")
os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import sqlite3
import urllib.parse
from pathlib import Path

import pandas as pd

from config import ALLOW_MODEL_CALLS
from core.model_interface import _cache_key

assert not ALLOW_MODEL_CALLS, "ALLOW_MODEL_CALLS must stay False for this read-only build"

PROJECT_ROOT = Path(__file__).resolve().parent.parent
LOGS_DIR = PROJECT_ROOT / "logs"
DB_PATH = PROJECT_ROOT / "cache" / "generation_cache.sqlite3"
DATASET_DIR = PROJECT_ROOT / "dataset"

MODEL = "llama3.1:8b"

# Manifests that log per-record (task, agent, pair_type, pair_id, temperature,
# samples, seed) and can therefore be replayed into cache keys.
SOURCE_MANIFESTS = [
    "F0_3_metric_tractability.csv",
    "F1_1_role_constants.csv",
    "F1_2_temperature.csv",
    "smoke_test.csv",
]

SEED_OFFSET_X_PRIME = 1_000_000


def _ro_connection() -> sqlite3.Connection:
    quoted = urllib.parse.quote(str(DB_PATH))
    return sqlite3.connect(f"file:{quoted}?mode=ro", uri=True)


def _load_manifest_groups() -> pd.DataFrame:
    """Concatenate the replayable manifests and collapse to one row per
    distinct (task, agent, pair_type, pair_id, temperature, seed), keeping
    the largest logged `samples` (later/bigger runs extend the same seed
    sequence rather than replacing it) and the set of manifests it appeared in.
    """
    frames = []
    for name in SOURCE_MANIFESTS:
        path = LOGS_DIR / name
        if not path.exists():
            continue
        df = pd.read_csv(path)
        df["source_experiment"] = name.removesuffix(".csv")
        frames.append(df)

    all_df = pd.concat(frames, ignore_index=True)
    key_cols = ["task", "agent", "pair_type", "pair_id", "temperature", "seed"]

    grouped = (
        all_df.groupby(key_cols)
        .agg(
            samples=("samples", "max"),
            source_experiments=("source_experiment", lambda s: ",".join(sorted(set(s)))),
        )
        .reset_index()
    )
    return grouped


def main() -> None:
    if not DB_PATH.exists():
        raise SystemExit(f"Missing generation cache, expected at: {DB_PATH}")

    from agents.factory import build_agent
    from experiments._common import get_pairs

    DATASET_DIR.mkdir(exist_ok=True)

    groups = _load_manifest_groups()
    print(f"Replaying {len(groups)} distinct (task, agent, pair_type, pair_id, temperature, seed) records "
          f"from {len(SOURCE_MANIFESTS)} manifests.")

    conn = _ro_connection()
    pairs_by_task: dict[str, list] = {}
    pairs_seen: dict[tuple, dict] = {}

    generation_rows: list[dict] = []
    n_no_pair = 0
    n_lookups = 0
    n_hits = 0

    for _, row in groups.iterrows():
        task, role, pair_type = row["task"], row["agent"], row["pair_type"]
        pair_id = row["pair_id"]
        base_id = pair_id.split("::")[0]
        temperature = float(row["temperature"])
        seed_base = int(row["seed"])
        n_samples = int(row["samples"])
        source_experiments = row["source_experiments"]

        if task not in pairs_by_task:
            pairs_by_task[task] = get_pairs(task)
        pairs = pairs_by_task[task]
        p = next(
            (pp for pp in pairs
             if pp.metadata.get("base_id") == base_id and pp.pair_type == pair_type),
            None,
        )
        if p is None:
            n_no_pair += 1
            continue

        pair_key = (task, pair_type, base_id)
        if pair_key not in pairs_seen:
            pairs_seen[pair_key] = dict(
                task=task, pair_type=pair_type, base_id=base_id,
                x=p.x, x_prime=p.x_prime,
            )

        agent = build_agent(role, MODEL)
        agent.read_mask = ["z0"]
        prompt_x = agent.prompt_encode({"z0": p.x})
        prompt_xp = agent.prompt_encode({"z0": p.x_prime})

        for side, prompt, seed_start in (
            ("x", prompt_x, seed_base),
            ("x_prime", prompt_xp, seed_base + SEED_OFFSET_X_PRIME),
        ):
            for i in range(n_samples):
                n_lookups += 1
                seed = seed_start + i
                key = _cache_key(MODEL, prompt, temperature, seed)
                db_row = conn.execute(
                    "SELECT output, created_at FROM generations WHERE cache_key = ?", (key,)
                ).fetchone()
                if db_row is None:
                    continue
                n_hits += 1
                output, created_at = db_row
                generation_rows.append(dict(
                    task=task,
                    agent_role=role,
                    pair_type=pair_type,
                    pair_id=pair_id,
                    base_id=base_id,
                    side=side,
                    sample_index=i,
                    seed=seed,
                    temperature=temperature,
                    model=MODEL,
                    output=output.strip(),
                    created_at=created_at,
                    source_experiments=source_experiments,
                ))

    conn.close()

    generations = pd.DataFrame(generation_rows)
    generations.to_csv(DATASET_DIR / "generations.csv", index=False)

    pairs = pd.DataFrame(pairs_seen.values())
    pairs.to_csv(DATASET_DIR / "pairs.csv", index=False)

    print(f"\nSkipped {n_no_pair} manifest records with no matching pair in get_pairs().")
    print(f"Cache lookups: {n_lookups}   hits: {n_hits}   rate: {n_hits / n_lookups:.1%}")
    print(
        f"Distinct output texts: {generations['output'].nunique()} out of {len(generations)} rows -- "
        "the 'x' side of every pair_type sharing a base_id is the same underlying generation "
        "(pair_type only varies x_prime), so it legitimately recurs across pair_id rows."
    )
    print(f"\nWrote {len(generations)} generation rows -> {DATASET_DIR / 'generations.csv'}")
    print(f"Wrote {len(pairs)} distinct pairs -> {DATASET_DIR / 'pairs.csv'}")


if __name__ == "__main__":
    main()
