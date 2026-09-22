# Generation dataset

A standalone, downloadable dataset of the raw LLM outputs sampled by this
project's Lipschitz experiments (F0.1-F1.4), reconstructed from
`cache/generation_cache.sqlite3`. Built by
[scripts/build_generation_dataset.py](../scripts/build_generation_dataset.py); regenerate with:

```
PYTHONPATH=. python3 scripts/build_generation_dataset.py
```

No model calls are made — everything is read from the local generation
cache and the experiment logs under `logs/`.

## Files

### `generations.csv`

One row per individual LLM generation (long format):

| column | meaning |
|---|---|
| `task` | `summarisation`, `multi_hop_qa`, or `code_generation` |
| `agent_role` | the pipeline role that produced this output (e.g. `generator`, `coder`) |
| `pair_type` | the perturbation regime applied to produce `x_prime` (e.g. `paraphrase`, `minimal_edit`) |
| `pair_id` | `{base_id}::{pair_type}` |
| `base_id` | the underlying input pair's id, shared across all its `pair_type` variants |
| `side` | `x` (original input) or `x_prime` (perturbed input) |
| `sample_index` | Monte Carlo draw index within this (pair, side)'s sample set |
| `seed` | the exact seed passed to the model for this draw |
| `temperature` | sampling temperature |
| `model` | Ollama model tag (`llama3.1:8b` throughout) |
| `output` | the full generated text |
| `created_at` | Unix timestamp the row was first cached |
| `source_experiments` | which experiment manifest(s) under `logs/` referenced this (pair, temperature, seed) record |

**Note on `x`-side duplicates:** a pair's `x` (unperturbed input) is shared
across every `pair_type` built from the same `base_id` — only `x_prime`
changes per pair_type. So the same `x`-side generation legitimately recurs
under several `pair_id` rows (same task/agent/base_id/temperature/seed, one
row per pair_type it was compared against). This is expected, not a
duplication bug — see the match-rate summary the build script prints for the
distinct-text count.

### `pairs.csv`

One row per `(task, pair_type, base_id)`: the full `x` and `x_prime` input
texts, so `generations.csv` can be read on its own without re-deriving
inputs from `pair_generation/`.

## Provenance and coverage

Generations are recovered by replaying the experiment manifests that log
per-record `(task, agent, pair_type, pair_id, temperature, samples, seed)` —
`F0_3_metric_tractability.csv`, `F1_1_role_constants.csv`,
`F1_2_temperature.csv`, `smoke_test.csv` — rebuilding each prompt via
`get_pairs()` + the agent's `prompt_encode`, recomputing the cache key for
every seed in `[seed, seed+samples)` (x) and `[seed+1_000_000,
seed+1_000_000+samples)` (x'), and looking each one up directly. This is the
same reconstruction approach used by `scripts/noise_floor_baseline.py` and
`scratch/matched_floor_check.py`.

This does **not** cover the entire cache: `F0_1_lipschitz_existence_growth`
(iterated-transform trajectories), `F0_2_termination`,
`F1_3_submultiplicativity` (full pipeline runs), and `F1_4_read_mask` only
log aggregated statistics, not the per-record identity needed to
reconstruct their prompts, so the generations they produced are not
represented here even though they occupy rows in
`cache/generation_cache.sqlite3`. The build script prints the resulting
cache-lookup hit rate on each run.
