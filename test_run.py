"""Mini run -- quick end-to-end smoke test.

Runs 3 multi-hop QA paraphrase pairs through the planner agent.  Exercises
the full stack (pair generation -> cache lookup -> embedding -> Wasserstein
-> Lipschitz ratio) without touching Ollama.

The seed offsets used here match those produced by F1_1_role_constants.py
so all samples are guaranteed cache hits after extracting the data archive.

Usage:
    python mini_run.py          # uses cached data, no Ollama needed
    ALLOW_MODEL_CALLS=true python mini_run.py   # makes live model calls instead
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent


def _check_cache() -> None:
    db = PROJECT_ROOT / "cache" / "generation_cache.sqlite3"
    emb = PROJECT_ROOT / "cache" / "embeddings"
    if not db.exists():
        print("ERROR: cache/generation_cache.sqlite3 not found.")
        print("       Extract the data archive first:")
        print("         tar -xzf mas_stochoperator_data.tar.gz")
        print("         ln -sf ~/mas_stochoperator_data/cache cache")
        print("         ln -sf ~/mas_stochoperator_data/logs  logs")
        sys.exit(1)
    if not emb.is_dir():
        print("ERROR: cache/embeddings/ not found. See above.")
        sys.exit(1)


def main() -> None:
    _check_cache()

    from agents.factory import build_single_agent_runner
    from core.lipschitz import aggregate_lipschitz
    from core.model_interface import ModelCallsDisabledError
    from experiments._common import evaluate_pairs, get_pairs, load_sampling_config

    print("=" * 60)
    print("Mini run  --  multi_hop_qa / planner / paraphrase")
    print("=" * 60)

    sampling_cfg = load_sampling_config()["sampling"]
    generate_fn = build_single_agent_runner("multi_hop_qa", "planner")

    # All 24 pairs in the same order as F1_1.  Paraphrase is always
    # pair_type[0] within each group of 4 types per question.
    all_pairs = get_pairs("multi_hop_qa")
    n_types = 4  # paraphrase, entity_swap, ambiguity, random
    selected_questions = 3
    # Original pair indices for qa_01..qa_03 paraphrase: 0, 4, 8
    paraphrase_indices = [i * n_types for i in range(selected_questions)]

    print(f"\nRunning {len(paraphrase_indices)} paraphrase pairs ...\n")

    results = []
    for orig_idx in paraphrase_indices:
        pair = all_pairs[orig_idx]
        base_id = pair.metadata.get("base_id", f"pair_{orig_idx}")
        try:
            r = evaluate_pairs(
                generate_fn=generate_fn,
                pairs=[pair],
                agent_role="planner",
                task="multi_hop_qa",
                temperature=0.7,
                metric_names=["euclidean"],
                sampling_cfg=sampling_cfg,
                seed_base=orig_idx,  # must match F1_1 seed offsets
            )
            results.extend(r)
        except ModelCallsDisabledError as exc:
            print(f"\nCACHE MISS on {base_id} -- model call blocked by safety guard.")
            print(f"  {exc}")
            print()
            print("Options:")
            print("  1. Extract the data archive so all pairs are cached.")
            print("  2. Run with ALLOW_MODEL_CALLS=true and Ollama running.")
            sys.exit(1)

    print()
    print(f"{'pair':<24}  {'d_X':>6}  {'W_hat':>7}  {'r_hat':>7}")
    print("-" * 50)
    for r in results:
        print(f"{r.pair_id:<24}  {r.input_distance:>6.3f}  {r.wasserstein:>7.4f}  {r.r_hat:>7.3f}")

    agg = aggregate_lipschitz(results)
    print("-" * 50)
    print(f"  L_hat (max r_hat): {agg['L_hat']:.3f}")
    print(f"  median r_hat:      {agg['median']:.3f}")
    print()
    print("OK -- stack works end to end.")


if __name__ == "__main__":
    main()
