"""Export all input pairs used in the experiments to a CSV file.

Reconstructs the (x, x') pairs for every task via the same pair-generation
functions used during the runs, then computes the euclidean input distance
d_X(x, x') = ||e(x) - e(x')||_2 (the metric used throughout F1.1–F1.4).

Output: pair_generation/all_pairs.csv
Columns:
    task           – summarisation | multi_hop_qa | code_generation
    pair_id        – <base_id>::<pair_type>  (matches F1_1_role_constants.csv)
    pair_type      – transformation applied to x
    input_distance – d_X(x, x') under the euclidean sentence-embedding metric
    x              – base input
    x_prime        – transformed / perturbed input

Usage:
    python -m pair_generation.export_pairs_csv
"""

from __future__ import annotations

import csv
from pathlib import Path

from core.metrics import compute_input_distance
from experiments._common import get_pairs

TASKS = ["summarisation", "multi_hop_qa", "code_generation"]
METRIC = "euclidean"

OUTPUT_PATH = Path(__file__).resolve().parent / "all_pairs.csv"


def main() -> None:
    rows: list[dict] = []

    for task in TASKS:
        pairs = get_pairs(task)
        print(f"{task}: {len(pairs)} pairs")

        for idx, pair in enumerate(pairs):
            base_id = pair.metadata.get("base_id", idx)
            pair_id = f"{base_id}::{pair.pair_type}"
            d = compute_input_distance(pair.x, pair.x_prime, METRIC)
            rows.append(
                {
                    "task": task,
                    "pair_id": pair_id,
                    "pair_type": pair.pair_type,
                    "input_distance": d,
                    "x": pair.x,
                    "x_prime": pair.x_prime,
                }
            )

    with open(OUTPUT_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["task", "pair_id", "pair_type", "input_distance", "x", "x_prime"],
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nWrote {len(rows)} rows -> {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
