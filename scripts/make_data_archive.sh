#!/usr/bin/env bash
# Creates mas_stochoperator_data.tar.gz for upload via Git LFS.
#
# The archive contains everything needed to reproduce all report numbers
# without re-running Ollama:
#
#   cache/generation_cache.sqlite3      33,375 cached generations (llama3.1:8b)
#                                       keyed (model, prompt, temperature, seed)
#   cache/embeddings/*.npy              sentence-transformer embedding vectors
#                                       (one per unique output text)
#   logs/F{0,1}_*.csv                   experiment output CSVs (F0.1-F0.3,
#                                       F1.1-F1.4)
#   logs/noise_floor_by_samples.csv     W_0 stability across S
#   logs/noise_floor_dstar.csv          d* breakdown by pair type
#   logs/evaluation/tables/*.csv        derived tables (evaluate_results.py,
#                                       noise_floor_baseline.py,
#                                       compare_wasserstein_estimators.py)
#   logs/evaluation/figures/*.png       plots
#
# Usage:
#   cd <repo-root>
#   bash scripts/make_data_archive.sh
#
# The data lives outside the repo to avoid OneDrive/cloud-sync corruption of
# the SQLite file. Adjust DATA_ROOT if your path differs.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_ROOT="${MAS_DATA_ROOT:-$HOME/mas_stochoperator_data}"
OUTPUT="$REPO_ROOT/mas_stochoperator_data.tar.gz"

echo "Archiving data from: $DATA_ROOT"
echo "Output:              $OUTPUT"
echo ""

tar -czf "$OUTPUT" \
    -C "$DATA_ROOT" \
    "cache/generation_cache.sqlite3" \
    "cache/embeddings" \
    "logs/F0_1_lipschitz_existence_boundedness.csv" \
    "logs/F0_1_lipschitz_existence_growth.csv" \
    "logs/F0_2_termination.csv" \
    "logs/F0_3_metric_tractability.csv" \
    "logs/F0_3_metric_tractability_stability.csv" \
    "logs/F1_1_role_constants.csv" \
    "logs/F1_1_role_constants_summary.csv" \
    "logs/F1_2_temperature.csv" \
    "logs/F1_2_temperature_curves.csv" \
    "logs/F1_3_submultiplicativity.csv" \
    "logs/F1_4_read_mask.csv" \
    "logs/noise_floor_by_samples.csv" \
    "logs/noise_floor_dstar.csv" \
    "logs/evaluation"

echo ""
echo "Done. Archive size: $(du -sh "$OUTPUT" | cut -f1)"
echo ""
echo "Top-level contents:"
tar -tzf "$OUTPUT" | awk -F/ 'NF<=3' | sort -u
