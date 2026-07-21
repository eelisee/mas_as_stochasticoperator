"""Sub-analysis: decompose the empirical Lipschitz ratio r_hat = W / d_X into
its two components (input distance d_X, output Wasserstein distance W) and
test whether the "denominator effect" (small d_X inflates r_hat regardless
of genuine output sensitivity) explains the pair-type ranking of L_hat.

Also computes the input distance (embedding-only, no LLM calls) for the new
multi_hop_qa "same_answer_rephrase" pairs (pair_generation/qa_pairs.py) and
contrasts them against entity_swap, to check whether the two pair types are
comparable in d_X (a prerequisite for isolating an "answer-preserving vs.
answer-changing" effect from the d_X scaling effect alone).

Usage: PYTHONPATH=. .venv/bin/python scripts/analyze_distance_ratio.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from core.metrics import compute_input_distance
from pair_generation.qa_pairs import generate_pairs as qa_generate_pairs

PROJECT_ROOT = Path(__file__).resolve().parent.parent
F1_1_CSV = PROJECT_ROOT / "logs" / "F1_1_role_constants.csv"
TABLES = PROJECT_ROOT / "logs" / "evaluation" / "tables"
FIGURES = PROJECT_ROOT / "logs" / "evaluation" / "figures"
TABLES.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)


def main() -> None:
    df = pd.read_csv(F1_1_CSV)
    degenerate = df[df.input_distance <= 1e-6]
    print(f"Dropping {len(degenerate)} degenerate (d_X=0) rows (no-op transform, "
          f"ratio=inf): {degenerate[['task','pair_type','pair_id']].to_dict('records')}")
    clean = df[df.input_distance > 1e-6].copy()

    # 1. Per (task, pair_type) summary: d_X, W, ratio side by side
    agg = (
        clean.groupby(["task", "pair_type"])
        .agg(
            n=("ratio", "size"),
            mean_dX=("input_distance", "mean"),
            mean_W=("wasserstein", "mean"),
            mean_ratio=("ratio", "mean"),
            median_ratio=("ratio", "median"),
        )
        .reset_index()
        .sort_values(["task", "mean_dX"])
    )
    agg.to_csv(TABLES / "distance_ratio_summary.csv", index=False)
    print("\n=== Per (task, pair_type): d_X, W, ratio ===")
    print(agg.to_string(index=False))

    # 2. Correlations: d_X vs W, and d_X vs ratio
    print("\n=== Correlations (pooled across all tasks, degenerate rows dropped) ===")
    r_p, p_p = pearsonr(clean.input_distance, clean.wasserstein)
    r_s, p_s = spearmanr(clean.input_distance, clean.wasserstein)
    print(f"d_X vs W:     pearson r={r_p:+.3f} (p={p_p:.2e})   spearman rho={r_s:+.3f} (p={p_s:.2e})")
    r_p, p_p = pearsonr(clean.input_distance, clean.ratio)
    r_s, p_s = spearmanr(clean.input_distance, clean.ratio)
    print(f"d_X vs ratio: pearson r={r_p:+.3f} (p={p_p:.2e})   spearman rho={r_s:+.3f} (p={p_s:.2e})")

    corr_rows = []
    for task, g in clean.groupby("task"):
        r_p, p_p = pearsonr(g.input_distance, g.wasserstein)
        r_s, p_s = spearmanr(g.input_distance, g.wasserstein)
        r_p2, p_p2 = pearsonr(g.input_distance, g.ratio)
        r_s2, p_s2 = spearmanr(g.input_distance, g.ratio)
        corr_rows.append(dict(task=task, n=len(g),
                               pearson_dX_W=r_p, spearman_dX_W=r_s,
                               pearson_dX_ratio=r_p2, spearman_dX_ratio=r_s2))
    corr_df = pd.DataFrame(corr_rows)
    corr_df.to_csv(TABLES / "distance_ratio_correlations.csv", index=False)
    print("\n=== Per-task correlations ===")
    print(corr_df.to_string(index=False))

    # 3. Worked example: entity_swap qa_02 (answer-changing) vs qa_06
    print("\n=== Worked example: multi_hop_qa entity_swap, answer-changing vs. "
          "answer-preserving (qualitative) ===")
    qa = clean[(clean.task == "multi_hop_qa") & (clean.pair_type == "entity_swap")]
    print(qa[["agent", "pair_id", "input_distance", "wasserstein", "ratio"]]
          .sort_values("pair_id").to_string(index=False))
    print(
        "qa_02 (2018->2019 World Cup) changes the answer entity entirely "
        "(no such tournament exists) and has the SMALLEST d_X in this group "
        "yet the HIGHEST ratio. qa_06 (Cairo->Alexandria, both on/near the "
        "Nile) very plausibly preserves the answer and has a LARGER d_X "
        "with a LOWER ratio than qa_01/qa_02/qa_05 -- consistent with the "
        "hypothesis, but confounded with d_X itself (see below)."
    )

    # 4. New same_answer_rephrase pairs: d_X only
    print("\n=== same_answer_rephrase (new pairs): d_X (euclidean, MiniLM) ===")
    sa_rows = []
    for p in qa_generate_pairs(["same_answer_rephrase"]):
        d = compute_input_distance(p.x, p.x_prime, "euclidean")
        sa_rows.append(dict(base_id=p.metadata["base_id"], x=p.x, x_prime=p.x_prime, input_distance=d))
        print(f"{d:.4f}  {p.metadata['base_id']}: '{p.x}' -> '{p.x_prime}'")
    sa_df = pd.DataFrame(sa_rows)
    sa_df.to_csv(TABLES / "same_answer_rephrase_distances.csv", index=False)

    es_qa = clean[(clean.task == "multi_hop_qa") & (clean.pair_type == "entity_swap")]
    print(
        f"\nentity_swap d_X range in existing data: "
        f"[{es_qa.input_distance.min():.3f}, {es_qa.input_distance.max():.3f}], "
        f"mean={es_qa.input_distance.mean():.3f}"
    )
    print(
        f"same_answer_rephrase d_X range (new): "
        f"[{sa_df.input_distance.min():.3f}, {sa_df.input_distance.max():.3f}], "
        f"mean={sa_df.input_distance.mean():.3f}"
    )

    # 5. Figure: d_X vs ratio (log-log), colored by pair_type, one panel per task
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
    tasks = ["summarisation", "multi_hop_qa", "code_generation"]
    for ax, task in zip(axes, tasks):
        g = clean[clean.task == task]
        for ptype in g.pair_type.unique():
            sub = g[g.pair_type == ptype]
            ax.scatter(sub.input_distance, sub.ratio, label=ptype, s=22, alpha=0.7)
        ax.axhline(1.0, color="k", lw=0.8, ls="--", alpha=0.5)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("input distance $d_X$")
        ax.set_title(task)
        ax.legend(fontsize=7)
    axes[0].set_ylabel(r"ratio $\hat{r} = W / d_X$")
    fig.suptitle(r"Empirical ratio vs. input distance: the denominator effect ($\hat{r} \to 0$ as $d_X \to \infty$, "
                 r"$\hat{r} \to \infty$ as $d_X \to 0$)", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIGURES / "distance_ratio_denominator_effect.png", dpi=150)
    plt.close(fig)

    # 6. Figure: d_X vs W is output distance itself flat or scaling?
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
    for ax, task in zip(axes, tasks):
        g = clean[clean.task == task]
        for ptype in g.pair_type.unique():
            sub = g[g.pair_type == ptype]
            ax.scatter(sub.input_distance, sub.wasserstein, label=ptype, s=22, alpha=0.7)
        lim = max(g.input_distance.max(), g.wasserstein.max()) * 1.1
        ax.plot([0, lim], [0, lim], "k--", lw=0.8, alpha=0.4, label="W = d_X")
        ax.set_xlabel("input distance $d_X$")
        ax.set_title(task)
        ax.legend(fontsize=7)
    axes[0].set_ylabel(r"output Wasserstein distance $W$")
    fig.suptitle("Output distance scales with input distance (sub-linearly) -- "
                 "the numerator is NOT flat, but grows less than proportionally", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIGURES / "distance_vs_wasserstein.png", dpi=150)
    plt.close(fig)

    print(f"\nSaved tables to {TABLES} and figures to {FIGURES}")


if __name__ == "__main__":
    main()
