"""Noise floor and critical distance analysis for the cached F1.1 generations.

Quantifies the intrinsic Monte Carlo noise floor W_0 present in every
empirical Wasserstein estimate even when both sample sets are drawn from the
same input x.  This bounds the critical distance

    d* := W_0

below which no agent can be measured as contractive (r_hat >= 1) regardless
of its true behaviour — pure sampling noise guarantees r_hat >= W_0 / d_X >= 1
whenever d_X < W_0.

Method: split-half resampling.  The S cached generations for each input x are
split deterministically into two halves; W between the two halves of the *same*
distribution estimates the noise floor at sample size S/2 without any new model
calls.

Outputs:
  logs/evaluation/tables/noise_floor_corrected_ratios.csv  per-(pair,agent) record
  logs/evaluation/tables/noise_floor_summary.csv           by (task, pair_type)
  logs/noise_floor_by_samples.csv                          W_0 stability across S
  logs/noise_floor_dstar.csv                               d* breakdown by pair_type
  logs/evaluation/figures/noise_floor_correction_bar.png
  logs/evaluation/figures/noise_floor_dstar_scatter.png

Usage (no model calls required):
  PYTHONPATH=. python scripts/noise_floor_baseline.py
"""
from __future__ import annotations

import argparse
import sqlite3
import urllib.parse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 9,
    "axes.titlesize": 9,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "legend.framealpha": 0.9,
    "lines.linewidth": 1.2,
    "patch.linewidth": 0.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
})
_TC  = {"summarisation": "#0571b0", "code_generation": "#ca0020", "multi_hop_qa": "#4dac26"}
_REF = dict(color="#666666", ls="--", lw=0.8)

from core.embeddings import embed_batch
from core.logging_utils import LOGS_DIR
from core.model_interface import _cache_key
from core.wasserstein import compute_wasserstein

PROJECT_ROOT = Path(__file__).resolve().parent.parent
F1_1_CSV = PROJECT_ROOT / "logs" / "F1_1_role_constants.csv"
DB_PATH = PROJECT_ROOT / "cache" / "generation_cache.sqlite3"
TABLES = PROJECT_ROOT / "logs" / "evaluation" / "tables"
FIGURES = PROJECT_ROOT / "logs" / "evaluation" / "figures"
TABLES.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)

# The "/no_think\n" prefix was added to PROMPT_TEMPLATEs after the canonical
# F1.1 run; strip it so reconstructed cache keys match the stored entries.
_NO_THINK_PREFIX = "/no_think\n"


def _strip_no_think(prompt: str) -> str:
    return prompt[len(_NO_THINK_PREFIX):] if prompt.startswith(_NO_THINK_PREFIX) else prompt


def _ro_connection() -> sqlite3.Connection:
    quoted = urllib.parse.quote(str(DB_PATH))
    return sqlite3.connect(f"file:{quoted}?mode=ro", uri=True)


def _fetch_outputs(
    conn: sqlite3.Connection, model: str, prompt: str,
    temperature: float, seed_base: int, n: int,
) -> list[str]:
    outputs = []
    for i in range(n):
        key = _cache_key(model, prompt, temperature, seed_base + i)
        row = conn.execute(
            "SELECT output FROM generations WHERE cache_key = ?", (key,)
        ).fetchone()
        if row is not None:
            outputs.append(row[0].strip())
    return outputs


def _split_half_wasserstein(outputs: list[str]) -> float | None:
    """Wasserstein between two deterministic halves of the same sample set."""
    n = len(outputs)
    if n < 4:
        return None
    half = n // 2
    Ea = embed_batch(outputs[:half])
    Eb = embed_batch(outputs[half: half * 2])
    return float(compute_wasserstein(Ea, Eb, method="exact"))


def _plot_correction_bar(out: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), constrained_layout=True)
    for ax, task in zip(axes, ["summarisation", "multi_hop_qa", "code_generation"]):
        g = out[out.task == task]
        ptypes = sorted(g.pair_type.unique())
        x = np.arange(len(ptypes))
        means_orig = [g[g.pair_type == pt].ratio.mean() for pt in ptypes]
        means_corr = [
            g[g.pair_type == pt].ratio_corrected.replace([np.inf], np.nan).mean()
            for pt in ptypes
        ]
        w = 0.35
        ax.bar(x - w / 2, means_orig, width=w, label=r"original $\hat{r}$",
               color="#0571b0", alpha=0.85)
        ax.bar(x + w / 2, means_corr, width=w, label=r"noise-corrected $\hat{r}$",
               color="#ca0020", alpha=0.85)
        ax.axhline(1.0, **_REF)
        ax.set_xticks(x)
        ax.set_xticklabels(ptypes, rotation=35, ha="right", fontsize=7)
        ax.set_title(task.replace("_", " "), fontsize=9)
        ax.legend(fontsize=7, loc="upper right")
    axes[0].set_ylabel(r"mean ratio $\hat{r}$")
    fig.suptitle(
        r"F0.4 – original vs.\ noise-corrected $\hat{r}$ by pair type", fontsize=10)
    fig.savefig(FIGURES / "noise_floor_correction_bar.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_dstar_scatter(out: pd.DataFrame) -> None:
    below = out[out.below_d_star]
    above = out[~out.below_d_star]
    mean_dstar = float(out.d_star.mean())

    fig, ax = plt.subplots(figsize=(7.5, 4.5), constrained_layout=True)
    ax.scatter(above.input_distance, above.ratio, s=16, alpha=0.6,
               color="#4dac26", zorder=3, label=r"$d_X \geq d^*$ (reliable)")
    ax.scatter(below.input_distance, below.ratio, s=16, alpha=0.4,
               color="#ca0020", zorder=2, label=r"$d_X < d^*$ (noise-dominated)")
    ax.axvline(mean_dstar, color="#333333", lw=1.2, ls="--",
               label=rf"mean $d^* = {mean_dstar:.3f}$")
    ax.axhline(1.0, **_REF)
    ax.set_xscale("log")
    ax.set_xlabel(r"input distance $d_X$")
    ax.set_ylabel(r"ratio $\hat{r}$")
    ax.set_title(
        r"F0.4 – empirical $\hat{r}$ vs.\ $d_X$ relative to critical distance $d^*$")
    ax.legend(fontsize=8, loc="upper right", framealpha=0.9)
    fig.savefig(FIGURES / "noise_floor_dstar_scatter.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Noise floor and critical distance analysis")
    parser.add_argument("--model", default="llama3.1:8b")
    parser.add_argument("--temperature", type=float, default=0.7)
    args = parser.parse_args()

    model = args.model
    temperature = args.temperature

    from agents.factory import build_agent
    from experiments._common import get_pairs

    df = pd.read_csv(F1_1_CSV)
    conn = _ro_connection()

    rows = []
    seen: set[tuple] = set()
    for _, row in df.iterrows():
        key = (row["task"], row["agent"], row["pair_type"], row["pair_id"])
        if key in seen:
            continue
        seen.add(key)

        task, role, pair_type = row["task"], row["agent"], row["pair_type"]
        base_id = row["pair_id"].split("::")[0]
        pair_seed = int(row["seed"])
        s_final = int(row["samples"])

        pairs = get_pairs(task)
        p = next(
            (pp for pp in pairs
             if pp.metadata.get("base_id") == base_id and pp.pair_type == pair_type),
            None,
        )
        if p is None:
            continue

        agent = build_agent(role, model)
        agent.read_mask = ["z0"]
        prompt_x = _strip_no_think(agent.prompt_encode({"z0": p.x}))
        prompt_xp = _strip_no_think(agent.prompt_encode({"z0": p.x_prime}))

        outputs_x = _fetch_outputs(conn, model, prompt_x, temperature, pair_seed, s_final)
        outputs_xp = _fetch_outputs(conn, model, prompt_xp, temperature, pair_seed + 1_000_000, s_final)

        w0_x = _split_half_wasserstein(outputs_x)
        w0_xp = _split_half_wasserstein(outputs_xp)
        if w0_x is None and w0_xp is None:
            continue
        w0 = float(np.mean([v for v in (w0_x, w0_xp) if v is not None]))

        w = float(row["wasserstein"])
        d_x = float(row["input_distance"])
        ratio = float(row["ratio"])
        w_signal = max(w - w0, 0.0)
        ratio_corr = (w_signal / d_x) if d_x > 1e-6 else float("inf")
        noise_fraction = min(w0 / w, 1.0) if w > 0 else float("nan")
        d_star = w0
        below_d_star = d_x < d_star

        rows.append(dict(
            task=task, agent=role, pair_type=pair_type, pair_id=row["pair_id"],
            samples=s_final, input_distance=d_x,
            wasserstein=w, noise_floor_w0=w0, wasserstein_signal=w_signal,
            ratio=ratio, ratio_corrected=ratio_corr,
            noise_fraction=noise_fraction, d_star=d_star, below_d_star=below_d_star,
        ))

    conn.close()
    out = pd.DataFrame(rows)
    print(f"Computed noise floor for {len(out)} (pair, agent) records.")

    # --- Per-record canonical table ---
    out.to_csv(TABLES / "noise_floor_corrected_ratios.csv", index=False)

    # --- Aggregations ---
    by_samples = (
        out.groupby("samples")["noise_floor_w0"]
        .agg(n="count", mean="mean", std="std")
        .reset_index()
    )
    by_samples.to_csv(LOGS_DIR / "noise_floor_by_samples.csv", index=False)

    summary = (
        out.groupby(["task", "pair_type"])
        .agg(
            n=("ratio", "size"),
            mean_dX=("input_distance", "mean"),
            mean_w0=("noise_floor_w0", "mean"),
            mean_dstar=("d_star", "mean"),
            mean_ratio=("ratio", "mean"),
            mean_ratio_corrected=("ratio_corrected", lambda s: s.replace([np.inf], np.nan).mean()),
            mean_noise_fraction=("noise_fraction", "mean"),
        )
        .reset_index()
        .sort_values(["task", "mean_dX"])
    )
    summary.to_csv(TABLES / "noise_floor_summary.csv", index=False)

    dstar = (
        out.groupby("pair_type")
        .agg(
            n_below=("below_d_star", "sum"),
            n_total=("below_d_star", "count"),
            mean_dX=("input_distance", "mean"),
            mean_dstar=("d_star", "mean"),
        )
        .reset_index()
        .assign(pct_below=lambda x: 100 * x.n_below / x.n_total)
        .sort_values("mean_dX")
    )
    dstar.to_csv(LOGS_DIR / "noise_floor_dstar.csv", index=False)

    # --- Console output ---
    n_below = int(out.below_d_star.sum())
    n_total = len(out)
    mean_w0 = out.noise_floor_w0.mean()
    mean_dstar = out.d_star.mean()
    print(f"\n=== W_0 (noise floor) ===")
    print(f"  mean={mean_w0:.4f}  min={out.noise_floor_w0.min():.4f}  "
          f"max={out.noise_floor_w0.max():.4f}")
    print(f"\n=== Critical distance d* = W_0 ===")
    print(f"  mean d*={mean_dstar:.4f}")
    print(f"  Records with d_X < d*: {n_below}/{n_total} ({100*n_below/n_total:.1f}%)")
    print(f"\n=== W_0 by sample size S ===")
    print(by_samples.to_string(index=False))
    print(f"\n=== d* breakdown by pair_type ===")
    print(dstar.to_string(index=False))
    print(f"\n=== Summary by (task, pair_type) ===")
    print(summary.to_string(index=False))

    # --- Figures ---
    _plot_correction_bar(out)
    _plot_dstar_scatter(out)

    print(f"\nWrote tables to {TABLES} and {LOGS_DIR}")
    print(f"Wrote figures to {FIGURES}")


if __name__ == "__main__":
    main()
