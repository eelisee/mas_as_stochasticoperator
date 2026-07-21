"""Plots: ratio distributions and temperature curves.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def plot_ratio_distribution(df: pd.DataFrame, out_path: Path, group_col: str = "agent") -> None:
    """Histogram of r_hat per group (e.g. agent role)."""
    fig, ax = plt.subplots(figsize=(8, 5))
    for name, group in df.groupby(group_col):
        finite = group["ratio"][group["ratio"].apply(lambda v: v == v and abs(v) != float("inf"))]
        if len(finite):
            ax.hist(finite, bins=15, alpha=0.5, label=str(name))
    ax.set_xlabel("r_hat")
    ax.set_ylabel("count")
    ax.set_title("Empirical Lipschitz ratio distribution")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_temperature_curve(curve_df: pd.DataFrame, out_path: Path) -> None:
    """L_hat_k(tau) curves per (task, agent)."""
    tau_cols = [c for c in curve_df.columns if c.startswith("L_hat(tau=")]
    taus = [float(c.split("=")[1].rstrip(")")) for c in tau_cols]

    fig, ax = plt.subplots(figsize=(8, 5))
    for _, row in curve_df.iterrows():
        ys = [row[c] for c in tau_cols]
        label = f"{row['task']}/{row['agent']}"
        order = sorted(range(len(taus)), key=lambda i: taus[i])
        ax.plot([taus[i] for i in order], [ys[i] for i in order], marker="o", label=label)

    ax.set_xlabel("temperature (tau)")
    ax.set_ylabel("L_hat_k(tau)")
    ax.set_title("Lipschitz constant vs. temperature")
    ax.legend(fontsize="small")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
