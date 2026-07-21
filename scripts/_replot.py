#!/usr/bin/env python3
"""Regenerate all 16 evaluation figures from cached CSVs.

No model inference, no SQLite needed — reads from logs/ and
logs/evaluation/tables/ only.  Run after any edit to the style
constants below to refresh every figure at once.

Usage:
    cd <repo-root>
    python scripts/_replot.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

PROJECT_ROOT = Path(__file__).resolve().parent.parent
LOGS   = PROJECT_ROOT / "logs"
TABLES = LOGS / "evaluation" / "tables"
FIGS   = LOGS / "evaluation" / "figures"
FIGS.mkdir(parents=True, exist_ok=True)

# ── Publication style ──────────────────────────────────────────────────────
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
    "lines.markersize": 4,
    "patch.linewidth": 0.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

# Task color palette (ColorBrewer RdBu, consistent across all figures)
TC = {
    "summarisation":   "#0571b0",   # blue
    "code_generation": "#ca0020",   # red
    "multi_hop_qa":    "#4dac26",   # green
}
# Sequential colormaps for per-pair line coloring within one task subplot
TC_CMAP = {
    "summarisation":   plt.cm.Blues,
    "code_generation": plt.cm.Reds,
    "multi_hop_qa":    plt.cm.Greens,
}
# Embedding model palette (consistent with TC)
EC = {
    "MiniLM-L6 (384d)":     "#0571b0",
    "mpnet-base-v2 (768d)": "#4dac26",
    "TF-IDF+SVD-128":       "#ca0020",
}
EC_COLS = ["ratio_miniLM", "ratio_mpnet", "ratio_tfidf"]

C_LHAT   = "#ca0020"   # for L_hat (max) bars
C_MEDIAN = "#0571b0"   # for median bars
C_ORIG   = "#0571b0"   # original ratio bars
C_CORR   = "#ca0020"   # noise-corrected ratio bars
REF_KW   = dict(color="#666666", ls="--", lw=0.8)   # L=1 reference line
DPI      = 150


def _save(fig: plt.Figure, name: str) -> None:
    p = FIGS / name
    fig.savefig(p, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  {name}")


# ── F0.1 – adversarial growth curves ──────────────────────────────────────
def plot_F0_1() -> None:
    growth = pd.read_csv(LOGS / "F0_1_lipschitz_existence_growth.csv")
    combos = sorted(set(zip(growth["task"], growth["agent"])))
    ncols = 3
    nrows = (len(combos) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 2.8 * nrows),
                             constrained_layout=True, squeeze=False)
    for ax, (task, agent) in zip(axes.flat, combos):
        g = growth[(growth["task"] == task) & (growth["agent"] == agent)]
        cmap = TC_CMAP[task]
        pairs = g["pair_id"].unique()
        colors = [cmap(0.35 + 0.55 * i / max(len(pairs) - 1, 1)) for i in range(len(pairs))]
        for (pid, gp), col in zip(g.groupby("pair_id"), colors):
            gp = gp.sort_values("iteration")
            ax.plot(gp["iteration"], gp["r_hat"], marker="o", ms=3, lw=1,
                    alpha=0.8, color=col)
        ax.axhline(1.0, **REF_KW)
        ax.set_title(f"{task.replace('_', ' ')}\n{agent}", fontsize=8, pad=2)
        ax.set_xlabel("iteration", labelpad=2)
        ax.set_ylabel(r"$\hat{r}$")
    for ax in axes.flat[len(combos):]:
        ax.axis("off")
    fig.suptitle(r"F0.1 – adversarial search: $\hat{r}$ growth (one line per input pair)",
                 fontsize=10)
    _save(fig, "F0_1_growth_curves.png")


# ── F0.2 – termination histogram ──────────────────────────────────────────
def plot_F0_2() -> None:
    df = pd.read_csv(LOGS / "F0_2_termination.csv")
    vc = df["tau_H"].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(5.5, 3.5), constrained_layout=True)
    ax.bar(vc.index, vc.values, width=0.4,
           color=TC["code_generation"], alpha=0.85)
    for xi, yi in zip(vc.index, vc.values):
        ax.text(xi, yi + 0.15, str(int(yi)), ha="center", va="bottom", fontsize=8)
    ax.set_xlabel(r"$\tau_H$ (repair iterations used)")
    ax.set_ylabel("number of runs")
    ax.set_title(r"F0.2 – hitting time distribution (code generation)")
    _save(fig, "F0_2_termination_hist.png")


# ── F0.3 – metric comparison ───────────────────────────────────────────────
def plot_F0_3() -> None:
    stab = pd.read_csv(LOGS / "F0_3_metric_tractability_stability.csv")
    stab = stab.sort_values(["task", "agent"]).reset_index(drop=True)
    metric_cols = [c for c in stab.columns if c.startswith("L_hat[")]
    metrics = [c[len("L_hat["):-1] for c in metric_cols]
    labels = [f"{r.task.replace('_', ' ')}\n{r.agent}" for r in stab.itertuples()]
    vals = stab[metric_cols].values.astype(float)

    # ColorBrewer Set2 (5 qualitative colors for 5 metrics)
    palette = ["#66c2a5", "#fc8d62", "#8da0cb", "#e78ac3", "#a6d854"]
    n = len(metrics)

    fig, ax = plt.subplots(figsize=(13, 5), constrained_layout=True)
    x = np.arange(len(labels))
    w = 0.14
    for i, (metric, color) in enumerate(zip(metrics, palette[:n])):
        mv = np.where(np.isfinite(vals[:, i]), vals[:, i], np.nan)
        offset = (i - (n - 1) / 2.0) * w
        ax.bar(x + offset, mv, w, label=metric, color=color, alpha=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7, rotation=40, ha="right")
    ax.set_ylabel(r"$\hat{L}$ (max empirical ratio)")
    ax.set_yscale("log")
    ax.set_title(r"F0.3 – $\hat{L}$ per (task, agent) by input metric (log scale)")
    ax.axhline(1, **REF_KW)
    ax.legend(loc="upper left", ncol=n, framealpha=0.9)
    _save(fig, "F0_3_metric_comparison.png")


# ── F1.1 – role constants ──────────────────────────────────────────────────
def plot_F1_1() -> None:
    summary = pd.read_csv(LOGS / "F1_1_role_constants_summary.csv")
    raw     = pd.read_csv(LOGS / "F1_1_role_constants.csv")
    s = summary.sort_values(["task", "agent"]).reset_index(drop=True)

    # Figure 1: grouped bar
    x = np.arange(len(s))
    w = 0.35
    fig, ax = plt.subplots(figsize=(13, 4.5), constrained_layout=True)
    ax.bar(x - w / 2, s["L_hat"],  w, label=r"$\hat{L}$ (max ratio)",
           color=C_LHAT, alpha=0.85)
    ax.bar(x + w / 2, s["median"], w, label=r"median $\hat{r}$",
           color=C_MEDIAN, alpha=0.85)
    ax.axhline(1, **REF_KW, label=r"$L = 1$")
    ax.set_xticks(x)
    ax.set_xticklabels(
        [f"{r.task.replace('_', ' ')}\n{r.agent}" for r in s.itertuples()],
        rotation=40, ha="right", fontsize=8)
    ax.set_ylabel("empirical Lipschitz ratio")
    ax.set_title(r"F1.1 – empirical $\hat{L}$ and median $\hat{r}$ per agent role")
    ax.legend(loc="upper left", framealpha=0.9)
    _save(fig, "F1_1_role_constants_bar.png")

    # Figure 2: histogram per agent
    agents = sorted(raw["agent"].unique())
    ncols = 3
    nrows = (len(agents) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(11, 2.8 * nrows),
                             constrained_layout=True, squeeze=False)
    for ax, agent in zip(axes.flat, agents):
        data = raw[raw["agent"] == agent]["ratio"].dropna()
        data = data[np.isfinite(data)]
        ax.hist(data, bins=20, color="#3182bd", edgecolor="white",
                linewidth=0.4, alpha=0.85)
        ax.axvline(1.0, color=C_LHAT, ls="--", lw=1.0)
        ax.axvline(float(data.median()), color="#e6550d", ls="-", lw=1.2)
        ax.set_xlim(left=0)
        ax.set_title(agent, fontsize=9)
        ax.set_xlabel(r"$\hat{r}$", labelpad=2)
        ax.set_ylabel("count")
    for ax in axes.flat[len(agents):]:
        ax.axis("off")
    fig.suptitle(
        r"F1.1 – $\hat{r}$ distribution per agent role"
        r"  (red dashed: $L = 1$ · orange: median)",
        fontsize=10)
    _save(fig, "F1_1_ratio_distributions.png")

    # Figure 3: L_hat heatmap
    pivot = s.pivot(index="task", columns="agent", values="L_hat")
    fig, ax = plt.subplots(figsize=(10, 3.5), constrained_layout=True)
    cmap = plt.cm.YlOrRd.copy()
    cmap.set_bad(color="#e8e8e8")
    masked = np.ma.masked_invalid(pivot.values.astype(float))
    im = ax.imshow(masked, aspect="auto", cmap=cmap)
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns, rotation=40, ha="right", fontsize=8)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels([t.replace("_", " ") for t in pivot.index], fontsize=9)
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            val = pivot.values[i, j]
            if isinstance(val, float) and np.isfinite(val):
                ax.text(j, i, f"{val:.1f}", ha="center", va="center", fontsize=8,
                        color="white" if val > 12 else "black")
    cb = plt.colorbar(im, ax=ax, label=r"$\hat{L}$", shrink=0.85)
    cb.ax.tick_params(labelsize=8)
    ax.set_title(r"F1.1 – $\hat{L}$ heatmap (task $\times$ agent role)")
    for spine in ax.spines.values():
        spine.set_visible(False)
    _save(fig, "F1_1_heatmap.png")


# ── F1.2 – temperature curves ──────────────────────────────────────────────
def plot_F1_2() -> None:
    c = pd.read_csv(LOGS / "F1_2_temperature_curves.csv")
    c = c.sort_values(["task", "agent"]).reset_index(drop=True)
    tau_cols = [col for col in c.columns if col.startswith("L_hat(tau=")]
    taus = sorted(float(col.split("=")[1].rstrip(")")) for col in tau_cols)

    # Figure 1: per-role curves (3×3 grid)
    ncols = 3
    nrows = (len(c) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 2.8 * nrows),
                             constrained_layout=True, squeeze=False)
    for ax, (_, row) in zip(axes.flat, c.iterrows()):
        color = TC[row["task"]]
        ys = [row[f"L_hat(tau={t})"] for t in taus]
        ax.plot(taus, ys, marker="o", ms=4, color=color)
        fit_ys = [row["slope"] * t + row["intercept"] for t in taus]
        ax.plot(taus, fit_ys, ls="--", color="#888888", lw=0.9)
        ax.axhline(1.0, **REF_KW)
        ax.set_title(f"{row['task'].replace('_', ' ')}\n{row['agent']}", fontsize=8, pad=2)
        ax.set_xlabel(r"$\tau$", labelpad=2)
        ax.set_ylabel(r"$\hat{L}$")
    for ax in axes.flat[len(c):]:
        ax.axis("off")
    leg_handles = [
        Line2D([0], [0], color="#333333", lw=1.2, marker="o", ms=4, label="measured"),
        Line2D([0], [0], color="#888888", ls="--", lw=0.9, label="linear fit"),
        Line2D([0], [0], color="#666666", ls="--", lw=0.8, label=r"$L = 1$"),
    ]
    fig.legend(handles=leg_handles, loc="lower right",
               bbox_to_anchor=(1, 0), ncol=3, fontsize=8, framealpha=0.9)
    fig.suptitle(r"F1.2 – $\hat{L}$ vs.\ temperature $\tau$ per agent role", fontsize=10)
    _save(fig, "F1_2_temperature_curves.png")

    # Figure 2: all roles overlay (color = task, line style = role within task)
    linestyles = ["-", "--", ":"]
    task_agents: dict[str, list[str]] = {}
    for _, row in c.iterrows():
        task_agents.setdefault(row["task"], []).append(row["agent"])

    fig, ax = plt.subplots(figsize=(8, 4), constrained_layout=True)
    for _, row in c.iterrows():
        task = row["task"]
        ls = linestyles[task_agents[task].index(row["agent"]) % 3]
        ys = [row[f"L_hat(tau={t})"] for t in taus]
        ax.plot(taus, ys, marker="o", ms=3, lw=1.2, color=TC[task], ls=ls,
                label=f"{task.replace('_', ' ')}/{row['agent']}")
    ax.axhline(1, **REF_KW)
    ax.set_xlabel(r"temperature $\tau$")
    ax.set_ylabel(r"$\hat{L}$")
    ax.set_title(r"F1.2 – $\hat{L}$ vs.\ temperature (all roles)")
    ax.legend(fontsize=7, ncol=1, loc="upper left",
              bbox_to_anchor=(1.01, 1.0), framealpha=0.9)
    _save(fig, "F1_2_all_roles_overlay.png")


# ── F1.3 – submultiplicativity ─────────────────────────────────────────────
def plot_F1_3() -> None:
    df = pd.read_csv(LOGS / "F1_3_submultiplicativity.csv")
    tasks = df["task"].tolist()
    task_cols = [TC.get(t, "#888888") for t in tasks]
    x = np.arange(len(tasks))
    w = 0.35

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)

    axes[0].bar(x - w / 2, df["product_of_step_constants"], w,
                label=r"product of step $\hat{L}$", color="#3182bd", alpha=0.85)
    axes[0].bar(x + w / 2, df["full_pass_constant"], w,
                label=r"full-pipeline $\hat{L}$", color="#e6550d", alpha=0.85)
    axes[0].set_yscale("log")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([t.replace("_", " ") for t in tasks])
    axes[0].set_ylabel(r"$\hat{L}$ (log scale)")
    axes[0].set_title(r"F1.3 – product vs.\ full-pipeline $\hat{L}$")
    axes[0].legend(loc="upper right", framealpha=0.9)

    axes[1].bar(x, df["ratio_product_over_full"], color=task_cols, alpha=0.85, width=0.5)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([t.replace("_", " ") for t in tasks])
    axes[1].set_ylabel("overestimation factor (product / full)")
    axes[1].set_title(r"F1.3 – sub-multiplicativity: overestimation factor")
    for i, v in enumerate(df["ratio_product_over_full"]):
        axes[1].text(i, v + 1, f"{v:.1f}×", ha="center", fontsize=10, fontweight="bold")
    _save(fig, "F1_3_submultiplicativity.png")


# ── F1.4 – read-mask sensitivity ──────────────────────────────────────────
def plot_F1_4() -> None:
    df = pd.read_csv(LOGS / "F1_4_read_mask.csv")
    fig, ax = plt.subplots(figsize=(7, 4.5), constrained_layout=True)
    for (task, agent), g in df.groupby(["task", "agent"]):
        g = g.sort_values("read_mask_size")
        ax.plot(g["read_mask_size"], g["L_hat"], marker="o", ms=6,
                color=TC.get(task, "#888888"),
                label=f"{task.replace('_', ' ')}/{agent}")
        for _, r in g.iterrows():
            ax.annotate(f"{r['L_hat']:.2f}", (r["read_mask_size"], r["L_hat"]),
                        textcoords="offset points", xytext=(5, 3), fontsize=7)
    ax.axhline(1, **REF_KW)
    ax.set_xlabel(r"$|R_k|$ (read-mask size)")
    ax.set_ylabel(r"$\hat{L}$")
    ax.set_xticks([1, 2, 3])
    ax.set_xticklabels([r"$\{z_0\}$", r"$\{z_0,z_1\}$", r"$\{z_0,z_1,z_2\}$"])
    ax.set_title(r"F1.4 – $\hat{L}$ vs.\ read-mask size (final agent of each pipeline)")
    ax.legend(loc="upper right", framealpha=0.9)
    _save(fig, "F1_4_read_mask.png")


# ── Estimator scatter (M1 vs M2) ───────────────────────────────────────────
def plot_estimator_scatter() -> None:
    out = pd.read_csv(TABLES / "wasserstein_estimator_comparison.csv")
    r_p  = float(np.corrcoef(out["w_m1"], out["w_m2"])[0, 1])
    r_s, _ = spearmanr(out["w_m1"], out["w_m2"])

    task_order  = ["summarisation", "multi_hop_qa", "code_generation"]
    task_labels = ["Summarisation", "Multi-hop QA", "Code generation"]

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), constrained_layout=True)
    for ax, task, label in zip(axes, task_order, task_labels):
        sub = out[out["task"] == task]
        ax.scatter(sub["w_m1"], sub["w_m2"], alpha=0.6, s=16,
                   color=TC[task], zorder=3)
        lim = max(float(sub["w_m1"].max()), float(sub["w_m2"].max())) * 1.1
        ax.plot([0, lim], [0, lim], color="#888888", ls="--", lw=0.9, zorder=2)
        ax.set_xlabel(r"$W_\mathrm{exact}$ (M1)", labelpad=2)
        ax.set_ylabel(r"$W_\mathrm{Sinkhorn}$ (M2)", labelpad=2)
        ax.set_title(label)
    fig.suptitle(
        rf"F(M2) – M1 vs.\ M2: Pearson $r = {r_p:.3f}$, Spearman $\rho = {r_s:.3f}$",
        fontsize=10)
    _save(fig, "estimator_scatter.png")


# ── Embedding comparison figures ────────────────────────────────────────────
def plot_emb_comparison() -> None:
    raw  = pd.read_csv(TABLES / "emb_comparison_raw.csv")
    lhat = pd.read_csv(TABLES / "emb_comparison_lhat.csv")

    # Spearman rho stored in lhat CSV (same value repeated per row)
    sp_mp = float(lhat["spearman_rho_mpnet"].iloc[0])
    sp_tf = float(lhat["spearman_rho_tfidf"].iloc[0])
    svd_dim = 128  # matches TruncatedSVD(n_components=128) in compare_output_embeddings.py

    tfidf_label = f"TF-IDF+SVD-{svd_dim}"
    emb_labels  = ["MiniLM-L6 (384d)", "mpnet-base-v2 (768d)", tfidf_label]
    emb_colors  = [EC["MiniLM-L6 (384d)"], EC["mpnet-base-v2 (768d)"], EC["TF-IDF+SVD-128"]]

    # Figure 1: scatter (MiniLM baseline vs each alternative)
    alt_cols = [
        ("ratio_mpnet", f"all-mpnet-base-v2 (768d)\n(Spearman ρ = {sp_mp:.2f})"),
        ("ratio_tfidf", f"{tfidf_label}\n(Spearman ρ = {sp_tf:.2f})"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    for ax, (col, title) in zip(axes, alt_cols):
        for task in raw["task"].unique():
            sub = raw[raw["task"] == task]
            ax.scatter(sub["ratio_miniLM"], sub[col], s=12, alpha=0.5,
                       color=TC.get(task, "#888888"),
                       label=task.replace("_", " "))
        lim = max(raw["ratio_miniLM"].quantile(0.98),
                  raw[col].quantile(0.98)) * 1.1
        ax.set_xlim(0, lim); ax.set_ylim(0, lim)
        ax.plot([0, lim], [0, lim], color="#888888", ls="--", lw=0.8)
        ax.set_xlabel(r"$\hat{r}$ (MiniLM-L6, baseline)", labelpad=2)
        ax.set_ylabel(r"$\hat{r}$ (alternative)", labelpad=2)
        ax.set_title(title, fontsize=9)
        ax.legend(fontsize=7, markerscale=1.5, loc="upper left")
    fig.suptitle(
        r"F(emb) – embedding sensitivity: empirical Lipschitz ratios (F1.1 pairs)",
        fontsize=10)
    _save(fig, "emb_comparison_scatter.png")

    # Figure 2: L_hat bar chart per agent, grouped by embedding
    lhat_s = lhat.sort_values(["task", "agent"]).reset_index(drop=True)
    labels_short = [f"{r['task'][:3]}/{r['agent']}" for _, r in lhat_s.iterrows()]
    x = np.arange(len(lhat_s))
    w = 0.26
    fig, ax = plt.subplots(figsize=(11, 4.5), constrained_layout=True)
    for i, (col, label, color) in enumerate(zip(EC_COLS, emb_labels, emb_colors)):
        ax.bar(x + (i - 1) * w, lhat_s[col], width=w, label=label,
               color=color, alpha=0.85)
    ax.axhline(1.0, **REF_KW)
    ax.set_xticks(x)
    ax.set_xticklabels(labels_short, rotation=35, ha="right", fontsize=8)
    ax.set_ylabel(r"$\hat{L}$ (max empirical ratio)")
    ax.set_title(r"F(emb) – $\hat{L}$ per agent: three output embeddings compared")
    ax.legend(loc="upper left", framealpha=0.9)
    _save(fig, "emb_comparison_lhat_bar.png")

    # Figure 3: mean ratio by pair type
    summary_pt = (
        raw.groupby("pair_type")[EC_COLS]
        .mean()
        .sort_values("ratio_miniLM", ascending=False)
    )
    pt_x = np.arange(len(summary_pt))
    fig, ax = plt.subplots(figsize=(10, 4), constrained_layout=True)
    for i, (col, label, color) in enumerate(zip(EC_COLS, emb_labels, emb_colors)):
        ax.bar(pt_x + (i - 1) * w, summary_pt[col], width=w, label=label,
               color=color, alpha=0.85)
    ax.axhline(1.0, **REF_KW)
    ax.set_xticks(pt_x)
    ax.set_xticklabels(summary_pt.index, rotation=35, ha="right", fontsize=8)
    ax.set_ylabel(r"mean ratio $\hat{r}$")
    ax.set_title(r"F(emb) – mean $\hat{r}$ by pair type: three output embeddings")
    ax.legend(loc="upper right", framealpha=0.9)
    _save(fig, "emb_comparison_pairtype.png")


# ── Noise floor figures ─────────────────────────────────────────────────────
def plot_noise_floor() -> None:
    out = pd.read_csv(TABLES / "noise_floor_corrected_ratios.csv")

    # Figure 1: original vs noise-corrected ratio, by pair type × task
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), constrained_layout=True)
    for ax, task in zip(axes, ["summarisation", "multi_hop_qa", "code_generation"]):
        g = out[out["task"] == task]
        ptypes = sorted(g["pair_type"].unique())
        x = np.arange(len(ptypes))
        w = 0.35
        means_orig = [g[g["pair_type"] == pt]["ratio"].mean() for pt in ptypes]
        means_corr = [
            g[g["pair_type"] == pt]["ratio_corrected"]
            .replace([np.inf], np.nan).mean()
            for pt in ptypes
        ]
        ax.bar(x - w / 2, means_orig, width=w, label=r"original $\hat{r}$",
               color=C_ORIG, alpha=0.85)
        ax.bar(x + w / 2, means_corr, width=w, label=r"noise-corrected $\hat{r}$",
               color=C_CORR, alpha=0.85)
        ax.axhline(1.0, **REF_KW)
        ax.set_xticks(x)
        ax.set_xticklabels(ptypes, rotation=35, ha="right", fontsize=7)
        ax.set_title(task.replace("_", " "), fontsize=9)
        ax.legend(fontsize=7, loc="upper right")
    axes[0].set_ylabel(r"mean ratio $\hat{r}$")
    fig.suptitle(
        r"Original vs.\ noise-corrected $\hat{r}$ by pair type",
        fontsize=10)
    _save(fig, "noise_floor_correction_bar.png")

    # Figure 2: ratio vs input distance, above/below critical d*
    below = out[out["below_d_star"]]
    above = out[~out["below_d_star"]]
    mean_dstar = float(out["d_star"].mean())

    fig, ax = plt.subplots(figsize=(7.5, 4.5), constrained_layout=True)
    ax.scatter(above["input_distance"], above["ratio"], s=16, alpha=0.6,
               color=TC["multi_hop_qa"], zorder=3,
               label=r"$d_X \geq d^*$ (reliable)")
    ax.scatter(below["input_distance"], below["ratio"], s=16, alpha=0.4,
               color=C_CORR, zorder=2,
               label=r"$d_X < d^*$ (noise-dominated)")
    ax.axvline(mean_dstar, color="#333333", lw=1.2, ls="--",
               label=rf"mean $d^* = {mean_dstar:.3f}$")
    ax.axhline(1.0, **REF_KW)
    ax.set_xscale("log")
    ax.set_xlabel(r"input distance $d_X$")
    ax.set_ylabel(r"ratio $\hat{r}$")
    ax.set_title(
        r"Empirical $\hat{r}$ vs.\ $d_X$ relative to critical distance $d^*$")
    ax.legend(fontsize=8, loc="upper right", framealpha=0.9)
    _save(fig, "noise_floor_dstar_scatter.png")


# ── main ───────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print(f"Output: {FIGS}\n")
    plot_F0_1()
    plot_F0_2()
    plot_F0_3()
    plot_F1_1()
    plot_F1_2()
    plot_F1_3()
    plot_F1_4()
    plot_estimator_scatter()
    plot_emb_comparison()
    plot_noise_floor()
    print("\nDone — 16 figures regenerated.")
