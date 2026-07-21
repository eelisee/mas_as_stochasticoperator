"""Pure analysis: load experiment CSVs, compute derived tables, save all figures.

Outputs go to logs/evaluation/tables/ (CSV) and logs/evaluation/figures/ (PNG).

Usage:
    python -m scripts.evaluate_results
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
LOGS   = PROJECT_ROOT / "logs"
TABLES = LOGS / "evaluation" / "tables"
FIGS   = LOGS / "evaluation" / "figures"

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

TC = {
    "summarisation":   "#0571b0",
    "code_generation": "#ca0020",
    "multi_hop_qa":    "#4dac26",
}
TC_CMAP = {
    "summarisation":   plt.cm.Blues,
    "code_generation": plt.cm.Reds,
    "multi_hop_qa":    plt.cm.Greens,
}
C_LHAT   = "#ca0020"
C_MEDIAN = "#0571b0"
REF_KW   = dict(color="#666666", ls="--", lw=0.8)
_DPI     = 150


def _load(name: str) -> pd.DataFrame | None:
    p = LOGS / name
    return pd.read_csv(p) if p.exists() else None


def _save_table(df: pd.DataFrame, name: str) -> Path:
    TABLES.mkdir(parents=True, exist_ok=True)
    p = TABLES / name
    df.to_csv(p, index=False)
    return p


def _save_fig(fig: plt.Figure, name: str) -> Path:
    FIGS.mkdir(parents=True, exist_ok=True)
    p = FIGS / name
    fig.savefig(p, dpi=_DPI, bbox_inches="tight")
    plt.close(fig)
    return p


# ── F0.1 ──────────────────────────────────────────────────────────────────
def analyse_F0_1() -> None:
    growth  = _load("F0_1_lipschitz_existence_growth.csv")
    bounded = _load("F0_1_lipschitz_existence_boundedness.csv")
    if growth is None or bounded is None:
        print("[F0.1] PENDING -- CSVs not found"); return

    _save_table(bounded.sort_values(["task", "agent"]), "F0_1_boundedness.csv")

    rows = []
    for (task, agent, pair_id), g in growth.groupby(["task", "agent", "pair_id"]):
        g = g.sort_values("iteration")
        n_iter   = int(g["iteration"].max())
        r0       = float(g.loc[g["iteration"] == 0, "r_hat"].iloc[0])
        r_final  = float(g["r_hat"].iloc[-1])
        rows.append({
            "task": task, "agent": agent, "pair_id": pair_id,
            "n_accepted_steps": n_iter,
            "r_hat_init": r0, "r_hat_final": r_final,
            "growth": r_final - r0,
            "saturated": n_iter < 3,
        })
    traj = pd.DataFrame(rows)

    agg = traj.groupby(["task", "agent"]).agg(
        n_pairs=("pair_id", "count"),
        mean_steps=("n_accepted_steps", "mean"),
        frac_saturated=("saturated", "mean"),
        r_hat_init_mean=("r_hat_init", "mean"),
        r_hat_final_mean=("r_hat_final", "mean"),
        growth_mean=("growth", "mean"),
    ).reset_index()
    _save_table(agg, "F0_1_trajectory_summary.csv")
    _save_table(
        traj.sort_values(["task", "agent", "pair_id"]).reset_index(drop=True),
        "F0_1_trajectory_detail.csv")

    combos = sorted(set((r.task, r.agent) for r in traj.itertuples()))
    ncols  = 3
    nrows  = (len(combos) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 2.8 * nrows),
                             constrained_layout=True, squeeze=False)
    for ax, (task, agent) in zip(axes.flat, combos):
        g     = growth[(growth["task"] == task) & (growth["agent"] == agent)]
        cmap  = TC_CMAP[task]
        pairs = g["pair_id"].unique()
        colors = [cmap(0.35 + 0.55 * i / max(len(pairs) - 1, 1))
                  for i in range(len(pairs))]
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
    fig.suptitle(
        r"F0.1 – adversarial search: $\hat{r}$ growth (one line per input pair)",
        fontsize=10)
    _save_fig(fig, "F0_1_growth_curves.png")
    print("[F0.1] done")


# ── F0.2 ──────────────────────────────────────────────────────────────────
def analyse_F0_2() -> None:
    df = _load("F0_2_termination.csv")
    if df is None:
        print("[F0.2] PENDING"); return

    summary = pd.DataFrame([{
        "n_runs":           len(df),
        "termination_rate": float(df["success"].mean()),
        "tau_H_mean":       float(df["tau_H"].mean()),
        "tau_H_max":        int(df["tau_H"].max()),
        "tau_H_0_frac":     float((df["tau_H"] == 0).mean()),
        "budget":           int(df["max_iterations"].iloc[0]),
    }])
    _save_table(df, "F0_2_raw.csv")
    _save_table(summary, "F0_2_summary.csv")

    vc = df["tau_H"].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(5.5, 3.5), constrained_layout=True)
    ax.bar(vc.index, vc.values, width=0.4,
           color=TC["code_generation"], alpha=0.85)
    for xi, yi in zip(vc.index, vc.values):
        ax.text(xi, yi + 0.15, str(int(yi)), ha="center", va="bottom", fontsize=8)
    ax.set_xlabel(r"$\tau_H$ (repair iterations used)")
    ax.set_ylabel("number of runs")
    ax.set_title("F0.2 – hitting time distribution (code generation)")
    _save_fig(fig, "F0_2_termination_hist.png")
    print("[F0.2] done")


# ── F0.3 ──────────────────────────────────────────────────────────────────
def analyse_F0_3() -> None:
    raw  = _load("F0_3_metric_tractability.csv")
    stab = _load("F0_3_metric_tractability_stability.csv")
    if raw is None or stab is None:
        print("[F0.3] PENDING"); return

    _save_table(stab.sort_values(["task", "agent"]).reset_index(drop=True),
                "F0_3_stability.csv")

    raw = raw.copy()
    raw["finite"] = np.isfinite(raw["ratio"])
    nonfinite = (raw[~raw["finite"]]
                 .groupby("metric").size().reset_index(name="n_nonfinite"))
    finite = (raw[raw["finite"]]
              .groupby("metric").size().reset_index(name="n_finite"))
    counts = nonfinite.merge(finite, on="metric", how="outer").fillna(0)
    counts["frac_nonfinite"] = (counts["n_nonfinite"]
                                / (counts["n_nonfinite"] + counts["n_finite"]))
    _save_table(counts, "F0_3_nonfinite_counts.csv")

    metric_cols = [c for c in stab.columns if c.startswith("L_hat[")]
    metrics = [c[len("L_hat["):-1] for c in metric_cols]
    stab_s  = stab.sort_values(["task", "agent"]).reset_index(drop=True)
    labels  = [f"{r.task.replace('_', ' ')}\n{r.agent}" for r in stab_s.itertuples()]
    vals    = stab_s[metric_cols].values.astype(float)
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
    _save_fig(fig, "F0_3_metric_comparison.png")
    print("[F0.3] done")


# ── F1.1 ──────────────────────────────────────────────────────────────────
ROLE_PRED = {
    "generator":    ("open-ended generator",         "expansive"),
    "critic":       ("classifying / evaluating",     "contractive"),
    "refiner":      ("refining / summarising",       "contractive"),
    "planner":      ("planning / CoT",               "expansive"),
    "retriever":    ("retrieval-dominated",          "contractive"),
    "synthesiser":  ("chain-of-thought reasoning",   "expansive"),
    "coder":        ("open-ended generator",         "expansive"),
    "tester":       ("classifying (pass/fail)",      "contractive"),
    "repair_coder": ("open-ended generator",         "expansive"),
}


def analyse_F1_1() -> None:
    summary = _load("F1_1_role_constants_summary.csv")
    raw     = _load("F1_1_role_constants.csv")
    if summary is None or raw is None:
        print("[F1.1] PENDING"); return

    s = summary.copy().drop(columns=["max"])
    s["predicted_class"]     = s["agent"].map(lambda a: ROLE_PRED.get(a, ("?", "?"))[1])
    s["predicted_rationale"] = s["agent"].map(lambda a: ROLE_PRED.get(a, ("?", "?"))[0])
    s["observed_class (L_hat)"]  = np.where(s["L_hat"] < 1, "contractive", "expansive")
    s["observed_class (median)"] = np.where(s["median"] < 1, "contractive", "expansive")
    s["pred_matches_Lhat"]   = s["predicted_class"] == s["observed_class (L_hat)"]
    s["pred_matches_median"] = s["predicted_class"] == s["observed_class (median)"]
    _save_table(s.sort_values(["task", "agent"]).reset_index(drop=True),
                "F1_1_predictions.csv")

    per_pair = (
        raw[np.isfinite(raw["ratio"])]
        .groupby(["task", "agent"])["ratio"]
        .describe(percentiles=[.05, .25, .5, .75, .95])
        .reset_index()
    )
    _save_table(per_pair, "F1_1_per_agent_stats.csv")

    s_sorted = s.sort_values(["task", "agent"]).reset_index(drop=True)

    # Figure 1: grouped bar (L_hat and median)
    x = np.arange(len(s_sorted))
    w = 0.35
    fig, ax = plt.subplots(figsize=(13, 4.5), constrained_layout=True)
    ax.bar(x - w / 2, s_sorted["L_hat"],  w, label=r"$\hat{L}$ (max ratio)",
           color=C_LHAT, alpha=0.85)
    ax.bar(x + w / 2, s_sorted["median"], w, label=r"median $\hat{r}$",
           color=C_MEDIAN, alpha=0.85)
    ax.axhline(1, **REF_KW, label=r"$L = 1$")
    ax.set_xticks(x)
    ax.set_xticklabels(
        [f"{r.task.replace('_', ' ')}\n{r.agent}" for r in s_sorted.itertuples()],
        rotation=40, ha="right", fontsize=8)
    ax.set_ylabel("empirical Lipschitz ratio")
    ax.set_title(r"F1.1 – empirical $\hat{L}$ and median $\hat{r}$ per agent role")
    ax.legend(loc="upper left", framealpha=0.9)
    _save_fig(fig, "F1_1_role_constants_bar.png")

    # Figure 2: histogram per agent
    agents = sorted(raw["agent"].unique())
    ncols  = 3
    nrows  = (len(agents) + ncols - 1) // ncols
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
    _save_fig(fig, "F1_1_ratio_distributions.png")

    # Figure 3: L_hat heatmap
    pivot = s_sorted.pivot(index="task", columns="agent", values="L_hat")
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
    _save_fig(fig, "F1_1_heatmap.png")
    print("[F1.1] done")


# ── F1.2 ──────────────────────────────────────────────────────────────────
def analyse_F1_2() -> None:
    curves = _load("F1_2_temperature_curves.csv")
    raw    = _load("F1_2_temperature.csv")
    if curves is None or raw is None:
        print("[F1.2] PENDING"); return

    c = curves.copy()
    tau_cols = [col for col in c.columns if col.startswith("L_hat(tau=")]
    taus = sorted(float(col.split("=")[1].rstrip(")")) for col in tau_cols)
    c["tau_star"] = np.where(
        c["slope"].abs() > 1e-12,
        (1.0 - c["intercept"]) / c["slope"],
        np.nan)
    c["tau_star_in_range"] = c["tau_star"].between(min(taus), max(taus))
    c["slope_sign"] = np.where(
        c["slope"] < 0, "negative (smoothing)", "positive (heating)")
    _save_table(c.sort_values(["task", "agent"]).reset_index(drop=True),
                "F1_2_curve_fits.csv")

    tau_long = []
    for _, row in c.iterrows():
        for col in tau_cols:
            tau = float(col.split("=")[1].rstrip(")"))
            tau_long.append({"task": row["task"], "agent": row["agent"],
                             "tau": tau, "L_hat": row[col]})
    _save_table(pd.DataFrame(tau_long), "F1_2_L_hat_per_tau.csv")

    c_sorted = c.sort_values(["task", "agent"]).reset_index(drop=True)

    # Figure 1: per-role curves (3×3 grid)
    ncols = 3
    nrows = (len(c_sorted) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 2.8 * nrows),
                             constrained_layout=True, squeeze=False)
    for ax, (_, row) in zip(axes.flat, c_sorted.iterrows()):
        color = TC[row["task"]]
        ys    = [row[f"L_hat(tau={t})"] for t in taus]
        ax.plot(taus, ys, marker="o", ms=4, color=color)
        fit_ys = [row["slope"] * t + row["intercept"] for t in taus]
        ax.plot(taus, fit_ys, ls="--", color="#888888", lw=0.9)
        ax.axhline(1.0, **REF_KW)
        ax.set_title(f"{row['task'].replace('_', ' ')}\n{row['agent']}",
                     fontsize=8, pad=2)
        ax.set_xlabel(r"$\tau$", labelpad=2)
        ax.set_ylabel(r"$\hat{L}$")
    for ax in axes.flat[len(c_sorted):]:
        ax.axis("off")
    leg_handles = [
        Line2D([0], [0], color="#333333", lw=1.2, marker="o", ms=4, label="measured"),
        Line2D([0], [0], color="#888888", ls="--", lw=0.9, label="linear fit"),
        Line2D([0], [0], color="#666666", ls="--", lw=0.8, label=r"$L = 1$"),
    ]
    fig.legend(handles=leg_handles, loc="lower right",
               bbox_to_anchor=(1, 0), ncol=3, fontsize=8, framealpha=0.9)
    fig.suptitle(r"F1.2 – $\hat{L}$ vs.\ temperature $\tau$ per agent role", fontsize=10)
    _save_fig(fig, "F1_2_temperature_curves.png")

    # Figure 2: all roles overlay (color = task, line style = role within task)
    linestyles = ["-", "--", ":"]
    task_agents: dict[str, list[str]] = {}
    for _, row in c_sorted.iterrows():
        task_agents.setdefault(row["task"], []).append(row["agent"])

    fig, ax = plt.subplots(figsize=(8, 4), constrained_layout=True)
    for _, row in c_sorted.iterrows():
        task = row["task"]
        ls   = linestyles[task_agents[task].index(row["agent"]) % 3]
        ys   = [row[f"L_hat(tau={t})"] for t in taus]
        ax.plot(taus, ys, marker="o", ms=3, lw=1.2, color=TC[task], ls=ls,
                label=f"{task.replace('_', ' ')}/{row['agent']}")
    ax.axhline(1, **REF_KW)
    ax.set_xlabel(r"temperature $\tau$")
    ax.set_ylabel(r"$\hat{L}$")
    ax.set_title(r"F1.2 – $\hat{L}$ vs.\ temperature (all roles)")
    ax.legend(fontsize=7, ncol=1, loc="upper left",
              bbox_to_anchor=(1.01, 1.0), framealpha=0.9)
    _save_fig(fig, "F1_2_all_roles_overlay.png")
    print("[F1.2] done")


# ── F1.3 ──────────────────────────────────────────────────────────────────
def analyse_F1_3() -> None:
    df = _load("F1_3_submultiplicativity.csv")
    if df is None:
        print("[F1.3] PENDING"); return

    lhat_cols = [c for c in df.columns if c.startswith("L_hat[")]
    long_rows = []
    for _, r in df.iterrows():
        for c in lhat_cols:
            agent = c[len("L_hat["):-1]
            v = r[c]
            if pd.notna(v):
                long_rows.append({"task": r["task"], "agent": agent, "L_hat_step": v})
    long_df = pd.DataFrame(long_rows)
    _save_table(long_df, "F1_3_step_constants.csv")
    _save_table(df[["task", "product_of_step_constants",
                    "full_pass_constant", "ratio_product_over_full"]],
                "F1_3_summary.csv")

    tasks     = df["task"].tolist()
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

    axes[1].bar(x, df["ratio_product_over_full"],
                color=task_cols, alpha=0.85, width=0.5)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([t.replace("_", " ") for t in tasks])
    axes[1].set_ylabel("overestimation factor (product / full)")
    axes[1].set_title(r"F1.3 – sub-multiplicativity: overestimation factor")
    for i, v in enumerate(df["ratio_product_over_full"]):
        axes[1].text(i, v + 1, f"{v:.1f}×", ha="center",
                     fontsize=10, fontweight="bold")
    _save_fig(fig, "F1_3_submultiplicativity.png")
    print("[F1.3] done")


# ── F1.4 ──────────────────────────────────────────────────────────────────
def analyse_F1_4() -> None:
    df = _load("F1_4_read_mask.csv")
    if df is None:
        print("[F1.4] PENDING"); return

    rows = []
    for (task, agent), g in df.groupby(["task", "agent"]):
        g = g.sort_values("read_mask_size")
        l = g["L_hat"].to_numpy()
        diffs = np.diff(l)
        trend = ("increasing" if np.all(diffs > 0)
                 else "decreasing" if np.all(diffs < 0) else "non-monotonic")
        rows.append({"task": task, "agent": agent,
                     "L_hat(|R|=1)": l[0], "L_hat(|R|=2)": l[1], "L_hat(|R|=3)": l[2],
                     "trend": trend,
                     "delta(1->3)": l[-1] - l[0]})
    _save_table(pd.DataFrame(rows), "F1_4_trends.csv")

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
    _save_fig(fig, "F1_4_read_mask.png")
    print("[F1.4] done")


# ── main ──────────────────────────────────────────────────────────────────
def main() -> None:
    analyse_F0_1()
    analyse_F0_2()
    analyse_F0_3()
    analyse_F1_1()
    analyse_F1_2()
    analyse_F1_3()
    analyse_F1_4()

    print("\n[estimator comparison] M1 vs M2 (Sinkhorn)...", flush=True)
    import sys
    sys.path.insert(0, str(PROJECT_ROOT))
    from scripts.compare_wasserstein_estimators import main as _estimator_main
    _estimator_main()

    print("\nAll done.")
    print(f"  Tables: {TABLES}")
    print(f"  Figures: {FIGS}")


if __name__ == "__main__":
    main()
