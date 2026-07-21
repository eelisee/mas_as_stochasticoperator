"""
scripts/compare_output_embeddings.py

Subanalysis: sensitivity of empirical Lipschitz ratios to the choice of
output-embedding model.  Uses only cached LLM outputs from SQLite.

Three output representations are compared:
  E1: all-MiniLM-L6-v2  (384-dim dense, current baseline)
  E2: all-mpnet-base-v2 (768-dim dense, larger model)
  E3: TF-IDF + TruncatedSVD-128 (lexical, no neural model)

The input metric is held fixed as Euclidean on all-MiniLM-L6-v2 embeddings
in all three cases, so only the OUTPUT representation varies.  All Wasserstein
distances are computed with the exact EMD solver (M1).

Outputs:
  logs/evaluation/tables/emb_comparison_raw.csv      - per-pair ratios
  logs/evaluation/tables/emb_comparison_summary.csv  - per-(task,agent,ptype) means
  logs/evaluation/tables/emb_comparison_lhat.csv     - L_hat per (task,agent)
  logs/evaluation/figures/emb_comparison_scatter.png
  logs/evaluation/figures/emb_comparison_lhat_bar.png
  logs/evaluation/figures/emb_comparison_pairtype.png
"""
from __future__ import annotations

import sqlite3
from pathlib import Path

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
_EC  = ["#0571b0", "#4dac26", "#ca0020"]   # MiniLM / mpnet / TF-IDF
_REF = dict(color="#666666", ls="--", lw=0.8)

import ot
from sentence_transformers import SentenceTransformer
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

# ---------------------------------------------------------------------------
PROJECT = Path(__file__).resolve().parent.parent
LOG_CSV  = PROJECT / "logs" / "F1_1_role_constants.csv"
DB_PATH  = PROJECT / "cache" / "generation_cache.sqlite3"
TABLES   = PROJECT / "logs" / "evaluation" / "tables"
FIGURES  = PROJECT / "logs" / "evaluation" / "figures"
TABLES.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)

BASELINE_MODEL = "all-MiniLM-L6-v2"
ALT_MODEL      = "all-mpnet-base-v2"
SVD_DIM        = 128

# helpers
def _embed(texts: list[str], model: SentenceTransformer) -> np.ndarray:
    return model.encode(texts, normalize_embeddings=True, convert_to_numpy=True,
                        batch_size=256, show_progress_bar=False)


def _wasserstein(A: np.ndarray, B: np.ndarray) -> float:
    """Exact W_1 between two empirical clouds A and B (Euclidean ground metric)."""
    n, m = len(A), len(B)
    a = np.full(n, 1.0 / n)
    b = np.full(m, 1.0 / m)
    M = ot.dist(A, B, metric="euclidean")
    return float(ot.emd2(a, b, M))


def _cosine_distance(v1: np.ndarray, v2: np.ndarray) -> float:
    """Euclidean distance after L2-normalisation (= sqrt(2(1-cos)) if already normalised)."""
    return float(np.linalg.norm(v1 - v2))

# load F1.1 data + cached outputs
def load_f1_data(df_log: pd.DataFrame, conn: sqlite3.Connection
                 ) -> list[dict]:
    """Return one record per (pair, agent) with lists of cached output texts."""
    from experiments._common import get_pairs
    from agents.factory import build_agent, load_models_config
    from core.model_interface import _cache_key

    models_cfg = load_models_config()
    model_name = models_cfg["default_model"]

    records = []
    seen = set()
    for _, row in df_log.iterrows():
        key = (row["task"], row["agent"], row["pair_type"], row["pair_id"])
        if key in seen:
            continue
        seen.add(key)

        task, role, pair_type = row["task"], row["agent"], row["pair_type"]
        base_id = row["pair_id"].split("::")[0]
        pair_seed = int(row["seed"])

        pairs = get_pairs(task)
        p = next(
            (pp for pp in pairs
             if pp.metadata.get("base_id") == base_id
             and pp.pair_type == pair_type),
            None,
        )
        if p is None:
            continue

        agent = build_agent(role, model_name)
        agent.read_mask = ["z0"]
        prompt_x  = agent.prompt_encode({"z0": p.x})
        prompt_xp = agent.prompt_encode({"z0": p.x_prime})

        outputs_x, outputs_xp = [], []
        for i in range(50):
            k = _cache_key(model_name, prompt_x, 0.7, pair_seed + i)
            r = conn.execute("SELECT output FROM generations WHERE cache_key=?", (k,)).fetchone()
            if r:
                outputs_x.append(r[0].strip())
        for i in range(50):
            k = _cache_key(model_name, prompt_xp, 0.7, pair_seed + 1_000_000 + i)
            r = conn.execute("SELECT output FROM generations WHERE cache_key=?", (k,)).fetchone()
            if r:
                outputs_xp.append(r[0].strip())

        if len(outputs_x) < 4 or len(outputs_xp) < 4:
            continue

        records.append(
            dict(
                task=task, agent=role, pair_type=pair_type,
                pair_id=row["pair_id"],
                input_x=p.x, input_xp=p.x_prime,
                outputs_x=outputs_x, outputs_xp=outputs_xp,
                input_distance=float(row["input_distance"]),
            )
        )
    return records

# TF-IDF encoder
class TfidfEncoder:
    """Fit TF-IDF on all texts, reduce to SVD_DIM via TruncatedSVD, L2-normalise."""

    def __init__(self, all_texts: list[str], n_components: int = SVD_DIM):
        self.vec = TfidfVectorizer(max_features=20_000, sublinear_tf=True)
        raw = self.vec.fit_transform(all_texts)
        n_comp = min(n_components, raw.shape[1] - 1, raw.shape[0] - 1)
        self.svd = TruncatedSVD(n_components=n_comp, random_state=42)
        self.svd.fit(raw)
        self.n_comp = n_comp

    def encode(self, texts: list[str]) -> np.ndarray:
        raw = self.vec.transform(texts)
        vecs = self.svd.transform(raw).astype(np.float64)
        return normalize(vecs)

# main computation
def main() -> None:
    print("Loading F1.1 log…")
    df_log = pd.read_csv(LOG_CSV)

    print("Loading cached outputs from SQLite…")
    conn = sqlite3.connect(str(DB_PATH))
    records = load_f1_data(df_log, conn)
    conn.close()
    print(f"  {len(records)} (pair, agent) records loaded")

    # -- gather all unique output texts for fitting TF-IDF --
    all_texts: list[str] = []
    for rec in records:
        all_texts.extend(rec["outputs_x"])
        all_texts.extend(rec["outputs_xp"])
    all_texts = list(set(all_texts))
    print(f"  {len(all_texts)} unique output texts")

    # -- fit TF-IDF encoder --
    print("Fitting TF-IDF encoder…")
    tfidf_enc = TfidfEncoder(all_texts)

    # -- load neural models --
    print(f"Loading {BASELINE_MODEL}…")
    m1 = SentenceTransformer(BASELINE_MODEL)
    print(f"Loading {ALT_MODEL}…")
    m2 = SentenceTransformer(ALT_MODEL)

    # -- compute ratios per record --
    rows = []
    for i, rec in enumerate(records):
        outs_x  = rec["outputs_x"]
        outs_xp = rec["outputs_xp"]
        d_in    = rec["input_distance"]

        if d_in <= 0:
            continue

        # E1: MiniLM
        E1_x  = _embed(outs_x,  m1)
        E1_xp = _embed(outs_xp, m1)
        w1 = _wasserstein(E1_x, E1_xp)
        r1 = w1 / d_in

        # E2: mpnet
        E2_x  = _embed(outs_x,  m2)
        E2_xp = _embed(outs_xp, m2)
        w2 = _wasserstein(E2_x, E2_xp)
        r2 = w2 / d_in

        # E3: TF-IDF SVD
        E3_x  = tfidf_enc.encode(outs_x)
        E3_xp = tfidf_enc.encode(outs_xp)
        w3 = _wasserstein(E3_x, E3_xp)
        r3 = w3 / d_in

        rows.append(dict(
            task=rec["task"], agent=rec["agent"], pair_type=rec["pair_type"],
            pair_id=rec["pair_id"],
            ratio_miniLM=r1, ratio_mpnet=r2, ratio_tfidf=r3,
            wasserstein_miniLM=w1, wasserstein_mpnet=w2, wasserstein_tfidf=w3,
            input_distance=d_in,
        ))
        if (i + 1) % 20 == 0:
            print(f"  {i+1}/{len(records)} pairs done")

    df = pd.DataFrame(rows)
    df.to_csv(TABLES / "emb_comparison_raw.csv", index=False)
    print(f"Saved emb_comparison_raw.csv  ({len(df)} rows)")

    # summary: mean ratio per (task, agent, pair_type) 
    summary = (
        df.groupby(["task", "agent", "pair_type"])[
            ["ratio_miniLM", "ratio_mpnet", "ratio_tfidf"]
        ]
        .mean()
        .reset_index()
    )
    summary.to_csv(TABLES / "emb_comparison_summary.csv", index=False)

    # L_hat per (task, agent): max ratio 
    lhat = (
        df.groupby(["task", "agent"])[
            ["ratio_miniLM", "ratio_mpnet", "ratio_tfidf"]
        ]
        .max()
        .reset_index()
    )
    # Add Kendall rank correlation between miniLM and each alternative
    from scipy.stats import kendalltau, spearmanr

    tau_mp, _ = kendalltau(df["ratio_miniLM"], df["ratio_mpnet"])
    tau_tf, _ = kendalltau(df["ratio_miniLM"], df["ratio_tfidf"])
    sp_mp, _  = spearmanr(df["ratio_miniLM"], df["ratio_mpnet"])
    sp_tf, _  = spearmanr(df["ratio_miniLM"], df["ratio_tfidf"])
    print(f"\nKendall τ (miniLM vs mpnet):  {tau_mp:.3f}")
    print(f"Kendall τ (miniLM vs tfidf):  {tau_tf:.3f}")
    print(f"Spearman ρ (miniLM vs mpnet): {sp_mp:.3f}")
    print(f"Spearman ρ (miniLM vs tfidf): {sp_tf:.3f}")

    lhat["kendall_tau_mpnet"]  = tau_mp
    lhat["kendall_tau_tfidf"]  = tau_tf
    lhat["spearman_rho_mpnet"] = sp_mp
    lhat["spearman_rho_tfidf"] = sp_tf
    lhat.to_csv(TABLES / "emb_comparison_lhat.csv", index=False)
    print("Saved emb_comparison_lhat.csv")
    print(lhat.to_string())
    
    tfidf_label = f"TF-IDF+SVD-{tfidf_enc.n_comp}"
    emb_labels  = ["MiniLM-L6 (384d)", "mpnet-base-v2 (768d)", tfidf_label]
    emb_cols    = ["ratio_miniLM", "ratio_mpnet", "ratio_tfidf"]

    # Figure 1: scatter MiniLM vs each alternative
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    for ax, (col, title) in zip(axes, [
        ("ratio_mpnet", f"all-mpnet-base-v2 (768d)\n(Spearman ρ = {sp_mp:.2f})"),
        ("ratio_tfidf", f"{tfidf_label}\n(Spearman ρ = {sp_tf:.2f})"),
    ]):
        for task in df["task"].unique():
            sub = df[df["task"] == task]
            ax.scatter(sub["ratio_miniLM"], sub[col], s=12, alpha=0.5,
                       color=_TC.get(task, "#888888"),
                       label=task.replace("_", " "))
        lim = max(df["ratio_miniLM"].quantile(0.98), df[col].quantile(0.98)) * 1.1
        ax.set_xlim(0, lim); ax.set_ylim(0, lim)
        ax.plot([0, lim], [0, lim], color="#888888", ls="--", lw=0.8)
        ax.set_xlabel(r"$\hat{r}$ (MiniLM-L6, baseline)", labelpad=2)
        ax.set_ylabel(r"$\hat{r}$ (alternative)", labelpad=2)
        ax.set_title(title, fontsize=9)
        ax.legend(fontsize=7, markerscale=1.5, loc="upper left")
    fig.suptitle(
        r"F(emb) – embedding sensitivity: empirical Lipschitz ratios (F1.1 pairs)",
        fontsize=10)
    fig.savefig(FIGURES / "emb_comparison_scatter.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Figure 2: L_hat bar chart per agent, grouped by embedding
    lhat_s = lhat.sort_values(["task", "agent"]).reset_index(drop=True)
    labels_short = [f"{r['task'][:3]}/{r['agent']}" for _, r in lhat_s.iterrows()]
    x = np.arange(len(lhat_s))
    w = 0.26
    fig, ax = plt.subplots(figsize=(11, 4.5), constrained_layout=True)
    for i, (col, label, color) in enumerate(zip(emb_cols, emb_labels, _EC)):
        ax.bar(x + (i - 1) * w, lhat_s[col], width=w, label=label,
               color=color, alpha=0.85)
    ax.axhline(1.0, **_REF)
    ax.set_xticks(x)
    ax.set_xticklabels(labels_short, rotation=35, ha="right", fontsize=8)
    ax.set_ylabel(r"$\hat{L}$ (max empirical ratio)")
    ax.set_title(r"F(emb) – $\hat{L}$ per agent: three output embeddings compared")
    ax.legend(loc="upper left", framealpha=0.9)
    fig.savefig(FIGURES / "emb_comparison_lhat_bar.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Figure 3: mean ratio by pair_type, per embedding
    summary_pt = (
        df.groupby("pair_type")[emb_cols]
        .mean()
        .sort_values("ratio_miniLM", ascending=False)
    )
    pt_x = np.arange(len(summary_pt))
    fig, ax = plt.subplots(figsize=(10, 4), constrained_layout=True)
    for i, (col, label, color) in enumerate(zip(emb_cols, emb_labels, _EC)):
        ax.bar(pt_x + (i - 1) * w, summary_pt[col], width=w, label=label,
               color=color, alpha=0.85)
    ax.axhline(1.0, **_REF)
    ax.set_xticks(pt_x)
    ax.set_xticklabels(summary_pt.index, rotation=35, ha="right", fontsize=8)
    ax.set_ylabel(r"mean ratio $\hat{r}$")
    ax.set_title(r"F(emb) – mean $\hat{r}$ by pair type: three output embeddings")
    ax.legend(loc="upper right", framealpha=0.9)
    fig.savefig(FIGURES / "emb_comparison_pairtype.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    print("\nAll figures saved.")
    print("Done.")


if __name__ == "__main__":
    main()
