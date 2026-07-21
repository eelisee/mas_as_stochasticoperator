"""Compare M1 (exact EMD) vs M2 (Sinkhorn) Wasserstein estimators on the
F1.1 pair set.

All data is read from cache — no Ollama calls and no import of `ot` (which
is unstable in forked/background contexts on macOS).  M1 values are taken
directly from the F1.1 CSV (already computed with the exact EMD solver).
M2 (Sinkhorn) is computed fresh using a pure-NumPy implementation.

Generation DB is loaded ONCE into memory; .npy embedding files are read
directly without loading the SentenceTransformer model.

Outputs (logs/evaluation/tables/ and logs/evaluation/figures/):
  wasserstein_estimator_comparison.csv   per-row M1/M2 distances
  wasserstein_lhat_comparison.csv        per-agent L_hat under M1 and M2
  estimator_scatter.png                  M1 vs M2 scatter per task
"""

from __future__ import annotations

import hashlib
import sqlite3
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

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
    "axes.spines.top": False,
    "axes.spines.right": False,
})

_TC = {
    "summarisation":   "#0571b0",
    "multi_hop_qa":    "#4dac26",
    "code_generation": "#ca0020",
}
import pandas as pd
import yaml
from scipy.stats import pearsonr, spearmanr

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from agents.factory import build_agent
from pair_generation import code_pairs, qa_pairs, summarisation_pairs

DATA_ROOT = Path.home() / "mas_stochoperator_data"
DB_PATH = DATA_ROOT / "cache" / "generation_cache.sqlite3"
EMB_DIR = DATA_ROOT / "cache" / "embeddings"
F1_1_CSV = DATA_ROOT / "logs" / "F1_1_role_constants.csv"
TABLES_DIR = DATA_ROOT / "logs" / "evaluation" / "tables"
FIGURES_DIR = DATA_ROOT / "logs" / "evaluation" / "figures"

EMBEDDING_MODEL = "all-MiniLM-L6-v2"
GEN_MODEL = "llama3.1:8b"
SINKHORN_EPSILON = 0.1
SINKHORN_MAX_ITER = 1000


# ---------- Pure-NumPy Sinkhorn ----------

def sinkhorn_w1(EY: np.ndarray, EYp: np.ndarray,
                epsilon: float = 0.1, max_iter: int = 1000,
                tol: float = 1e-9) -> float:
    """M2: Sinkhorn approximation of W_1 (entropic regularisation).

    Pure NumPy — no dependency on the `ot` library.
    Uses the primal Sinkhorn iteration in natural (non-log) domain, which is
    numerically stable for our embedding scale (normalised MiniLM, distances
    in [0, 2]) and epsilon=0.1.
    """
    n, m = len(EY), len(EYp)
    # Cost matrix: pairwise L2 distances
    diff = EY[:, np.newaxis, :] - EYp[np.newaxis, :, :]   # (n, m, d)
    C = np.sqrt((diff ** 2).sum(axis=-1))                  # (n, m)
    # Gibbs kernel
    K = np.exp(-C / epsilon)
    # Uniform marginals
    a = np.ones(n) / n
    b = np.ones(m) / m
    # Sinkhorn iterations
    u = np.ones(n)
    for _ in range(max_iter):
        v = b / (K.T @ u)
        u_new = a / (K @ v)
        if np.max(np.abs(u_new - u)) < tol * max(np.max(np.abs(u_new)), 1e-12):
            u = u_new
            break
        u = u_new
    v = b / (K.T @ u)
    T = u[:, None] * K * v[None, :]   # transport plan
    return float(np.sum(T * C))


# ---------- Cache helpers ----------

def gen_cache_key(model: str, prompt: str, temperature: float, seed: int) -> str:
    payload = f"{model}|{prompt}|{temperature!r}|{seed}"
    return hashlib.sha256(payload.encode()).hexdigest()


def emb_cache_key(text: str) -> str:
    return hashlib.sha256(f"{EMBEDDING_MODEL}|{text}".encode()).hexdigest()


def load_generation_cache() -> dict[str, str]:
    """Bulk-load generation cache into memory (one DB query)."""
    print("Loading generation cache from DB...", flush=True)
    conn = sqlite3.connect(DB_PATH, timeout=60)
    rows = conn.execute(
        "SELECT cache_key, output FROM generations WHERE model = ?", (GEN_MODEL,)
    ).fetchall()
    conn.close()
    cache = dict(rows)
    print(f"  {len(cache)} entries loaded.", flush=True)
    return cache


def load_embedding(text: str) -> np.ndarray | None:
    path = EMB_DIR / f"{emb_cache_key(text)}.npy"
    return np.load(path) if path.exists() else None


# ---------- Build pair lookups and prompt encoders ----------

def build_pair_lookups() -> dict[str, dict]:
    task_modules = {
        "summarisation": summarisation_pairs,
        "multi_hop_qa": qa_pairs,
        "code_generation": code_pairs,
    }
    lookups = {}
    for task, module in task_modules.items():
        pairs = module.generate_pairs()
        lookups[task] = {
            f"{p.metadata.get('base_id', i)}::{p.pair_type}": p
            for i, p in enumerate(pairs)
        }
    return lookups


def build_agent_fns() -> dict[tuple, tuple]:
    """Return (task, agent_role) -> (prompt_encode, decode) callables.

    decode is needed because the embedding cache stores the *decoded* text
    (e.g. after strip_code_fences for coder/repair_coder), not the raw DB
    output.  Applying decode before the embedding lookup avoids cache misses.
    """
    models_cfg = yaml.safe_load((PROJECT_ROOT / "configs" / "models.yaml").read_text())
    tasks_cfg = yaml.safe_load((PROJECT_ROOT / "configs" / "tasks.yaml").read_text())["tasks"]
    default_model = models_cfg["default_model"]
    fns: dict[tuple, tuple] = {}
    for task_name, task_cfg in tasks_cfg.items():
        for step in task_cfg["pipeline"]:
            role = step["role"]
            key = (task_name, role)
            if key not in fns:
                model = models_cfg.get("role_models", {}).get(role, default_model)
                agent = build_agent(role, model)
                agent.read_mask = ["z0"]
                fns[key] = (agent.prompt_encode, agent.decode)
    return fns


# ---------- Main ----------

def main() -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(F1_1_CSV)
    print(f"Loaded F1.1 CSV: {len(df)} rows", flush=True)

    gen_cache = load_generation_cache()
    pair_lookups = build_pair_lookups()
    agent_fns = build_agent_fns()
    print("Setup complete. Starting per-row computation...", flush=True)

    rows: list[dict] = []
    n = len(df)
    missing_gen = 0
    missing_emb = 0

    for idx, row in df.iterrows():
        task = row["task"]
        agent = row["agent"]
        pair_id = row["pair_id"]
        seed = int(row["seed"])
        n_samples = int(row["samples"])
        temperature = float(row["temperature"])
        d_x = float(row["input_distance"])
        w_m1 = float(row["wasserstein"])   # M1 value directly from F1.1

        pair = pair_lookups[task].get(pair_id)
        fns = agent_fns.get((task, agent))
        if pair is None or fns is None:
            print(f"  [WARN] missing pair or encoder for {pair_id}/{agent}", flush=True)
            continue

        encode, decode = fns
        prompt_x = encode({"z0": pair.x})
        prompt_xp = encode({"z0": pair.x_prime})

        outputs_x, outputs_xp = [], []
        for s in range(n_samples):
            k_x = gen_cache_key(GEN_MODEL, prompt_x, temperature, seed + s)
            k_xp = gen_cache_key(GEN_MODEL, prompt_xp, temperature, seed + 1_000_000 + s)
            ox, oxp = gen_cache.get(k_x), gen_cache.get(k_xp)
            if ox is None or oxp is None:
                missing_gen += 1
            else:
                # decode raw DB output to match what was actually embedded
                outputs_x.append(decode(ox))
                outputs_xp.append(decode(oxp))

        if len(outputs_x) < 4:
            print(f"  [WARN] <4 outputs for {pair_id}/{agent} — skip", flush=True)
            continue

        EY_list = [v for t in outputs_x if (v := load_embedding(t)) is not None]
        EYp_list = [v for t in outputs_xp if (v := load_embedding(t)) is not None]
        missing_emb += (len(outputs_x) - len(EY_list)) + (len(outputs_xp) - len(EYp_list))

        if len(EY_list) < 4 or len(EYp_list) < 4:
            print(f"  [WARN] <4 embeddings for {pair_id}/{agent} — skip", flush=True)
            continue

        EY = np.stack(EY_list)
        EYp = np.stack(EYp_list)

        w_m2 = sinkhorn_w1(EY, EYp, epsilon=SINKHORN_EPSILON, max_iter=SINKHORN_MAX_ITER)
        ratio_m1 = w_m1 / d_x if d_x > 0 else float("nan")
        ratio_m2 = w_m2 / d_x if d_x > 0 else float("nan")

        rows.append(dict(
            task=task, agent=agent, pair_id=pair_id,
            pair_type=row["pair_type"], input_distance=d_x,
            samples=len(outputs_x), w_m1=w_m1, w_m2=w_m2,
            ratio_m1=ratio_m1, ratio_m2=ratio_m2,
        ))

        if (idx + 1) % 25 == 0 or idx == 0:
            print(
                f"  [{idx+1}/{n}] {task}/{agent}/{pair_id}: "
                f"W_M1={w_m1:.4f}  W_M2={w_m2:.4f}",
                flush=True,
            )

    print(
        f"\nDone. {len(rows)} rows. "
        f"Cache misses: gen={missing_gen}, emb={missing_emb}",
        flush=True,
    )

    out = pd.DataFrame(rows)

    # Per-agent L_hat
    lhat = (
        out.groupby(["task", "agent"])
        .agg(lhat_m1=("ratio_m1", "max"), lhat_m2=("ratio_m2", "max"))
        .reset_index()
    )
    lhat["delta_pct"] = (lhat["lhat_m2"] - lhat["lhat_m1"]) / lhat["lhat_m1"] * 100

    print("\n=== L_hat: M1 (exact EMD) vs M2 (Sinkhorn) ===", flush=True)
    print(lhat.to_string(index=False), flush=True)

    # Correlations
    clean = out.dropna(subset=["w_m1", "w_m2"])
    r_p, p_p = pearsonr(clean["w_m1"], clean["w_m2"])
    r_s, p_s = spearmanr(clean["w_m1"], clean["w_m2"])
    print(f"\nPoint-wise W correlation (n={len(clean)}):", flush=True)
    print(f"  Pearson  r={r_p:.4f}  p={p_p:.2e}", flush=True)
    print(f"  Spearman ρ={r_s:.4f}  p={p_s:.2e}", flush=True)

    # Save CSVs
    row_path = TABLES_DIR / "wasserstein_estimator_comparison.csv"
    lhat_path = TABLES_DIR / "wasserstein_lhat_comparison.csv"
    out.to_csv(row_path, index=False)
    lhat.to_csv(lhat_path, index=False)
    print(f"\nSaved {len(out)} rows  -> {row_path}", flush=True)
    print(f"Saved L_hat table     -> {lhat_path}", flush=True)

    # Scatter figure
    task_order  = ["summarisation", "multi_hop_qa", "code_generation"]
    task_labels = ["Summarisation", "Multi-hop QA", "Code generation"]

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), constrained_layout=True)
    for ax, task, label in zip(axes, task_order, task_labels):
        sub = out[out["task"] == task]
        ax.scatter(sub["w_m1"], sub["w_m2"], alpha=0.6, s=16,
                   color=_TC[task], zorder=3)
        lim = max(float(sub["w_m1"].max()), float(sub["w_m2"].max())) * 1.1
        ax.plot([0, lim], [0, lim], color="#888888", ls="--", lw=0.9, zorder=2)
        ax.set_xlabel(r"$W_\mathrm{exact}$ (M1)", labelpad=2)
        ax.set_ylabel(r"$W_\mathrm{Sinkhorn}$ (M2)", labelpad=2)
        ax.set_title(label)
    fig.suptitle(
        rf"F(M2) – M1 vs.\ M2: Pearson $r = {r_p:.3f}$, Spearman $\rho = {r_s:.3f}$",
        fontsize=10,
    )
    fig_path = FIGURES_DIR / "estimator_scatter.png"
    fig.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure -> {fig_path}", flush=True)


if __name__ == "__main__":
    main()
