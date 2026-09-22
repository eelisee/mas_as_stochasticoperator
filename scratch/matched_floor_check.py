"""Matched-sample-size noise floor correction check (read-only, no model calls).

scripts/noise_floor_baseline.py mixes sample sizes: the numerator W is read
from the F1.1 CSV at S samples/side, but the split-half noise floor W0 is
measured at S/2 samples/side. Since E[W1] between two empirical measures of
the same law is monotone non-increasing in sample size, W0(S/2) > W0(S), so
the original correction subtracts too much and ratio_corrected is biased low.

This script recomputes both W and W0 at a matched sample size m = S//2 per
record, using B=20 random draws to damp subsampling variance, and compares
the resulting ratio_corrected against the original (mismatched) correction.
Everything is read from the local SQLite generation cache and the embedding
cache; no generation calls are made (ALLOW_MODEL_CALLS stays False).

Outputs (all under scratch/, nothing tracked is touched):
  scratch/matched_floor_records.csv   per-(pair, agent) record, both variants
  scratch/matched_floor_cells.csv     cell means by (task, pair_type)
  scratch/matched_floor_vs_n.csv      within-record W0(n) curve (S >= 24 only)
  console summary with the headline numbers

Usage (no model calls required):
  PYTHONPATH=. python3 scratch/matched_floor_check.py
"""
from __future__ import annotations

import os

# Must be set before "ot" (POT) or sentence-transformers/transformers is
# imported anywhere: with a system TensorFlow present, `import tensorflow`
# aborts the whole process natively (libc++abi "mutex lock failed", inside
# protobuf's static initializer / absl::Mutex) on this machine -- not a
# catchable Python exception, so POT's own `except ImportError` around its
# `import tensorflow` in ot/backend.py cannot save it. POT_BACKEND_DISABLE_TENSORFLOW
# makes POT skip that import outright. USE_TF/USE_FLAX do the same for
# transformers' auto-detection. This project only ever uses numpy/torch, so
# TF/Flax are never needed.
os.environ.setdefault("POT_BACKEND_DISABLE_TENSORFLOW", "1")
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")
os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from config import ALLOW_MODEL_CALLS
from core.embeddings import embed_batch
from core.wasserstein import compute_wasserstein
from scripts.noise_floor_baseline import (
    DB_PATH,
    F1_1_CSV,
    _fetch_outputs,
    _ro_connection,
    _split_half_wasserstein,
)

# NOTE: scripts/noise_floor_baseline.py reconstructs cache keys via
# _strip_no_think(agent.prompt_encode(...)), on the assumption that the
# cache predates the "/no_think\n" prefix being added to role prompt
# templates. That assumption no longer holds for the current cache: direct
# probing (cache_key of the RAW, unstripped prompt) matches stored rows
# exactly, while the stripped-prefix key matches nothing. So this script
# intentionally does NOT strip the prefix -- see the run report for details.

assert not ALLOW_MODEL_CALLS, "ALLOW_MODEL_CALLS must stay False for this read-only check"

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCRATCH = PROJECT_ROOT / "scratch"
SCRATCH.mkdir(exist_ok=True)

MODEL = "llama3.1:8b"
TEMPERATURE = 0.7
B = 20
SEED = 0
MIN_OUTPUTS = 8

D_STAR_REF = 0.450
RATIO_RANGE_REF = (0.04, 0.66)
PCT_BELOW_REF = 69.6

WITHIN_RECORD_NS = [4, 6, 8, 12, 16]
WITHIN_RECORD_MIN_S = 24


def _random_balanced_splits(E: np.ndarray, m: int, B: int, rng: np.random.Generator) -> float | None:
    """Mean W over B random balanced splits of size m/m drawn from E without replacement."""
    n = E.shape[0]
    if n < 2 * m or m < 1:
        return None
    vals = []
    for _ in range(B):
        idx = rng.permutation(n)
        vals.append(compute_wasserstein(E[idx[:m]], E[idx[m:2 * m]], method="exact"))
    return float(np.mean(vals))


def _matched_cross_wasserstein(
    Ex: np.ndarray, Exp: np.ndarray, m: int, B: int, rng: np.random.Generator
) -> float | None:
    """Mean W between B random size-m (no-replacement) draws from Ex and from Exp."""
    nx, nxp = Ex.shape[0], Exp.shape[0]
    if nx < m or nxp < m or m < 1:
        return None
    vals = []
    for _ in range(B):
        idx_x = rng.choice(nx, size=m, replace=False)
        idx_xp = rng.choice(nxp, size=m, replace=False)
        vals.append(compute_wasserstein(Ex[idx_x], Exp[idx_xp], method="exact"))
    return float(np.mean(vals))


def main() -> None:
    if not F1_1_CSV.exists():
        raise SystemExit(f"Missing F1.1 result CSV, expected at: {F1_1_CSV}")
    if not DB_PATH.exists():
        raise SystemExit(f"Missing generation cache, expected at: {DB_PATH}")

    from agents.factory import build_agent
    from experiments._common import get_pairs

    df = pd.read_csv(F1_1_CSV)
    conn = _ro_connection()
    rng = np.random.default_rng(SEED)

    pairs_by_task: dict[str, list] = {}

    records: list[dict] = []
    within_rows: list[dict] = []
    n_skipped_short = 0
    n_skipped_no_pair = 0
    n_skipped_no_w_matched = 0
    n_xp_too_short_for_w0 = 0
    n_regression_skipped = 0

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

        if task not in pairs_by_task:
            pairs_by_task[task] = get_pairs(task)
        pairs = pairs_by_task[task]
        p = next(
            (pp for pp in pairs
             if pp.metadata.get("base_id") == base_id and pp.pair_type == pair_type),
            None,
        )
        if p is None:
            n_skipped_no_pair += 1
            continue

        agent = build_agent(role, MODEL)
        agent.read_mask = ["z0"]
        prompt_x = agent.prompt_encode({"z0": p.x})
        prompt_xp = agent.prompt_encode({"z0": p.x_prime})

        outputs_x = _fetch_outputs(conn, MODEL, prompt_x, TEMPERATURE, pair_seed, s_final)
        outputs_xp = _fetch_outputs(conn, MODEL, prompt_xp, TEMPERATURE, pair_seed + 1_000_000, s_final)

        if len(outputs_x) < MIN_OUTPUTS or len(outputs_xp) < MIN_OUTPUTS:
            n_skipped_short += 1
            continue

        m = len(outputs_x) // 2

        Ex = embed_batch(outputs_x)
        Exp = embed_batch(outputs_xp)

        # --- original: contiguous block split at full S ---
        w0_x_contig = _split_half_wasserstein(outputs_x)
        w0_xp_contig = _split_half_wasserstein(outputs_xp)
        w0_contiguous = float(np.mean([v for v in (w0_x_contig, w0_xp_contig) if v is not None]))

        # --- matched: m per side, randomized, B draws ---
        w_matched = _matched_cross_wasserstein(Ex, Exp, m, B, rng)
        if w_matched is None:
            n_skipped_no_w_matched += 1
            continue

        w0_x_matched = _random_balanced_splits(Ex, m, B, rng)
        w0_xp_matched = _random_balanced_splits(Exp, m, B, rng)
        if w0_xp_matched is None:
            n_xp_too_short_for_w0 += 1
        w0_matched = float(np.mean([v for v in (w0_x_matched, w0_xp_matched) if v is not None]))

        d_x = float(row["input_distance"])
        w_orig = float(row["wasserstein"])
        ratio = float(row["ratio"])

        ratio_corrected_orig = (
            max(0.0, w_orig - w0_contiguous) / d_x if d_x > 1e-6 else float("inf")
        )
        ratio_corrected_matched = (
            max(0.0, w_matched - w0_matched) / d_x if d_x > 1e-6 else float("inf")
        )

        records.append(dict(
            task=task, agent=role, pair_type=pair_type, pair_id=row["pair_id"],
            samples=s_final, m=m, d_X=d_x,
            W_orig=w_orig, W_matched=w_matched,
            W0_contiguous=w0_contiguous, W0_matched=w0_matched,
            ratio=ratio,
            ratio_corrected_orig=ratio_corrected_orig,
            ratio_corrected_matched=ratio_corrected_matched,
            below_d_star_orig=d_x < w0_contiguous,
            below_d_star_matched=d_x < w0_matched,
        ))

        # --- secondary check 2: within-record W0(n) curve, S >= 24 only ---
        if s_final >= WITHIN_RECORD_MIN_S:
            for n in WITHIN_RECORD_NS:
                if n > s_final // 2:
                    continue
                w0_x_n = _random_balanced_splits(Ex, n, B, rng)
                w0_xp_n = _random_balanced_splits(Exp, n, B, rng)
                vals_n = [v for v in (w0_x_n, w0_xp_n) if v is not None]
                if not vals_n:
                    continue
                within_rows.append(dict(
                    task=task, agent=role, pair_type=pair_type, pair_id=row["pair_id"],
                    samples=s_final, n=n, w0=float(np.mean(vals_n)),
                ))

    conn.close()

    out = pd.DataFrame(records)
    print(f"Computed matched-floor records for {len(out)} (pair, agent) records.")
    print(
        f"Skipped: {n_skipped_short} (len(outputs) < {MIN_OUTPUTS} on either side), "
        f"{n_skipped_no_pair} (pair not found in get_pairs()), "
        f"{n_skipped_no_w_matched} (outputs_xp shorter than m for W_matched)."
    )
    print(f"Records where only the x-side could supply W0_matched (x' too short): {n_xp_too_short_for_w0}")

    out.to_csv(SCRATCH / "matched_floor_records.csv", index=False)

    # ================= A/B: headline console summary =================
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)

    mean_w0_orig = out.W0_contiguous.mean()
    mean_w0_matched = out.W0_matched.mean()
    print(f"\nMean W0: original(contiguous, S/2)={mean_w0_orig:.4f}  "
          f"matched(random, S/2 but B={B}-averaged)={mean_w0_matched:.4f}   "
          f"[paper reference: {D_STAR_REF:.3f}]")

    cells = (
        out.assign(
            rc_orig=out.ratio_corrected_orig.replace([np.inf], np.nan),
            rc_matched=out.ratio_corrected_matched.replace([np.inf], np.nan),
        )
        .groupby(["task", "pair_type"])
        .agg(
            n=("ratio", "size"),
            mean_ratio_corrected_orig=("rc_orig", "mean"),
            mean_ratio_corrected_matched=("rc_matched", "mean"),
        )
        .reset_index()
    )
    cells.to_csv(SCRATCH / "matched_floor_cells.csv", index=False)

    span_orig = (cells.mean_ratio_corrected_orig.min(), cells.mean_ratio_corrected_orig.max())
    span_matched = (cells.mean_ratio_corrected_matched.min(), cells.mean_ratio_corrected_matched.max())
    print(f"\nSpread of (task, pair_type) cell means of ratio_corrected:")
    print(f"  original: [{span_orig[0]:.3f}, {span_orig[1]:.3f}]   "
          f"matched: [{span_matched[0]:.3f}, {span_matched[1]:.3f}]   "
          f"[paper reference: [{RATIO_RANGE_REF[0]:.2f}, {RATIO_RANGE_REF[1]:.2f}]]")

    n_below_orig = int(out.below_d_star_orig.sum())
    n_below_matched = int(out.below_d_star_matched.sum())
    n_total = len(out)
    print(f"\nShare of records with d_X < d*:")
    print(f"  original: {n_below_orig}/{n_total} ({100*n_below_orig/n_total:.1f}%)   "
          f"matched: {n_below_matched}/{n_total} ({100*n_below_matched/n_total:.1f}%)   "
          f"[paper reference: {PCT_BELOW_REF:.1f}%]")

    crossed = cells[
        (cells.mean_ratio_corrected_matched > 1.0) & (cells.mean_ratio_corrected_orig < 1.0)
    ]
    print(f"\nCell means crossing from <1 (original) to >1 (matched): {len(crossed)} / {len(cells)}")
    if len(crossed):
        print(crossed[["task", "pair_type", "mean_ratio_corrected_orig", "mean_ratio_corrected_matched"]]
              .to_string(index=False))

    valid = out[(out.ratio_corrected_orig.replace([np.inf], np.nan).abs() > 1e-9)
                & np.isfinite(out.ratio_corrected_orig) & np.isfinite(out.ratio_corrected_matched)].copy()
    rel_change = (valid.ratio_corrected_matched - valid.ratio_corrected_orig) / valid.ratio_corrected_orig
    n_excluded_rel = len(out) - len(valid)
    print(f"\nRelative change (ratio_corrected_matched - ratio_corrected_orig) / ratio_corrected_orig:")
    print(f"  median={rel_change.median():.3f}   p90={np.percentile(rel_change, 90):.3f}   "
          f"(n={len(valid)}, excluded {n_excluded_rel} records with ratio_corrected_orig == 0 or non-finite)")

    # ================= Secondary check 1: block split vs randomized split =================
    print("\n" + "=" * 70)
    print("SECONDARY CHECK 1: contiguous block split vs. randomized balanced split")
    print("=" * 70)
    diff = out.W0_contiguous - out.W0_matched
    wstat, wp = stats.wilcoxon(out.W0_contiguous, out.W0_matched)
    print(f"  mean(W0_contiguous)={out.W0_contiguous.mean():.4f}   mean(W0_matched)={out.W0_matched.mean():.4f}")
    print(f"  median(W0_contiguous)={out.W0_contiguous.median():.4f}   median(W0_matched)={out.W0_matched.median():.4f}")
    print(f"  paired diff (contiguous - matched): mean={diff.mean():.4f}  median={diff.median():.4f}")
    print(f"  Wilcoxon signed-rank: W={wstat:.1f}  p={wp:.3g}")
    if diff.median() > 0 and wp < 0.05:
        print("  -> randomized split floor is significantly lower: consistent with generation-order drift "
              "inflating the contiguous block-split floor.")
    elif diff.median() < 0 and wp < 0.05:
        print("  -> randomized split floor is significantly higher than the contiguous split.")
    else:
        print("  -> no significant systematic difference between contiguous and randomized splits.")

    # ================= Secondary check 2: within-record W0(n) curve =================
    print("\n" + "=" * 70)
    print("SECONDARY CHECK 2: within-record W0(n) curve (S >= 24 only)")
    print("=" * 70)
    within = pd.DataFrame(within_rows)
    within.to_csv(SCRATCH / "matched_floor_vs_n.csv", index=False)

    if within.empty:
        print("  No records with S >= 24; nothing to report.")
    else:
        by_n = within.groupby("n")["w0"].agg(n_records="count", mean_w0="mean", std_w0="std").reset_index()
        print("\n  Mean W0 by n:")
        print("  " + by_n.to_string(index=False).replace("\n", "\n  "))

        slopes = []
        for rec_id, g in within.groupby(["task", "agent", "pair_type", "pair_id"]):
            g = g[g.w0 > 0]
            if g["n"].nunique() < 2:
                n_regression_skipped += 1
                continue
            slope, intercept, r, p, se = stats.linregress(np.log(g["n"]), np.log(g["w0"]))
            slopes.append(slope)

        slopes = np.array(slopes)
        if len(slopes):
            q25, q50, q75 = np.percentile(slopes, [25, 50, 75])
            frac_neg = float(np.mean(slopes < 0))
            print(f"\n  Per-record OLS slope of log(W0) on log(n): n_records={len(slopes)} "
                  f"(regression skipped for {n_regression_skipped} records with < 2 usable n-points)")
            print(f"  median slope={q50:.3f}   IQR=[{q25:.3f}, {q75:.3f}]   "
                  f"fraction with negative slope={frac_neg:.3f}")
        else:
            print("  No record had >= 2 usable n-points for a regression.")

    print(f"\nWrote scratch/matched_floor_records.csv, scratch/matched_floor_cells.csv, "
          f"scratch/matched_floor_vs_n.csv to {SCRATCH}")


if __name__ == "__main__":
    main()
