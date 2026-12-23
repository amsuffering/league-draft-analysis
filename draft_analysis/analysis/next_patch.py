"""Next-patch check: do the champion-roles the strength table rates high (or low) deliver in games played after the fit?

The solver keeps recommending the top of each role (Rell, Ashe, Ornn, Qiyana on 16.20) and rates some pro staples
low (Jhin, Pantheon, Jayce). If those extremes are noise or a selection effect, they should under-deliver in the
games that follow. For each 2026 month: the table from the fit before the month, on each game's patch (κ = 0,
off-role included), and the month's games, which that fit never saw.

Test: logistic regression of the result with the walk-forward rating diff + side as a fixed offset, and one
coefficient per strength bucket on blue-minus-red summed predicted strength of the picks in that bucket. A
coefficient of 1 means the bucket's strengths are right on average; below 1, they are overstated; 0, worthless.
Intervals: bootstrap by series (same teams, same day).

Usage:
    python -m draft_analysis.analysis.next_patch [--period tune]   # 2026 (default) or 2024-25
Run time: ~1 min.
"""
import argparse

import numpy as np
import pandas as pd

from draft_analysis.data.ingest import ROLES
from draft_analysis.paths import PROCESSED_DIR, versioned
from draft_analysis.ratings.baseline import TEST_END, TEST_START, WARMUP_END
from draft_analysis.model.champions import patch_ranks
from draft_analysis.engine.scorer import Scorer
from draft_analysis.engine.strength_table import load_fit, load_table

BUCKETS = (-np.inf, -0.08, -0.03, 0.03, 0.08, np.inf)  # logits; ~0.04 logits = 1 point of win probability
TOP = 5  # the solver's favourites: the top 5 eligible champion-roles of each role on the patch


def logit_fit(X, y, offset, iters=25):
    """Logistic regression with a fixed offset and no intercept, by Newton's method."""
    b = np.zeros(X.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(offset + X @ b)))
        step = np.linalg.solve(X.T @ (X * (p * (1 - p))[:, None]) + 1e-9 * np.eye(len(b)), X.T @ (y - p))
        b += step
        if np.abs(step).max() < 1e-8:
            break
    return b


def picks(games, start, end):
    """Per game from start to end: predicted strength (κ = 0) of each pick, its bucket, whether it's a top-TOP of its role,
    and whether the game's patch was unseen at the fit cut. Returns (game rows, strengths (n, 2, 5), top flags)."""
    keep = (games.date >= start) & (games.date < end) & games.patch.notna()
    rows = np.where(keep.to_numpy())[0]
    month = games.date.dt.strftime("%Y-%m-01").to_numpy()
    s = np.zeros((len(rows), 2, 5))
    top = np.zeros((len(rows), 2, 5), bool)
    new_patch = np.zeros(len(rows), bool)
    rank = patch_ranks(games)
    for (m, p), i in pd.Series(np.arange(len(rows))).groupby([month[rows], games.patch.to_numpy()[rows]]):
        i = i.to_numpy()
        t, side = load_table(m, p, games)
        sc = Scorer(t, side, kappa=0)
        ranked = np.where(sc.eligible, sc.strength, -np.inf)
        is_top = ranked >= -np.sort(-ranked, axis=0)[TOP - 1]
        n_train = load_fit(m)[3]
        new_patch[i] = rank[rows[i]] > rank[:n_train].max()
        for k, side_name in enumerate(("blue", "red")):
            ids = np.array([sc.ids(c) for c in games[[f"{side_name}_{r}_champion" for r in ROLES]].to_numpy()[rows[i]]])
            s[i, k] = sc.strength[ids, np.arange(5)]
            top[i, k] = is_top[ids, np.arange(5)]
    return rows, s, top, new_patch


def report(label, groups, s, y, offset, series, n_boot=500, seed=0):
    """groups: (n, 2, 5) int group per pick. One coefficient per group on blue - red summed strength."""
    names = sorted(set(groups.ravel()), key=lambda g: s[groups == g].mean())
    X = np.stack([(s[:, 0] * (groups[:, 0] == g)).sum(1) - (s[:, 1] * (groups[:, 1] == g)).sum(1) for g in names], 1)
    b = logit_fit(X, y, offset)
    idx = [np.where(series == u)[0] for u in np.unique(series)]
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(n_boot):
        pick = np.concatenate([idx[j] for j in rng.integers(0, len(idx), len(idx))])
        boot.append(logit_fit(X[pick], y[pick], offset[pick]))
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    print(f"\n{label} ({len(y)} games)")
    print(f"  {'group':22s} {'picks':>6s} {'mean strength':>14s} {'coefficient':>12s} {'95% interval':>18s}")
    for j, g in enumerate(names):
        sel = groups == g
        print(f"  {g:22s} {sel.sum():6d} {s[sel].mean():+14.3f} {b[j]:12.2f}   [{lo[j]:5.2f}, {hi[j]:5.2f}]")


PERIODS = {"test": (TEST_START, TEST_END, "D_all_s0.12_r40.0"),  # daily walk-forward refits
           "tune": (WARMUP_END, TEST_START, "W_2026-01-01_s0.12_r40.0")}  # weekly refits, draft_model tune


def setup(games, period):
    """Picks plus the fixed offset (walk-forward rating diff + side), results and series ids for a period."""
    start, end, wf_name = PERIODS[period]
    rows, s, top, new_patch = picks(games, start, end)
    wf = np.load(versioned("walk_forward") / f"{wf_name}.npz")["out"]  # (rating diff, draft, side)
    offset = np.nan_to_num(wf[0][rows]) + wf[2][rows]
    y = games.blue_win.to_numpy()[rows].astype(float)
    a, b = games.blue_team_id.fillna("").to_numpy()[rows], games.red_team_id.fillna("").to_numpy()[rows]
    series = pd.factorize(games.date.dt.date.astype(str).to_numpy()[rows] + np.where(a < b, a + b, b + a))[0]
    return s, top, new_patch, offset, y, series


def main():
    parser = argparse.ArgumentParser(description="Next-patch check of the strength table's extremes.")
    parser.add_argument("--period", choices=PERIODS, default="test", help="test = 2026, tune = 2024-25")
    args = parser.parse_args()
    games = pd.read_parquet(PROCESSED_DIR / "games.parquet")
    s, top, new_patch, offset, y, series = setup(games, args.period)
    edges = [f"{lo:+.2f}" if np.isfinite(lo) else "" for lo in BUCKETS]
    labels = np.array([f"{edges[k] or '-inf'} to {edges[k + 1] or '+inf'}" for k in range(len(BUCKETS) - 1)])
    buckets = labels[np.digitize(s, BUCKETS[1:-1])]
    print("Coefficient = realized / predicted effect of the table's strengths in games after the fit (1 = right, 0 = worthless).")
    report("All picks: one coefficient overall", np.full(s.shape, "all"), s, y, offset, series)
    report("By predicted strength", buckets, s, y, offset, series)
    report("By sign", np.where(s > 0, "above 0", "below 0"), s, y, offset, series)
    report(f"The solver's favourites (top {TOP} eligible per role on the patch) vs the rest",
           np.where(top, f"top {TOP} of role", "rest"), s, y, offset, series)
    m = new_patch
    report("Patches with no games before the fit (pure forecast), by predicted strength", buckets[m], s[m], y[m], offset[m], series[m])


if __name__ == "__main__":
    main()
