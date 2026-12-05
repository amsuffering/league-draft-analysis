"""Why do positive table strengths under-deliver in later games (next_patch.py: ~0.75x above 0, ~1.1x below)?

Three candidate causes, each predicting a different pattern. Positive and negative picks get separate coefficients
inside every split, all on 2024-25 (tune period), so 2026 stays untouched:
- Prior shape: if strong outliers are rarer than weak ones, the Gaussian prior under-shrinks positive estimates.
  Shrinkage only matters where data is thin, so the shortfall should sit in low-coverage picks, and well-covered
  strong picks should come out ~1.
- Stale strength (nerfs): the fit carries a champion's strength forward with a 40-patch memory. If strong
  champions get nerfed, the shortfall should grow with patches between the fit's last data and the game.
- Selection / counterpicks: a strong champion that gets through bans may be one the opponent is ready for. The
  shortfall should sit in picks whose lane opponent was picked after them (counterpicked), not those picked last.

Usage:
    python -m draft_analysis.analysis.top_causes
Run time: ~1 min.
"""
import numpy as np
import pandas as pd

from draft_analysis.model.champions import counterpick_order, patch_ranks
from draft_analysis.data.ingest import ROLES
from draft_analysis.analysis.next_patch import PERIODS, report
from draft_analysis.paths import PROCESSED_DIR
from draft_analysis.engine.scorer import Scorer
from draft_analysis.engine.strength_table import load_fit, load_table


def pick_features(games, rows):
    """(n, 2, 5) per pick: table strength, coverage, patches since the fit's latest patch; counterpick (+1 = this
    team picked its laner after the enemy laner, -1 = the enemy did, 0 = unknown)."""
    month = games.date.dt.strftime("%Y-%m-01").to_numpy()
    rank = patch_ranks(games)
    s, cov, gap = (np.zeros((len(rows), 2, 5)) for _ in range(3))
    for (m, p), i in pd.Series(np.arange(len(rows))).groupby([month[rows], games.patch.to_numpy()[rows]]):
        i = i.to_numpy()
        t, side = load_table(m, p, games)
        sc = Scorer(t, side, kappa=0, scale=(1, 1))
        gap[i] = (rank[rows[i]] - rank[:load_fit(m)[3]].max())[:, None, None]
        for k, side_name in enumerate(("blue", "red")):
            ids = np.array([sc.ids(c) for c in games[[f"{side_name}_{r}_champion" for r in ROLES]].to_numpy()[rows[i]]])
            s[i, k] = sc.strength[ids, np.arange(5)]
            cov[i, k] = sc.coverage[ids, np.arange(5)]
    cp = counterpick_order(games)[rows]
    return s, cov, gap, np.stack([cp, -cp], 1)


def main():
    games = pd.read_parquet(PROCESSED_DIR / "games.parquet")
    start, end, wf_name = PERIODS["tune"]
    rows = np.where(((games.date >= start) & (games.date < end) & games.patch.notna()).to_numpy())[0]
    s, cov, gap, cp = pick_features(games, rows)
    wf = np.load(PROCESSED_DIR.parent / "walk_forward" / f"{wf_name}.npz")["out"]
    offset = np.nan_to_num(wf[0][rows]) + wf[2][rows]
    y = games.blue_win.to_numpy()[rows].astype(float)
    a, b = games.blue_team_id.fillna("").to_numpy()[rows], games.red_team_id.fillna("").to_numpy()[rows]
    series = pd.factorize(games.date.dt.date.astype(str).to_numpy()[rows] + np.where(a < b, a + b, b + a))[0]
    sign = np.where(s > 0, "+", "-")
    lo, hi = np.percentile(cov[s > 0], [33.3, 66.7])
    print(f"2024-25, {len(rows)} games. Coefficient = realized / predicted strength in games after the fit.")
    print(f"Coverage terciles of positive picks: {lo:.0f}, {hi:.0f} recency-weighted games")
    cov_level = np.where(cov < lo, "1 low", np.where(cov < hi, "2 mid", "3 high"))
    report("Prior shape: by coverage", np.char.add(np.char.add(sign, " cov "), cov_level), s, y, offset, series)
    gap_level = np.where(gap <= 0, "0 same patch", np.where(gap == 1, "1 patch on", "2+ patches on"))
    report("Stale strength: patches past the fit's latest patch", np.char.add(np.char.add(sign, " "), gap_level), s, y, offset, series)
    cp_level = np.where(cp > 0, "had the counter", np.where(cp < 0, "counterpicked", "order unknown"))
    report("Selection: lane counterpick", np.char.add(np.char.add(sign, " "), cp_level), s, y, offset, series)


if __name__ == "__main__":
    main()
