"""Which champions have just become stronger or weaker: their results in SoloQ's top lobbies over the last weeks, against their usual ones.

Why: pro results tell a champion's strength only slowly (the ratings look back over 40 patches), and what they miss are shifts that come
and go within weeks. SoloQ sees those early, but only at the top of the ladder: how a champion does in lobbies below about Master says
nothing about pro play, however many games there are, and neither does its usual strength in SoloQ. A shift in the top lobbies carries
over, and counts for more in pro games than in SoloQ. Gains and checks: design_notes.md and draft_hunt/log.md, rows 156 to 167.

Steps, for the SoloQ games before a cut:
1. Every game is read as the average of four numbers, blue minus red: result, gold, towers, kills. They say more than the result alone.
2. A champion's usual strength in a role, and how it grows with the players' rank, from all games.
3. What the top lobbies of the last weeks leave over, per champion and role, shrunk towards 0.

One number per champion and role, in logits as in SoloQ. How much of it counts in pro games is learned from pro results (choices.py;
SIZE for the draft tool).

As-of: a month uses SoloQ games that began at least 3 hours before its first day. The ranks are those of the players when the crawler
saw them (soloq_ingest.py), not on the day of the game.

Usage:
    python -m draft_analysis.model.soloq_shift    # fit the missing monthly tables (~10 s each) and show the newest one
"""
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import scipy.sparse as sp

from draft_analysis.data.ingest import ROLES
from draft_analysis.model.soloq_pairs import CHAMPS, FIRST_MONTH, SOLOQ
from draft_analysis.model.soloq_stats import STATS_DIR, TEAM, stats_path
from draft_analysis.paths import PROCESSED_DIR

READ = ("win", "gold", "towers", "kills")
PER_LOGIT = 0.56  # how far their average moves, in sds of a game, when a champion's chance to win moves by one logit (SoloQ of 2025, row 167)
UNKNOWN = 900  # rank score of a player who isn't on the crawler's lists: Diamond I, just below them
TOP = (1000, 1600)  # a lobby counts from 0 to fully between these mean rank scores (Master is 1200). The edges are a judgment: what is
# below adds nothing, and 1200 or 1900 as a sharp edge do as well (rows 158 and 161)
HALF_LIFE = 28  # days. 3 to 6 weeks predict SoloQ's next month best, half a year does no better than nothing (row 161)
LEVEL_SD, SLOPE_SD = 0.12, 0.023  # usual strength, and what 760 points of rank add to it: spread over champions in SoloQ (logits)
SHIFT_SD = 0.03  # with it, shifts come true at their size in SoloQ's next month (1.03 +- 0.12)
RANK = 1200, 760  # rank score at the centre, and per unit
SHORTEST = 900  # seconds. Shorter games are surrenders
SIZE = 2.4  # what a shift counts in pro games, for the draft tool: as choices.py had learned it by the end of 2025, starting from 1 +- 1 (on its
# own, 2025 says 3.2 +- 0.8). Look again once 2026 has been tested, or when the tables' settings change


def rank_weight(elo, known):
    """How much a lobby counts, from its known players' mean rank score and their number."""
    score = (elo * known + UNKNOWN * (10 - known)) / 10
    return np.clip((score - TOP[0]) / (TOP[1] - TOP[0]), 0, 1)


def shift_table(spots, stats, rank, weight, days, size):
    """Shift per spot (champion and role) in logits, and the top games behind it. spots: games x 10, blue first; stats: games x READ, blue
    minus red; weight: rank_weight; days: from the game to the cut."""
    n, sign = len(spots), np.repeat([1.0, -1.0], 5)
    picks = sp.csr_matrix((np.tile(sign, n), (np.repeat(np.arange(n), 10), spots.ravel())), (n, size))
    v = (stats / stats.std(0)).mean(1)

    def ridge(X, v, w, sds):
        A = PER_LOGIT ** 2 / v.var() * (X.T @ X.multiply(w[:, None])).toarray() + np.diag(sds ** -2)
        return np.linalg.solve(A, PER_LOGIT / v.var() * (X.T @ (w * v)))

    one = np.ones((n, 1))
    X = sp.hstack([picks, picks.multiply(rank[:, None]), one]).tocsr()
    left = v - PER_LOGIT * (X @ ridge(X, v, one[:, 0], np.r_[np.full(size, LEVEL_SD), np.full(size, SLOPE_SD), 10.0]))
    w = weight * 0.5 ** (days / HALF_LIFE)
    top = w > 0.001
    shift = ridge(sp.hstack([picks[top], one[top]]).tocsr(), left[top], w[top], np.r_[np.full(size, SHIFT_SD), 10.0])[:-1]
    return shift, np.bincount(spots[top].ravel(), np.repeat(w[top], 10), size)


def table_path(cut):
    return STATS_DIR / f"shifts_n{pq.ParquetFile(SOLOQ).metadata.num_rows}" / f"{cut or 'all'}.parquet"


def fit_tables(cuts):
    """Fit and save the tables for these cuts (None = all SoloQ games)."""
    if not cuts:
        return
    games = pd.read_parquet(SOLOQ, columns=["date", "duration_s", "elo", "elo_n"] + CHAMPS)
    stats = np.load(stats_path("team"), mmap_mode="r")[:, [TEAM.index(s) for s in READ]]
    ok = np.isfinite(stats[:, 0]) & (games.duration_s >= SHORTEST).to_numpy() & games.elo.notna().to_numpy()
    games, stats = games[ok], stats[ok]
    names = np.array(sorted(set(games[CHAMPS].to_numpy().ravel())))
    spots = np.stack([np.searchsorted(names, games[c].to_numpy().astype(str)) for c in CHAMPS], 1) * 5 + np.tile(np.arange(5), 2)
    rank, weight = np.clip((games.elo.to_numpy() - RANK[0]) / RANK[1], -2, 3), rank_weight(games.elo.to_numpy(), games.elo_n.to_numpy())
    table_path(None).parent.mkdir(parents=True, exist_ok=True)
    for cut in cuts:
        end = games.date.max() if cut is None else pd.Timestamp(cut) - pd.Timedelta(hours=3)
        n = int(games.date.searchsorted(end, side="right" if cut is None else "left"))
        shift, count = shift_table(spots[:n], stats[:n], rank[:n], weight[:n], ((end - games.date[:n]) / pd.Timedelta(days=1)).to_numpy(), 5 * len(names))
        t = pd.DataFrame({"champion": np.repeat(names, 5), "role": np.tile(ROLES, len(names)), "shift": shift, "games": count})
        t[t.games > 0].to_parquet(table_path(cut), index=False)


def load_table(cut=None):
    """Shifts from SoloQ games before `cut` (None = all). Empty before the first SoloQ month."""
    if cut and cut < FIRST_MONTH:
        return pd.DataFrame({"champion": [], "role": [], "shift": [], "games": []}).astype({"champion": str, "role": str})
    if not table_path(cut).exists():
        fit_tables([cut])
    return pd.read_parquet(table_path(cut))


def shift_values(games, table):
    """Per pro game, blue minus red: the shifts of its ten champions."""
    by_role = {r: t.set_index("champion")["shift"] for r, t in table.groupby("role")}
    team = lambda s: sum(games[f"{s}_{r}_champion"].map(by_role[r]).fillna(0).to_numpy() for r in by_role)
    return team("blue") - team("red") if by_role else np.zeros(len(games))


def shift_edges(games):
    """shift_values from the SoloQ games before each game's month. 0 before 2025."""
    month = games.date.dt.strftime("%Y-%m-01")
    cuts = sorted(set(month[month >= FIRST_MONTH]))
    fit_tables([c for c in cuts if not table_path(c).exists()])
    out = np.zeros(len(games))
    for cut in cuts:
        m = (month == cut).to_numpy()
        out[m] = shift_values(games[m], load_table(cut))
    return out


def main():
    games = pd.read_parquet(PROCESSED_DIR / "games.parquet", columns=["date"])
    months = sorted(set(games.date.dt.strftime("%Y-%m-01")[games.date >= FIRST_MONTH]))
    fit_tables([c for c in [*months, None] if not table_path(c).exists()])
    t = load_table().sort_values("shift", ascending=False)
    print("SoloQ's top lobbies now, against the champion's usual results (logits in SoloQ, 0.04 ~ 1 win% point)")
    print(pd.concat([t.head(12), t.tail(12)]).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
