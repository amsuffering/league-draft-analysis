"""Draft forecasts: two looks at the champions averaged, then corrected by what earlier forecasts got wrong: the sizes of the champion
ratings and of the pair values, SoloQ's latest shifts, and what pros' choices and their final stats say about a champion.

The two looks are the joint fit's ratings, as in the tool, and those from how games were won (how_won.py).

Why a second stage: the joint fit (joint_ratings.py) looks back and explains every game it has, so it hardly notices what goes wrong
when it looks forward. Its walk-forward forecasts do show it (forecast.py does the same for the teams). Learned before each month from
all forecasts since 2018:

- Sizes. Champion ratings deliver about 0.85 of what they promise, SoloQ pair values (soloq_stats.py) a little more than they promise.
  Champions' latest shifts in SoloQ's top lobbies (soloq_shift.py) count two to three times as much in pro games.
- Who plays a champion, and who bans it. Champions that the same players keep coming back to do worse than their results so far, and
  champions that many players have just picked up do better. So do champions that are banned by the team with second pick lately: it has
  to ban what is too strong to be left for the first pick, while the team with first pick bans counters and comfort picks. Pros and Riot react to a champion's strength before the results show it: players pick up what works in practice, and what everybody
  plays gets countered and nerfed. The weights are learned from the results of games, not from what pros pick.
- What a champion's games look like and what has changed in them lately (styles.py).

These are averages over all of a champion's players. Who plays in the game that is forecast never matters, so a draft has the same edge
for any two teams.

For forecasts of real drafts. The draft tool doesn't use it: its scorer has sizes of its own, and whether pros' choices should move a
recommendation is a decision for Arvind.

Usage:
    python -m draft_analysis.model.choices    # April 2024 to December 2025 against the older draft term (~10 min, then cached)
"""
import numpy as np
import pandas as pd

from draft_analysis.data.ingest import ROLES
from draft_analysis.model.draft_model import cached_walk, paired_bootstrap, rescale_ratings, setup, sigmoid
from draft_analysis.model.forecast import earlier_in_series
from draft_analysis.model.soloq_shift import shift_edges
from draft_analysis.model.soloq_stats import stat_pairs
from draft_analysis.model.styles import style_columns
from draft_analysis.ratings.baseline import TEST_START, WARMUP_END, log_loss
from draft_analysis.ratings.elo import player_key
from draft_analysis.ratings.margins import LEARN

PRACTICE = ("first game on it", "games on it", "career games", "played it lately")  # of the champion's players, before that day
BANS = ("banned in phase 1", "banned in phase 2", "share of its bans by the team with first pick")
WINDOWS = (365, 28)  # days. 14 and 60 instead of 28, 730 instead of 365, or four windows at once did no better on 2020-25
LATELY = 45  # days. Judgment
SHRINK = 10  # picks: an average over n of them counts n / (n + SHRINK). Judgment
# Prior sds: how far the sizes of (champions, pairs, shifts) may stray from 1, and a choice's weight from 0, per sd of the choice. Shifts: 1 is
# their size in SoloQ, and what they are in pro play wasn't known. For the choices,
# 0.005 to 0.04 all gain, on 2020-23 and on 2024-25 (draft_hunt/log.md rows 71 and 77). For the many style columns, 0.003 to 0.006 do (row 129).
SIZE_SD, CHOICE_SD, STYLE_SD = (0.3, 0.2, 1.0), 0.015, 0.004
FINISHED = pd.Timedelta(hours=3)  # a game that began less than this before a month may still have been going on


def choices(games):
    """games x 14, blue minus red, from earlier days only: PRACTICE and BANS over the past year, and the past month minus the year."""
    slots = [f"{s}_{r}_champion" for s in ("blue", "red") for r in ROLES]
    names = pd.Index(sorted(set(games[slots].stack())))
    C, sign = len(names), np.repeat([1.0, -1.0], 5)
    champ = np.stack([names.get_indexer(games[c]) for c in slots], 1)
    spot = champ * 5 + np.tile(np.arange(5), 2)
    bans = np.stack([names.get_indexer(games[f"{s}_ban{i}"]) for s in ("blue", "red") for i in range(1, 6)], 1)  # -1: none
    # Phase 1 of the team with first pick: always blue until 2025. Unknown counts as blue too (69 games of 2026)
    red_first = games.first_pick_side.fillna("").str.lower().eq("red").to_numpy()
    by_first = np.where(red_first[:, None], bans[:, 5:8], bans[:, :3])
    keys = [[player_key(i, n) for i, n in zip(games[c + "_id"], games[c])] for c in (s.replace("champion", "player") for s in slots)]
    player = pd.factorize(np.array(keys, object).T.ravel())[0].reshape(-1, 10)  # -1: unknown

    day = games.date.to_numpy().astype("datetime64[D]").astype(int)
    starts = np.r_[0, np.flatnonzero(day[1:] != day[:-1]) + 1, len(games)]
    played, last = np.zeros((player.max() + 1, C)), np.full((player.max() + 1, C), -np.inf)
    practice = np.zeros((len(games), 10, len(PRACTICE)))

    def totals(a, b):
        """Over games a to b: per champion and role its picks and their summed practice, per champion its bans, and the number of games."""
        known = player[a:b] >= 0
        at, count = spot[a:b][known], lambda x: np.bincount(x[x >= 0], minlength=C)
        picks = np.stack([np.bincount(at, v, minlength=5 * C) for v in (np.ones(len(at)), *practice[a:b][known].T)], 1)
        banned = np.stack([count(x[a:b]) for x in (bans[:, [0, 1, 2, 5, 6, 7]], bans[:, [3, 4, 8, 9]], by_first)], 1)
        return [picks, banned, b - a]

    def values(window, rows):
        picks, banned, n = window
        average = picks[:, 1:].sum(0) / max(picks[:, 0].sum(), 1)
        by_players = (picks[:, 1:] - picks[:, :1] * average) / (picks[:, :1] + SHRINK)
        often = np.log(banned[:, :2] + 0.003 * n + 1) - np.log(n + 100)
        by_bans = np.c_[often, (banned[:, 2] + 25) / (banned[:, 0] + 50)]  # 25 of 50: few bans say nothing about who bans it
        return np.c_[np.einsum("gsk,s->gk", by_players[spot[rows]], sign), np.einsum("gsk,s->gk", by_bans[champ[rows]], sign)]

    windows, since, out = [totals(0, 0) for _ in WINDOWS], [0] * len(WINDOWS), []
    for a, b in zip(starts[:-1], starts[1:]):
        for w, back in enumerate(WINDOWS):  # drop the games that are too old by now
            old = int(np.searchsorted(day, day[a] - back))
            windows[w] = [x - y for x, y in zip(windows[w], totals(since[w], old))]
            since[w] = old
        year, month = (values(w, slice(a, b)) for w in windows)
        out.append(np.c_[year, month - year])
        p, c = player[a:b], champ[a:b]
        practice[a:b] = np.stack([played[p, c] == 0, np.log1p(played[p, c]), np.log1p(played[p].sum(2)), day[a] - last[p, c] < LATELY], 2)
        known = p >= 0
        np.add.at(played, (p[known], c[known]), 1)
        last[p[known], c[known]] = day[a]
        windows = [[x + y for x, y in zip(w, totals(a, b))] for w in windows]
    return np.concatenate(out)


def corrected(parts, x, diff, side, y, date, start, sd=CHOICE_SD):
    """Sizes x parts (champion ratings, pair values, shifts) + weights x columns of x, for the months from `start` on (nan before). The weights
    for a month come from the forecasts of earlier months, next to the rating difference and the side. sd: prior sd of x's weights, one or many."""
    month = pd.DatetimeIndex(date).to_period("M")
    prior, out = np.r_[np.ones(len(parts)), np.zeros(x.shape[1] + 2)], np.full(len(y), np.nan)
    b = prior.copy()  # each month starts from the last one's weights: same answer, fewer steps
    precision = np.r_[1 / np.square(SIZE_SD), 1 / np.square(np.broadcast_to(sd, x.shape[1])), 0, 0]
    for m in np.unique(month[month >= start]):
        past, now = (date < m.start_time - FINISHED).to_numpy(), month == m
        X = np.c_[np.stack(parts, 1), x / x[past].std(0), diff, np.ones(len(y))]
        for _ in range(20):
            p = sigmoid(side[past] + X[past] @ b)
            step = np.linalg.solve((X[past] * (p * (1 - p))[:, None]).T @ X[past] + np.diag(precision), X[past].T @ (y[past] - p) - precision * (b - prior))
            b = b + step
            if np.abs(step).max() < 1e-7:
                break
        out[now] = X[now, :-2] @ b[:-2]
    return out


def draft_edges(ctx, end, use_choices=True, use_styles=True, use_shifts=True):
    """Blue's edge from the draft in logits, for the games of January 2024 to `end`, weekly refits, nan elsewhere. The forecasts of 2018
    to 2023, from before there was SoloQ data, are only there to learn from."""
    games = ctx[0]
    old, new = (cached_walk(ctx, 0.12, 40.0, 0, "W", offrole=90.0, pairs=pairs, margins=1, won=1, start=a, end=b) for pairs, a, b in ((1, LEARN[0], WARMUP_END), (2, WARMUP_END, end)))
    diff, draft, side, won = np.where(np.isfinite(new), new, old)
    k, recent = np.isfinite(diff), np.isfinite(new[0])
    pairs = np.zeros(len(games))
    pairs[recent] = stat_pairs(games[recent])
    shifts = shift_edges(games[k]) if use_shifts else np.zeros(k.sum())
    x, sd = np.zeros((k.sum(), 0)), []
    if use_choices:
        x, sd = choices(games)[k], sd + [CHOICE_SD] * 2 * len(PRACTICE + BANS)
    if use_styles:
        columns = style_columns(games[k].reset_index(drop=True), (diff + side)[k])
        x, sd = np.c_[x, columns], sd + [STYLE_SD] * columns.shape[1]
    out = np.full(len(games), np.nan)
    # `draft` has the pairs in it with the weight of its own fit, so (weight - 1) / 2 of them stays with the ratings: worth 0.00002
    out[k] = corrected([(draft - pairs + won)[k] / 2, pairs[k], shifts], x, diff[k], side[k], games.blue_win.to_numpy(float)[k], games.date[k], WARMUP_END[:7], sd)
    return out


def main():
    ctx = setup()
    games, end = ctx[0], TEST_START
    diff, old, side = np.asarray(cached_walk(ctx, 0.12, 40.0, 0, "W", start=WARMUP_END, end=end, offrole=90.0, pairs=1, margins=1))
    terms = {"ratings, SoloQ lanes and duos": old, "all SoloQ pairs, sizes": draft_edges(ctx, end, use_choices=False, use_styles=False, use_shifts=False),
             "those and shifts": draft_edges(ctx, end, use_choices=False, use_styles=False), "those, choices, styles": draft_edges(ctx, end)}
    k = np.isfinite(diff)
    y, month = games.blue_win.to_numpy(float)[k], games.date.dt.strftime("%Y-%m").to_numpy()[k]
    logits = {name: rescale_ratings(diff[k], side[k] + d[k], y, month) for name, d in terms.items()}
    alone, base = rescale_ratings(diff[k], side[k], y, month), next(iter(logits.values()))
    m, series = np.isfinite(base), np.array([rows[0] if rows else g for g, rows in enumerate(earlier_in_series(games))])[k]
    worth = log_loss(y[m], sigmoid(alone[m]))
    print(f"{m.sum()} games, April 2024 to December 2025, weekly refits. Teams and side alone: log loss {worth:.4f}")
    for name, z in logits.items():
        gain, (lo, hi), _ = paired_bootstrap(y[m], sigmoid(base[m]), sigmoid(z[m]), series[m])
        print(f"  + {name}: the draft is worth {worth - log_loss(y[m], sigmoid(z[m])):.5f}" + (f", gain {gain:+.5f} [{lo:+.5f}, {hi:+.5f}]" if z is not base else ""))


if __name__ == "__main__":
    main()
