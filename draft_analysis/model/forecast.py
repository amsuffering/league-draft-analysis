"""Game forecasts: the joint fit, corrected by what its own earlier forecasts got wrong.

Why a second stage: the joint fit (joint_ratings.py) looks back and explains every game it has, so it hardly notices what
goes wrong when it looks forward. Its walk-forward forecasts do show it. Learned from the ones before each month, since 2018:

- Newcomers. The joint fit has a newcomer curve, but by the time it fits a rookie's first games it already knows how good they
  turned out to be. Before those games it's still too optimistic: about -0.17 logits for each player with under 5 career games,
  fading to 0 by 160.
- Form. How much more dominant than forecast a team was lately (margins.py), with a half-life of two weeks. Skills in the joint
  fit move by the month.
- The series so far (same_series=True): results and margins of its earlier games, against what was forecast, and how far to trust
  the pre-series rating. Those games are over before the next draft starts, but it is same-day information that no refit has, so
  its gain is always reported separately.

All of this is about the teams. It can't change the draft tool's advice, which sets both teams equal.

Usage:
    python -m draft_analysis.model.forecast    # January 2024 to June 2025 against the current model (~10 min, then cached)
"""
import numpy as np

from draft_analysis.data.leagues import team_key
from draft_analysis.model.champions import SERIES_GAP
from draft_analysis.model.draft_model import cached_walk, paired_bootstrap, rescale_ratings, setup, sigmoid, slopes, strength_forecast
from draft_analysis.ratings.baseline import WARMUP_END, log_loss
from draft_analysis.ratings.experience import CAREER, counts, share_per_bin
from draft_analysis.ratings.margins import LEARN, margins as learn_margins

# Half-life. 14 and 45 days, and 5 to 30 games, gain 0.0003 to 0.0006 on January 2024 to June 2025. Checked after the confirmation: 7 days
# would add 0.0003 on 2019-2023 and 0.0001 on those months. Form mostly covers the games since the last weekly refit: daily refits need it less.
FORM_DAYS = 14
FORM_SHRINK = 3.0  # pseudo-games of no surprise. Judgment
REPEAT = 0.35  # each earlier game of a series tells less than the one before: the sum is divided by 1 + REPEAT x games. Judgment
RIDGE = 3.0  # penalty on the weights of the standardized features. Judgment: 47,000+ games make it nearly irrelevant
SERIES_RIDGE = 1.0


def surprise(margins, z):
    """How much more dominant blue was than the logits z forecast before the game, in units of the margin's noise."""
    out = np.full(len(z), np.nan)
    for value, a, sd in margins:
        m = np.isfinite(value) & np.isfinite(z)
        out[m] = (value[m] - a * z[m]) / sd
    return out


def team_form(games, s):
    """Blue minus red: decayed average surprise of each team's games on earlier days."""
    teams = [[team_key(i, n) for i, n in zip(games[f"{c}_team_id"], games[f"{c}_team"])] for c in ("blue", "red")]
    day = games.date.dt.floor("D").to_numpy().astype("datetime64[D]").astype(int)
    keep = 0.5 ** (1 / FORM_DAYS)
    state, out = {}, np.zeros(len(games))  # team -> (summed surprise, games, day), both decayed

    def form(team, today):
        total, n, last = state.get(team, (0.0, 0.0, today))
        w = keep ** (today - last)
        return total * w / (n * w + FORM_SHRINK)

    starts = np.r_[0, np.where(day[1:] != day[:-1])[0] + 1, len(games)]
    for a, b in zip(starts[:-1], starts[1:]):
        for g in range(a, b):
            out[g] = form(teams[0][g], day[g]) - form(teams[1][g], day[g])
        for g in range(a, b):
            if np.isfinite(s[g]):
                for team, sign in ((teams[0][g], 1), (teams[1][g], -1)):
                    if team is not None:
                        total, n, last = state.get(team, (0.0, 0.0, day[g]))
                        w = keep ** (day[g] - last)
                        state[team] = total * w + sign * s[g], n * w + 1, day[g]
    return out


def earlier_in_series(games):
    """For each game, the rows of the earlier games of its series: same teams, rising game numbers, starts within SERIES_GAP."""
    a, b = games.blue_team_id.fillna("").to_numpy(), games.red_team_id.fillna("").to_numpy()
    pair, number, date = np.where(a < b, a + b, b + a), games.game_in_series.to_numpy(), games.date.to_numpy()
    order = np.lexsort((date, pair))
    p, n, d = pair[order], number[order], date[order]
    named = (a[order] != "") & (b[order] != "")
    same = (p[1:] == p[:-1]) & (n[1:] > n[:-1]) & (d[1:] - d[:-1] < SERIES_GAP) & named[1:]
    out = [[]] * len(games)
    for rows in np.split(order, np.flatnonzero(~same) + 1):
        for i, g in enumerate(rows):
            out[g] = list(rows[:i])
    return out


def series_so_far(games, z, s, earlier):
    """From blue's side, over the earlier games of the series: result minus forecast, surprise s, and the pre-game logits z
    themselves (a negative weight means the pre-series rating counts less in later games)."""
    blue, miss = games.blue_team_id.to_numpy(), games.blue_win.to_numpy(float) - sigmoid(z)
    x = np.zeros((len(games), 3))
    for g, rows in enumerate(earlier):
        if rows:
            sign = np.where(blue[rows] == blue[g], 1.0, -1.0)
            x[g] = [np.nansum(sign * miss[rows]), np.nansum(sign * s[rows]), 0]
            x[g] /= 1 + REPEAT * len(rows)
            x[g, 2] = z[g]
    return np.nan_to_num(x)


def ridge_weights(x, y, offset, free, ridge):
    """Logistic weights of x, each scaled to sd 1 and shrunk towards 0, next to an offset and unpenalized columns `free`."""
    scale = x.std(0)
    scale[scale == 0] = 1
    X = np.c_[x / scale, free]
    penalty = np.r_[np.full(x.shape[1], ridge), np.full(free.shape[1], 1e-9)]
    b = np.zeros(X.shape[1])
    for _ in range(8):
        p = sigmoid(offset + X @ b)
        b += np.linalg.solve((X * (p * (1 - p))[:, None]).T @ X + np.diag(penalty), X.T @ (y - p) - penalty * b)
    return b[:x.shape[1]] / scale


def learned_monthly(x, y, offset, free, use, month, months, ridge):
    """x @ weights in each of `months`, with weights from the `use` games of earlier months only."""
    out = np.zeros(len(y))
    for m in months:
        past, now = use & (month < m), month == m
        out[now] = x[now] @ ridge_weights(x[past], y[past], offset[past], free[past], ridge)
    return out


def forecast(games, walk, margins, end, same_series=False):
    """Win logits for the games of April 2024 to `end`. walk: (rating, draft, side) per game from weekly walk-forward runs of the
    joint fit with margins, from LEARN[0] to `end`."""
    y, month = games.blue_win.to_numpy(float), games.date.dt.strftime("%Y-%m").to_numpy()
    have = np.isfinite(walk[0])
    rating, rest = np.nan_to_num(walk[0]), np.nan_to_num(walk[1] + walk[2])
    scored = ((games.date >= WARMUP_END) & (games.date < end)).to_numpy()
    assert have[scored].all(), "walk is missing games"
    months, one = np.unique(month[scored]), np.ones(len(y))

    # Surprises are measured against one fixed size of the ratings, learned before WARMUP_END
    old = have & (games.date < WARMUP_END).to_numpy()
    a, c = slopes(np.c_[rating, one][old], y[old], rest[old])[0]
    z = np.where(have, a * rating + rest + c, np.nan)
    s = surprise(margins, z)

    x = np.c_[5 * share_per_bin(counts(games)[0], CAREER), team_form(games, s)]
    add = learned_monthly(x, y, rest, np.c_[rating, one], have, month, months, RIDGE)
    out = np.full(len(y), np.nan)
    out[scored] = rescale_ratings(rating[scored], (rest + add)[scored], y[scored], month[scored])
    if same_series:
        earlier = earlier_in_series(games)
        later = np.array([len(r) > 0 for r in earlier])
        base = np.where(np.isfinite(out), out, np.nan_to_num(z))
        out += learned_monthly(series_so_far(games, z, s, earlier), y, base, one[:, None], have & later, month, months, SERIES_RIDGE)
    return out


def compare(ctx, end="2025-07-01"):
    """(results, series of each game, {model: win logits}) for April 2024 to `end`, weekly refits: the current model, then each step
    on top. Needs only the games from ctx once the runs are cached."""
    games = ctx[0]
    run = lambda margins, start, end: np.asarray(cached_walk(ctx, 0.12, 40.0, 0, "W", start=start, end=end, pairs=1, margins=margins))
    current, new = run(0, WARMUP_END, end), run(1, WARMUP_END, end)
    walk = np.where(np.isfinite(new), new, run(1, LEARN[0], WARMUP_END))
    margins = learn_margins(games, strength_forecast(ctx))
    m = ((games.date >= WARMUP_END) & (games.date < end)).to_numpy()
    y, month = games.blue_win.to_numpy(float), games.date.dt.strftime("%Y-%m").to_numpy()
    joint = lambda w: rescale_ratings(w[0][m], (w[1] + w[2])[m], y[m], month[m])
    out = {"current model (ratings, champions, SoloQ pairs)": joint(current), "+ margins and experience in the joint fit": joint(new),
           "+ newcomers and form learned from its forecasts": forecast(games, walk, margins, end)[m],
           "+ the series so far": forecast(games, walk, margins, end, same_series=True)[m]}
    series = np.array([rows[0] if rows else g for g, rows in enumerate(earlier_in_series(games))])[m]
    k = np.isfinite(joint(current))
    return y[m][k], series[k], {name: z[k] for name, z in out.items()}


def main():
    y, series, logits = compare(setup())
    base, *_ = logits.values()
    print(f"{len(y)} games, April 2024 to June 2025, weekly refits")
    for name, z in logits.items():
        gain, (lo, hi), _ = paired_bootstrap(y, sigmoid(base), sigmoid(z), series)
        print(f"  {name}: {log_loss(y, sigmoid(z)):.4f}" + (f", gain {gain:+.4f} [{lo:+.4f}, {hi:+.4f}]" if z is not base else ""))


if __name__ == "__main__":
    main()
