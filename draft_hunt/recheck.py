"""Recompute the README's 2026 result from the saved forecasts. Needs only numpy and pandas, takes a few seconds.

    python draft_hunt/recheck.py

test2026_forecasts.csv.gz has one row per pro game of January 2024 to October 2026, with the
forecasts test2026.py made from earlier games only. This isn't a new test: it checks the arithmetic, not how the
forecasts were made. Columns:
- month; top: 1 for the top regions and international events; series: a number shared by the games of a series
- blue_win: the result
- teams, side: blue's edge from the team ratings, and from its side and who picks first, in logits
- previous, tool, forecast: blue's edge from the draft according to the three models in the README's table, in logits

draft score = log loss without the draft - log loss with it. Raw team ratings are overconfident, so before each month
their size and a constant are learned on earlier months, as in the test (draft_model.rescale_ratings). It's written out
again here so that this file checks the package's arithmetic instead of repeating it. Intervals draw whole series, 2,000 times.
"""
from pathlib import Path

import numpy as np
import pandas as pd

MODELS = {"previous": "previous draft model", "tool": "new model the tool can use", "forecast": "also pros' choices and styles"}


def load():
    return pd.read_csv(Path(__file__).with_name("test2026_forecasts.csv.gz"))


def team_part(teams, rest, y, month):
    """a * teams + c for each month, with a and c from a logistic regression on earlier months (nan for the first three)."""
    out, x = np.full(len(y), np.nan), np.c_[teams, np.ones(len(y))]
    for m in np.unique(month)[3:]:
        past, now, b = month < m, month == m, np.zeros(2)
        for _ in range(20):  # Newton's method
            p = 1 / (1 + np.exp(-(rest[past] + x[past] @ b)))
            b += np.linalg.solve((x[past] * (p * (1 - p))[:, None]).T @ x[past], x[past].T @ (y[past] - p))
        out[now] = x[now] @ b
    return out


def scores(g):
    """The draft score of each game under each model, and whether the model called the winner ("<model> called")."""
    y, month = g.blue_win.to_numpy(float), g.month.to_numpy()

    def forecast(draft):
        rest = g.side.to_numpy() + draft
        return rest + team_part(g.teams.to_numpy(), rest, y, month)

    def loss(z):
        with np.errstate(invalid="ignore"):  # the first three months only calibrate the team ratings
            return np.logaddexp(0, np.where(y == 1, -z, z))

    alone, z = loss(forecast(0.0)), {m: forecast(g[m].to_numpy()) for m in MODELS}
    return pd.DataFrame({m: alone - loss(z[m]) for m in MODELS} | {f"{m} called": (z[m] > 0) == (y == 1) for m in MODELS})


def interval(value, series, n=2000):
    code = pd.factorize(series)[0]
    count, total = np.bincount(code), np.bincount(code, value)
    i = np.random.default_rng(0).integers(0, len(count), (n, len(count)))
    return np.quantile(total[i].sum(1) / count[i].sum(1), [.025, .975])


def main():
    g = load()
    s, year = scores(g), g.month >= "2026"
    for name, k in (("All games", year), ("Top regions and international events", year & (g.top == 1)), ("Smaller leagues", year & (g.top == 0))):
        print(f"\n{name}, January to October 2026: {k.sum():,} games")
        for m, label in MODELS.items():
            gain = (s[m] - s.previous)[k]
            low, high = interval(gain, g.series[k])
            print(f"  {label:30} calls {s[m + ' called'][k].mean():.1%} of winners, draft score {s[m][k].mean():.5f}" + (f", gain {gain.mean():+.5f} [{low:+.5f}, {high:+.5f}]" if m != "previous" else ""))


if __name__ == "__main__":
    main()
