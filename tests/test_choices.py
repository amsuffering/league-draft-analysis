"""The second stage of the draft forecasts: numbers from earlier days only, weights from earlier months only, and it finds what is planted."""
import numpy as np
import pandas as pd

from draft_analysis.data.ingest import ROLES
from draft_analysis.model.choices import BANS, PRACTICE, choices, corrected

N, K = 3000, len(PRACTICE) + len(BANS)
SIDES = ("blue", "red")


def games(seed=0):
    """15 games a day. Every player plays one role, champions belong to a role."""
    rng = np.random.default_rng(seed)
    g = pd.DataFrame({"date": pd.Timestamp("2020-01-01") + pd.to_timedelta(np.arange(N) // 15, "D"), "blue_win": rng.integers(0, 2, N), "first_pick_side": rng.choice(["Blue", "Red", None], N)})
    for s in SIDES:
        for r in ROLES:
            g[f"{s}_{r}_champion"] = [f"{r}{i}" for i in rng.integers(0, 12, N)]
            g[f"{s}_{r}_player_id"] = [f"{r}-player{i}" for i in rng.integers(0, 60, N)]
            g[f"{s}_{r}_player"] = g[f"{s}_{r}_player_id"]
        for i in range(1, 6):
            g[f"{s}_ban{i}"] = [f"{ROLES[j % 5]}{j // 5}" for j in rng.integers(0, 60, N)]
    return g


def test_uses_earlier_days_only():
    g, late = games(), slice(2000, None)
    x = choices(g)
    assert x.shape == (N, 2 * K) and np.isfinite(x).all()
    other = g.copy()
    draft = [c for c in g if "champion" in c or "player" in c or "ban" in c]
    other.loc[g.index[late], draft] = g.loc[g.index[late], draft].iloc[::-1].to_numpy()
    first_day = np.flatnonzero((g.date == g.date[2000]).to_numpy())[0]
    assert np.array_equal(choices(other)[:first_day], x[:first_day]) and not np.allclose(choices(other)[2100:], x[2100:])


def test_who_plays_doesnt_matter_and_sides_mirror():
    g = games()
    x, last = choices(g), g.index[-1]
    other = g.copy()
    other.loc[last, [c for c in g if "player" in c]] = "somebody new"
    assert np.array_equal(choices(other)[-1], x[-1])
    swap = {c: c.replace("blue", "tmp").replace("red", "blue").replace("tmp", "red") for c in g if c.startswith(SIDES) and c != "blue_win"}
    mirrored = pd.concat([g[:-1], g[-1:].rename(columns=swap)])[g.columns]
    assert np.allclose(choices(mirrored)[-1], -x[-1])
    known = g.first_pick_side.notna()
    all_mirrored = g.rename(columns=swap)[g.columns].assign(first_pick_side=g.first_pick_side.map({"Blue": "Red", "Red": "Blue"}))
    assert np.allclose(choices(all_mirrored[known]), -choices(g[known]))


def test_new_champion_of_many_players_shows():
    """In the last month, top0 only gets players who never played it before; top1 always the same one."""
    g = games()
    recent = (g.date >= g.date.max() - pd.Timedelta(days=27)).to_numpy()
    for s in SIDES:
        for champion, player in (("top0", [f"new{s}{i}" for i in range(N)]), ("top1", ["top-player1"] * N)):
            m = recent & (g[f"{s}_top_champion"] == champion).to_numpy()
            g.loc[m, f"{s}_top_player_id"] = np.array(player)[m]
    g.loc[N - 1, ["blue_top_champion", "red_top_champion"]] = ["top0", "top1"]
    for r in ROLES[1:]:
        g.loc[N - 1, f"red_{r}_champion"] = g.loc[N - 1, f"blue_{r}_champion"]
    first, games_on_it = choices(g)[-1][K:K + 2]  # month minus year
    assert first > 0.3 and games_on_it < -0.5


def test_corrected_finds_sizes_and_weights_from_earlier_months():
    rng = np.random.default_rng(0)
    n = 40000
    date = pd.Series(pd.Timestamp("2020-01-01") + pd.to_timedelta(np.sort(rng.integers(0, 730, n)), "D"))
    champions, pairs, diff, x = rng.normal(0, 0.4, n), rng.normal(0, 0.3, n), rng.normal(0, 0.8, n), rng.normal(0, 3, (n, 2))
    shifts = np.where(date >= "2021-01-01", rng.normal(0, 0.05, n), 0.0)  # known in the second year only
    edge = 0.6 * champions + 1.2 * pairs + 2.5 * shifts + 0.1 * x[:, 0] / 3
    y = (rng.random(n) < 1 / (1 + np.exp(-(0.1 + 0.8 * diff + edge)))).astype(float)
    out = corrected([champions, pairs, shifts], x, diff, np.full(n, 0.1), y, date, "2021-06")
    late = (date >= "2021-06-01").to_numpy()
    assert np.isnan(out[~late]).all() and np.corrcoef(out[late], edge[late])[0, 1] > 0.98
    assert abs(np.polyfit(out[late], edge[late], 1)[0] - 1) < 0.1
    turned = np.where(date >= "2021-07-01", 1 - y, y)
    before = late & (date < "2021-08-01").to_numpy()
    assert np.array_equal(corrected([champions, pairs, shifts], x, diff, np.full(n, 0.1), turned, date, "2021-06")[before], out[before])
