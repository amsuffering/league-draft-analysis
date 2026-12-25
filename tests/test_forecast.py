"""Margins, player experience and the second stage: nothing from a game or a later one may reach its forecast, and the numbers they are
kept for (recomputed from cached walk-forward runs, skipped without them)."""
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

from draft_analysis.data.ingest import ROLES
from draft_analysis.model import forecast as fc
from draft_analysis.model.draft_model import CACHE, paired_bootstrap, rescale_ratings, sigmoid
from draft_analysis.model.soloq_pairs import SOLOQ
from draft_analysis.paths import PROCESSED_DIR
from draft_analysis.ratings import margins as mg
from draft_analysis.ratings.baseline import log_loss
from draft_analysis.ratings.experience import CAREER, counts, share_per_bin

N, TEAMS, END = 4000, 20, "2024-12-01"


@pytest.fixture(scope="module")
def made_up():
    """2018 to 2024: 20 teams of fixed strength in best of threes, forecasts that see part of it, and margins that see more."""
    rng = np.random.default_rng(0)
    series = np.arange(N) // 3
    days = pd.Timestamp("2018-01-01") + pd.to_timedelta(np.sort(rng.integers(0, 2525, N // 3 + 1))[series], "D")
    teams = np.array([rng.choice(TEAMS, 2, replace=False) for _ in range(N // 3 + 1)])[series]
    skill = rng.normal(0, 1, TEAMS)
    true = skill[teams[:, 0]] - skill[teams[:, 1]]
    g = pd.DataFrame({"date": days + pd.to_timedelta(np.arange(N) % 3, "h"), "game_in_series": np.arange(N) % 3 + 1.0, "blue_win": (rng.random(N) < sigmoid(true)) * 1})
    for k, side in enumerate(("blue", "red")):
        g[f"{side}_team_id"] = g[f"{side}_team"] = [f"t{t:02d}" for t in teams[:, k]]
        for r in ROLES:
            g[f"{side}_{r}_player_id"] = g[f"{side}_{r}_player"] = [f"t{t:02d}{r}" for t in teams[:, k]]
            g[f"{side}_{r}_champion"] = rng.choice(list("ABCDEFGH"), N)
    walk = np.stack([0.5 * true + rng.normal(0, 0.5, N), np.zeros(N), np.zeros(N)])
    return g.sort_values("date", ignore_index=True), walk, [(0.3 * true + rng.normal(0, 0.5, N), 0.3, 0.5)], true


def test_forecasts_ignore_later_games(made_up):
    """Turn every result and margin from September 2024 on around: forecasts up to then stay the same, to the last digit."""
    g, walk, margins, _ = made_up
    later = (g.date >= "2024-09-01").to_numpy()
    changed = g.assign(blue_win=np.where(later, 1 - g.blue_win, g.blue_win))
    value, a, sd = margins[0]
    for same_series in (False, True):
        was = fc.forecast(g, walk, margins, END, same_series)
        now = fc.forecast(changed, walk, [(np.where(later, -value, value), a, sd)], END, same_series)
        before = np.isfinite(was) & ~later
        assert before.sum() > 100 and np.array_equal(was[before], now[before])
        assert not np.allclose(was[np.isfinite(was) & later], now[np.isfinite(was) & later])


def test_a_game_cannot_see_itself(made_up):
    """Changing one game's result and margin leaves its own forecast alone, and moves the next game of its series only through
    the same-series stage."""
    g, walk, margins, _ = made_up
    row = int(np.flatnonzero((g.date >= "2024-10-01") & (g.game_in_series == 1))[0])
    value, a, sd = margins[0]
    flipped = g.assign(blue_win=np.where(np.arange(N) == row, 1 - g.blue_win, g.blue_win))
    other = [(np.where(np.arange(N) == row, -value, value), a, sd)]
    for same_series in (False, True):
        was, now = fc.forecast(g, walk, margins, END, same_series), fc.forecast(flipped, walk, other, END, same_series)
        assert was[row] == now[row]
        assert (was[row + 1] == now[row + 1]) == (not same_series)


def test_second_stage_finds_what_the_joint_fit_missed(made_up):
    """The forecasts here miss half of each team's strength. Form carries some of it."""
    g, walk, margins, _ = made_up
    y, month = g.blue_win.to_numpy(float), g.date.dt.strftime("%Y-%m").to_numpy()
    m = ((g.date >= "2024-01-01") & (g.date < END)).to_numpy()
    plain = rescale_ratings(walk[0][m], np.zeros(m.sum()), y[m], month[m])
    better = fc.forecast(g, walk, margins, END)[m]
    k = np.isfinite(plain)
    assert log_loss(y[m][k], sigmoid(better[k])) < log_loss(y[m][k], sigmoid(plain[k])) - 0.005


def test_experience_counts_earlier_days_only(made_up):
    g, *_ = made_up
    career, champion = counts(g)
    first = g.game_in_series == 1
    played = pd.concat([g.blue_team, g.red_team]).value_counts()
    last = g[first].iloc[-1]
    assert career[last.name, 0] == played[last.blue_team] - (g.blue_team[last.name:].eq(last.blue_team) | g.red_team[last.name:].eq(last.blue_team)).sum()
    same_day = g.index[(g.date.dt.date == last.date.date()) & ((g.blue_team == last.blue_team) | (g.red_team == last.blue_team))]
    assert len({career[i, 0 if g.blue_team[i] == last.blue_team else 5] for i in same_day}) == 1  # game 3 doesn't count games 1 and 2
    assert (champion <= career).all()


def test_experience_flips_with_the_sides():
    count = np.array([[0, 3, 7, 50, 500, 12, 200, 90, 30, 0]], float)
    assert np.allclose(share_per_bin(count, CAREER), -share_per_bin(np.roll(count, 5, 1), CAREER))


@pytest.fixture(scope="module")
def games():
    if not (PROCESSED_DIR / "games.parquet").exists():
        pytest.skip("games.parquet not built")
    return pd.read_parquet(PROCESSED_DIR / "games.parquet")


def test_margins_learn_from_2018_to_2023_only(games):
    """Later forecasts and results don't move the mix of stats."""
    if not (PROCESSED_DIR.parent / "team_stats").exists():
        pytest.skip("team stats not built")
    rng = np.random.default_rng(0)
    old = ((games.date >= mg.LEARN[0]) & (games.date < mg.LEARN[1])).to_numpy()
    f = np.where(old, rng.normal(0, 1, len(games)) + games.blue_win, np.nan)
    for (v, a, sd), (v2, a2, sd2) in zip(mg.margins(games, f), mg.margins(games, np.where(old, f, 9.0))):
        assert (a, sd) == (a2, sd2) and np.array_equal(v, v2, equal_nan=True)
    assert (np.isfinite([v for v, _, _ in mg.margins(games, f)]).sum(0) <= 1).all()  # a game has one margin at most


def test_gains_over_the_current_model(games):
    """April 2024 to June 2025, the months the settings were chosen on. The confirmation on July to December 2025 (+0.0067 without
    and +0.0082 with the series so far, stricter settings) is in design_notes.md and isn't recomputed."""
    if not SOLOQ.exists():
        pytest.skip("SoloQ games not built")
    pairs = f"_s0.12_r40.0_pr1n{pq.ParquetFile(SOLOQ).metadata.num_rows}"
    runs = [f"W_2025-07-01{pairs}", f"W_2025-07-01{pairs}_mg1", f"W_2018-01-01_2024-01-01{pairs}_mg1", "M_2018-01-01_2024-01-01_s0.12_r40.0"]
    if not all((CACHE / f"{r}.npz").exists() for r in runs):
        pytest.skip("walk-forward runs not cached (draft_analysis.model.forecast makes them)")
    y, series, logits = fc.compare((games,))
    assert [round(log_loss(y, sigmoid(z)), 4) for z in logits.values()] == [0.5956, 0.5900, 0.5877, 0.5849]
    steps = list(logits.values())
    for worse, better in zip(steps, steps[1:]):
        assert paired_bootstrap(y, sigmoid(worse), sigmoid(better), series)[1][0] > 0
