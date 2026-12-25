"""Checks for rules that used to live as prose in CLAUDE.md. A failing test here means a rule broke, so fix the
code or data, not the test. The data checks skip when data/processed/games.parquet hasn't been built."""
import re

import numpy as np
import pandas as pd
import pytest

from draft_analysis import paths
from draft_analysis.data.ingest import ROLES
from draft_analysis.data.leagues import home_leagues, tier1_leagues
from draft_analysis.engine.scorer import data_label
from draft_analysis.engine.search import ORDER, State
from draft_analysis.engine.strength_table import recent_share
from draft_analysis.model.champions import PICK_POSITION, fearless_locks
from draft_analysis.paths import PROCESSED_DIR
from draft_analysis.ratings.baseline import in_test

GAMES = PROCESSED_DIR / "games.parquet"


def test_draft_order():
    """Standard order relative to the first-pick team F and the other team S (not blue/red)."""
    want = "FbSbFbSbFbSb FpSpSpFpFpSp SbFbSbFb SpFpFpSp".replace(" ", "")
    assert "".join(t + k[0] for t, k in ORDER) == want
    picks = [t for t, k in ORDER if k == "pick"]
    for t in "FS":
        assert PICK_POSITION[t] == tuple(i + 1 for i, x in enumerate(picks) if x == t)


@pytest.fixture(scope="module")
def games():
    if not GAMES.exists():
        pytest.skip("games.parquet not built")
    return pd.read_parquet(GAMES)


def test_sorted_by_date(games):
    """Walk-forward fits train on the first n rows, so row order must be time order."""
    assert games.date.is_monotonic_increasing


def test_patch_is_string(games):
    """'13.10' != '13.1': a float patch silently merges patches."""
    assert games.patch.dropna().map(type).eq(str).all()
    assert games.patch.dropna().str.fullmatch(r"\d+\.\d\d").all()


def test_no_champion_both_banned_and_picked(games):
    bans = games[[f"{s}_ban{i}" for s in ("blue", "red") for i in range(1, 6)]].to_numpy()
    picks = games[[f"{s}_{r}_champion" for s in ("blue", "red") for r in ROLES]].to_numpy()
    clash = (bans[:, :, None] == picks[:, None, :]) & pd.notna(bans)[:, :, None]
    assert not clash.any()


def test_five_distinct_picks_per_team(games):
    """Champions per role are always present. Mirror picks across teams are real (Demacia Cup, MSC 2020)."""
    for s in ("blue", "red"):
        picks = games[[f"{s}_{r}_champion" for r in ROLES]]
        assert picks.notna().all().all()
        ordered = np.sort(picks.to_numpy(str), axis=1)
        assert (ordered[:, 1:] != ordered[:, :-1]).all()


def test_missing_players_stored_empty(games):
    """Oracle's Elixir's 'MISSING' shares one fake id across many people."""
    cols = [f"{s}_{r}_player" for s in ("blue", "red") for r in ROLES]
    assert not games[cols].isin(["MISSING"]).any().any()


def test_first_pick_side_values(games):
    assert set(games.first_pick_side.dropna().unique()) <= {"Blue", "Red"}


def test_first_pick_is_not_side(games):
    """Always blue through 2025, red in ~30% of 2026 games: rebuild draft orders from first_pick_side (search.ORDER).
    Having first pick doesn't matter once side is known."""
    red_first = games.first_pick_side == "Red"
    assert not red_first[games.date < "2026"].any()
    g = games[in_test(games)]
    assert 0.2 < (g.first_pick_side == "Red").mean() < 0.4
    assert g.groupby("first_pick_side").blue_win.mean().between(0.52, 0.55).all()


def test_pick_order_gaps(games):
    """17% of games lack pick order: all of 2016, 8-22% a year in 2017-2024, under 1% since. Roles are never missing."""
    has = games[[f"{s}_pick{i}" for s in ("blue", "red") for i in range(1, 6)]].notna().all(axis=1)
    by_year = has.groupby(games.date.dt.year).mean()
    assert by_year[2016] == 0 and by_year.loc[2017:2024].between(0.75, 0.95).all() and (by_year.loc[2025:] > 0.98).all()


def test_season_is_not_the_year(games):
    """Fall qualifiers count toward the next season, so anything time-based uses `date`; no module reads `season`."""
    assert (games.season == games.date.dt.year + 1).any()
    code = {p.name: p.read_text() for p in (paths.DATA_DIR.parent / "draft_analysis").rglob("*.py")}
    assert [name for name, text in code.items() if re.search(r"\.season\b|[\"']season[\"']", text)] == ["ingest.py"]


def test_players_and_teams_are_keyed_by_id(games):
    """Hundreds of player names belong to several people. A team id has one name, and academy teams have their own."""
    both = lambda cols: pd.concat([games[[c, f"{c}_id"]].set_axis(["name", "id"], axis=1) for c in cols]).dropna().drop_duplicates()
    players, teams = both([f"{s}_{r}_player" for s in ("blue", "red") for r in ROLES]), both(["blue_team", "red_team"])
    assert (players.groupby("name").id.nunique() > 1).sum() > 100
    assert teams.id.is_unique
    assert teams[teams.name.isin(["T1", "T1 Esports Academy"])].id.nunique() == 2


def test_fearless_is_detected(games):
    """Oracle's Elixir has no fearless flag. Every major-league series is fearless from 2025, almost none was before."""
    later = games.assign(locked=[len(x) > 0 for x in fearless_locks(games)])[games.game_in_series > 1]
    later = later[later.league.isin(["LCK", "LPL", "LEC"])]
    year = later.date.dt.year
    assert later.locked[year >= 2025].mean() > 0.98 and later.locked[year == 2024].mean() < 0.03


def test_fearless_series_can_cross_midnight():
    """Games 1-3 of one series, then a new series of the same teams the next evening."""
    games = pd.DataFrame({"date": pd.to_datetime(["2026-10-29 22:38", "2026-10-29 23:26", "2026-10-30 00:24", "2026-10-30 22:00"]),
                          "game_in_series": [1, 2, 3, 1], "blue_team_id": ["a", "b", "a", "a"], "red_team_id": ["b", "a", "b", "b"]})
    played = np.array([[f"C{g}{i}" for i in range(10)] for g in range(4)])
    games[[f"{s}_{r}_champion" for s in ("blue", "red") for r in ROLES]] = played
    locks = fearless_locks(games)
    assert [len(x) for x in locks] == [0, 10, 20, 0]
    assert locks[2] == set(played[:2].ravel())


def test_fearless_locks_count_as_bans():
    st = State("blue", {"blue": [0], "red": [1]}, [2], frozenset({3}))
    assert st.draft().available(6).tolist() == [4, 5]


def test_tier_1_leagues(games):
    """Tier 1 = has sent teams to Worlds, MSI or First Stand. EWC would let in LFL, which it has invited."""
    tier1 = tier1_leagues(games, home_leagues(games))
    assert {"LCK", "LPL", "LEC", "LCS", "LCP", "CBLOL"} <= tier1 and not {"LFL", "LCKC", "LDL", "NACL"} & tier1


def test_blue_side_rate(games):
    """Blue wins ~53% every year; far off means the label or sides got flipped somewhere."""
    rate = games.groupby(games.date.dt.year).blue_win.mean()
    assert rate.between(0.50, 0.57).all(), rate


def test_test_window_is_closed():
    """New games must not join the 2026 test set (the bar in test_results.py is on games before TEST_END)."""
    dates = pd.to_datetime(["2025-12-31 23:00", "2026-01-01 00:00", "2026-10-30 23:59", "2026-10-31 00:00", "2027-02-01 00:00"])
    assert in_test(pd.DataFrame({"date": dates})).tolist() == [False, True, True, False, False]


def test_caches_follow_the_data(tmp_path, monkeypatch):
    """Cached fits are positional, so a changed games.parquet must point to a new cache folder."""
    monkeypatch.setattr(paths, "PROCESSED_DIR", tmp_path)
    seen = [paths.versioned("strength")]
    for content in (b"games", b"games + 1"):
        (tmp_path / "games.parquet").write_bytes(content)
        seen.append(paths.versioned("strength"))
    assert len(set(seen)) == 3
    assert paths.versioned("strength") == seen[-1]


def test_data_label():
    label = lambda coverage, recent: data_label(np.float64(coverage), np.float64(recent))
    assert [label(500, 0.2), label(50, 0.2), label(500, 0.01), label(50, 0.01)] == ["", "little data", "rare lately", "little data, rare lately"]


def test_recent_share_counts_bans_but_not_old_games(games):
    """The "rare lately" label: picks in the role plus the role's part of the bans, over the last 90 days' games."""
    end = games.date.max() + pd.Timedelta(days=1)
    g = games[games.date >= end - pd.Timedelta(days=90)]
    c = g.blue_mid_champion.mode()[0]
    bans = [f"{s}_ban{i}" for s in ("blue", "red") for i in range(1, 6)]
    banned = (g[bans] == c).any(axis=1).sum()
    picks = {r: ((g[f"blue_{r}_champion"] == c) | (g[f"red_{r}_champion"] == c)).sum() for r in ROLES}
    share = recent_share(games, pd.Index([c, "Not A Champion"]), end)
    assert share[0, 2] == pytest.approx((picks["mid"] + banned * picks["mid"] / sum(picks.values())) / len(g))
    assert (share[1] == 0).all()


def test_permanently_banned_champion_is_not_rare(games):
    """Banned in every recent game, so never picked: the bans count for the roles it was played in before."""
    end = games.date.max() + pd.Timedelta(days=1)
    recent = games.date >= end - pd.Timedelta(days=90)
    c = games[~recent].blue_bot_champion.mode()[0]
    picks = [f"{s}_{r}_champion" for s in ("blue", "red") for r in ROLES]
    changed = games.copy()
    changed.loc[recent, picks] = games.loc[recent, picks].replace(c, "Someone Else")
    changed.loc[recent, "blue_ban1"] = c
    assert recent_share(changed, pd.Index([c]), end)[0, 3] > 0.5
