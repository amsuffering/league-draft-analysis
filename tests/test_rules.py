"""Checks for rules that used to live as prose in CLAUDE.md. A failing test here means a rule broke, so fix the
code or data, not the test. The data checks skip when data/processed/games.parquet hasn't been built."""
import numpy as np
import pandas as pd
import pytest

from draft_analysis import paths
from draft_analysis.data.ingest import ROLES
from draft_analysis.engine.scorer import data_label
from draft_analysis.engine.search import ORDER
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
        assert (picks.nunique(axis=1) == 5).all()


def test_missing_players_stored_empty(games):
    """Oracle's Elixir's 'MISSING' shares one fake id across many people."""
    cols = [f"{s}_{r}_player" for s in ("blue", "red") for r in ROLES]
    assert not games[cols].isin(["MISSING"]).any().any()


def test_first_pick_side_values(games):
    assert set(games.first_pick_side.dropna().unique()) <= {"Blue", "Red"}


def test_fearless_series_can_cross_midnight():
    """Games 1-3 of one series, then a new series of the same teams the next evening."""
    games = pd.DataFrame({"date": pd.to_datetime(["2026-10-29 22:38", "2026-10-29 23:26", "2026-10-30 00:24", "2026-10-30 22:00"]),
                          "game_in_series": [1, 2, 3, 1], "blue_team_id": ["a", "b", "a", "a"], "red_team_id": ["b", "a", "b", "b"]})
    played = np.array([[f"C{g}{i}" for i in range(10)] for g in range(4)])
    games[[f"{s}_{r}_champion" for s in ("blue", "red") for r in ROLES]] = played
    locks = fearless_locks(games)
    assert [len(x) for x in locks] == [0, 10, 20, 0]
    assert locks[2] == set(played[:2].ravel())


def test_blue_side_rate(games):
    """Blue wins ~53% every year; far off means the label or sides got flipped somewhere."""
    rate = games.groupby(games.date.dt.year).blue_win.mean()
    assert rate.between(0.50, 0.57).all(), rate


def test_test_window_is_closed():
    """New games must not join the 2026 test set (the bar, 0.5914, is on games before TEST_END)."""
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
    assert [label(500, 0.2), label(50, 0.2), label(500, 0.01), label(50, 0.01)] == ["", "low: maybe", "rare lately", "low: maybe, rare lately"]


def test_recent_share_skips_old_games_and_bans(games):
    """The "rare lately" label: picks in the role over the last 90 days' games where the champion wasn't banned."""
    end = games.date.max() + pd.Timedelta(days=1)
    g = games[games.date >= end - pd.Timedelta(days=90)]
    c = g.blue_mid_champion.mode()[0]
    banned = (g[[f"{s}_ban{i}" for s in ("blue", "red") for i in range(1, 6)]] == c).any(axis=1)
    mid = (g.blue_mid_champion == c) | (g.red_mid_champion == c)
    share = recent_share(games, pd.Index([c, "Not A Champion"]), end)
    assert share[0, 2] == pytest.approx(mid.sum() / (~banned).sum())
    assert (share[1] == 0).all()
