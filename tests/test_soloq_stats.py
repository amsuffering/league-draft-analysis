"""Pair values from final stats on made-up games: they find planted pair effects better than the results alone can, treat the sides alike,
ignore later games, and give next to nothing when there is nothing to find."""
import numpy as np
import pandas as pd
import pytest

from draft_analysis.data.ingest import ROLES
from draft_analysis.model import soloq_stats as ss
from draft_analysis.model.soloq_pairs import CHAMPS, SDS, design, fit, pair_table
from draft_analysis.model.soloq_themes import theme_values

C, N = 24, 30000
NAMES = np.array([f"c{i:02d}" for i in range(C)])


def games(size, seed=0):
    """Random teams. In lane r, champion a has truth[r, a, b] logits over b. Gold shows the same edges with less luck than the result,
    and every champion moves gold by a style of its own that says nothing about winning."""
    rng = np.random.default_rng(seed)
    truth = rng.normal(0, size, (5, C, C))
    truth = (truth - truth.mT) / 2 ** 0.5
    ids = rng.integers(0, C, (N, 10))
    edge, style = sum(truth[r, ids[:, r], ids[:, 5 + r]] for r in range(5)), rng.normal(0, 0.5, C)[ids]
    team, lane = rng.normal(0, 1, (N, len(ss.TEAM))), rng.normal(0, 1, (N, 5, len(ss.LANE)))
    win = (rng.random(N) < 1 / (1 + np.exp(-edge))).astype(float)
    team[:, 0] = 2 * win - 1
    team[:, 1] += 2 * edge + 0.5 * team[:, 0] + style[:, :5].sum(1) - style[:, 5:].sum(1)
    lane[:, :, 0] += style[:, :5] - style[:, 5:]
    return ids, team.astype(np.float32), lane.astype(np.float32), win, truth


def table(ids, team, lane):
    return ss.pair_tables(ids, np.zeros(len(ids), int), team, lane, NAMES)


@pytest.fixture(scope="module")
def planted():
    return games(0.15)


def lanes(t, truth):
    """(values, true values) of all lane pairs."""
    t = t[t.kind.isin(ROLES) & (t.a != t.b)]
    return t.value, truth[t.kind.map(ROLES.index), NAMES.searchsorted(t.a), NAMES.searchsorted(t.b)]


def test_beats_the_results_alone(planted):
    ids, team, lane, win, truth = planted
    new = table(ids, team, lane)
    soloq = pd.DataFrame(NAMES[ids], columns=CHAMPS).assign(date=pd.Timestamp("2025-01-01"), patch="15.01", grp=0)
    X, names = design(soloq)
    old = pair_table(X, names, fit(X, win, N, SDS), N)
    value, true = lanes(new, truth)
    assert np.corrcoef(value, true)[0, 1] > np.corrcoef(*lanes(old, truth))[0, 1] + 0.1
    assert 0.8 < np.polyfit(value, true, 1)[0] < 1.25  # promised = real
    assert new[~new.kind.isin(ROLES)].value.abs().mean() < 0.02
    assert set(new.kind) == {*ROLES, "duo", "against", "beside"}


def test_swapping_sides_flips_the_sign(planted):
    ids, team, lane, *_ = planted
    t = table(ids, team, lane)
    g = pd.DataFrame(NAMES[ids[:500]], columns=CHAMPS)
    swapped = pd.DataFrame(NAMES[np.roll(ids[:500], 5, 1)], columns=CHAMPS)
    assert np.allclose(theme_values(g, t), -theme_values(swapped, t))
    mirrored = table(np.roll(ids, 5, 1), -team, -lane)  # and it learns the same from the games seen from the other side
    assert np.allclose(mirrored.value, t.value, atol=1e-3)


def test_nothing_to_find():
    ids, team, lane, *_ = games(0.0, seed=1)
    assert table(ids, team, lane).value.abs().mean() < 0.01


def test_later_games_are_ignored(planted, monkeypatch, tmp_path):
    ids, team, lane, *_ = planted
    date = pd.date_range("2025-01-01", periods=N, freq="min")
    soloq = pd.DataFrame(NAMES[ids], columns=CHAMPS).assign(date=date, patch="15.01")
    soloq.to_parquet(tmp_path / "soloq.parquet")
    monkeypatch.setattr(ss, "SOLOQ", tmp_path / "soloq.parquet")
    cut, tables = date[N // 2].strftime("%Y-%m-%d"), []
    for sign in (1, -1):  # -1: every result and stat from the cut on turned around
        monkeypatch.setattr(ss, "STATS_DIR", tmp_path / str(sign))
        ss.STATS_DIR.mkdir()
        later = (date >= cut)
        np.save(ss.stats_path("team"), np.where(later[:, None], sign * team, team))
        np.save(ss.stats_path("lane"), np.where(later[:, None, None], sign * lane, lane))
        tables.append(ss.load_tables(cut))
    pd.testing.assert_frame_equal(*tables)
