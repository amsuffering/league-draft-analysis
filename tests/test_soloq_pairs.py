"""The SoloQ pair feature on made-up games: finds a planted counter, treats the sides alike, ignores later games."""
import numpy as np
import pandas as pd
import pytest

from draft_analysis.data.ingest import ROLES
from draft_analysis.model import soloq_pairs as sq

N = 20000


@pytest.fixture(scope="module")
def soloq():
    """Three champions per role, all equally strong, except that A beats B top (65%)."""
    rng = np.random.default_rng(0)
    g = pd.DataFrame({c: rng.choice(["A", "B", "C"], N) for c in sq.CHAMPS})
    edge = (g.blue_top_champion + g.red_top_champion).map({"AB": 0.15, "BA": -0.15}).fillna(0)
    return g.assign(blue_win=(rng.random(N) < 0.5 + edge).astype(int), date=pd.date_range("2025-01-01", periods=N, freq="min"),
                    patch="15.01", grp=rng.integers(0, 4, N))


def table(soloq, n):
    X, names = sq.design(soloq)
    return sq.pair_table(X, names, sq.fit(X, soloq.blue_win.to_numpy(float), n, sq.SDS | {"lane": 0.5}), n)


def test_finds_the_counter(soloq):
    t = table(soloq, N).set_index(["kind", "a", "b"]).value
    assert t["top", "A", "B"] > 0.35  # true edge 0.62 logits, minus what strength takes and the shrinkage
    assert t.drop(("top", "A", "B")).abs().max() < 0.25


def test_swapping_sides_flips_the_sign(soloq):
    t = table(soloq, N)
    swapped = soloq.rename(columns=lambda c: c.replace("blue_", "x_").replace("red_", "blue_").replace("x_", "red_"))
    assert np.allclose(sq.pair_values(soloq, t), -sq.pair_values(swapped, t))
    assert (sq.pair_values(soloq, t) != 0).any(0).all()


def test_later_games_are_ignored(soloq):
    n = N // 2
    changed = soloq.copy()
    changed.loc[n:, "blue_win"] = 1 - changed.loc[n:, "blue_win"]
    pd.testing.assert_frame_equal(table(soloq, n), table(changed, n))


def test_no_value_before_soloq_data():
    games = pd.DataFrame({c: ["Ahri"] for c in sq.CHAMPS}).assign(date=pd.Timestamp("2024-12-31"))
    assert (sq.soloq_pairs(games) == 0).all()
