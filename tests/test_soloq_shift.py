"""Champions' latest shifts in SoloQ's top lobbies, on made-up games: a planted one is found, only from top lobbies, only from
recent games before the cut, and a champion that has always been strong has none."""
import numpy as np
import pandas as pd
import pytest

from draft_analysis.data.ingest import ROLES
from draft_analysis.model import soloq_shift as sh
from draft_analysis.model.soloq_pairs import CHAMPS

C, N, DAYS = 12, 60000, 200
MASTER = 1600


def games(shifted=1.0, seed=0):
    """Champion 0 is always 0.5 logits strong in every role. Over the last 30 days champion 1 is stronger by `shifted` in top lobbies and
    champion 2 in the others. Gold, towers and kills follow the edge and the result."""
    rng = np.random.default_rng(seed)
    ids, top, days = rng.integers(0, C, (N, 10)), rng.random(N) < 0.5, np.sort(rng.uniform(0, DAYS, N))[::-1]
    sign, recent = np.repeat([1, -1], 5), days < 30
    side = lambda c: ((ids == c) * sign).sum(1)
    edge = 0.5 * side(0) + shifted * recent * (top * side(1) + ~top * side(2))
    win = np.where(rng.random(N) < 1 / (1 + np.exp(-edge)), 1.0, -1.0)
    stats = np.c_[win, 0.4 * win[:, None] + 0.25 * edge[:, None] + rng.normal(0, 0.8, (N, 3))]
    return ids * 5 + np.tile(np.arange(5), 2), stats, np.zeros(N), top.astype(float), days


def shifts(*g):
    return sh.shift_table(*g, C * 5)[0].reshape(C, 5)


@pytest.fixture
def loose(monkeypatch):
    monkeypatch.setattr(sh, "SHIFT_SD", 0.5)  # 60,000 made-up games instead of a million: less shrinkage, bigger effects
    monkeypatch.setattr(sh, "LEVEL_SD", 0.5)


def test_finds_what_moved_in_top_lobbies(loose):
    x = shifts(*games())
    assert (0.25 < x[1]).all() and (x[1] < 0.5).all()  # 30 of the days count about half
    others = np.delete(x, 1, 0)
    assert np.abs(others.mean(1)).max() < 0.2 and x[1].min() > np.abs(others).max()


def test_nothing_moved():
    assert np.abs(shifts(*games(0.0))).max() < 0.04


def test_sides_mirror(loose):
    spots, stats, *rest = games()
    assert np.allclose(shifts(np.roll(spots, 5, 1), -stats, *rest), shifts(spots, stats, *rest))


def test_rank_weight():
    """Fully from Master upwards, not at all below, and a lobby with few known players counts as a lower one."""
    assert sh.rank_weight(np.array([sh.TOP[1]]), np.array([10])) == 1 and sh.rank_weight(np.array([sh.TOP[0]]), np.array([10])) == 0
    assert 0 < sh.rank_weight(np.array([MASTER]), np.array([3])) < sh.rank_weight(np.array([MASTER]), np.array([7])) < 1


def test_later_games_are_ignored(monkeypatch, tmp_path):
    """The table for a cut stays the same when everything from 3 hours before it on changes, and pro games get the table of their month."""
    spots, stats, _, top, days = games()
    names = np.array([f"c{i:02d}" for i in range(C)])
    date = pd.Timestamp("2025-07-01") - pd.to_timedelta(days, "D")
    soloq = pd.DataFrame(names[spots // 5], columns=CHAMPS).assign(date=date, duration_s=1800, elo=np.where(top > 0, 2500.0, 500.0), elo_n=10, patch="15.01", grp=0)
    team = np.zeros((N, len(sh.TEAM)), np.float32)
    team[:, [sh.TEAM.index(s) for s in sh.READ]] = stats
    late = (date >= pd.Timestamp("2025-06-01") - pd.Timedelta(hours=3))
    tables = []
    for i, t in enumerate((team, np.where(late[:, None], -team, team))):
        folder = tmp_path / str(i)
        folder.mkdir()
        soloq.to_parquet(folder / "soloq.parquet")
        monkeypatch.setattr(sh, "SOLOQ", folder / "soloq.parquet")
        monkeypatch.setattr(sh, "STATS_DIR", folder)
        monkeypatch.setattr(sh, "stats_path", lambda name, folder=folder: folder / f"{name}.npy")
        np.save(folder / "team.npy", t)
        tables.append([sh.load_table(c) for c in ("2025-06-01", "2025-07-01")])
    assert tables[0][0].equals(tables[1][0]) and not np.allclose(tables[0][1]["shift"], tables[1][1]["shift"])
    pro = pd.DataFrame(names[spots[:50] // 5], columns=CHAMPS).assign(date=pd.Timestamp("2025-06-20"))
    pro.loc[0, "date"] = pd.Timestamp("2024-06-20")
    x = sh.shift_edges(pro)
    assert x[0] == 0 and np.allclose(x[1:], sh.shift_values(pro, tables[1][0])[1:]) and np.abs(x[1:]).max() > 0
    swapped = pro.rename(columns={c: c.replace("blue", "x").replace("red", "blue").replace("x", "red") for c in CHAMPS})
    assert np.allclose(sh.shift_edges(swapped), -x)
