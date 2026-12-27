"""Styles and changes (model/styles.py): from earlier weeks only, blind to who plays, and they find what is planted."""
import numpy as np
import pandas as pd

from draft_analysis.data.ingest import ROLES
from draft_analysis.model.styles import CHANGE_DAYS, SIGN, SLOTS, Past

N, K = 6000, 4  # 6 games a day for 2.7 years (the first two set the scales), 4 stats


def world(seed=0):
    """Champions belong to a role, players to a role. Stats: noise, plus 1 in stat 0 for the first champion of a role, always."""
    rng = np.random.default_rng(seed)
    g = pd.DataFrame({"date": pd.Timestamp("2020-01-01") + pd.to_timedelta(np.arange(N) // 6, "D")})
    champion = rng.integers(0, 15, (N, 10))
    for j, s in enumerate(SLOTS):
        g[f"{s}_champion"] = [f"{ROLES[j % 5]}{i:02d}" for i in champion[:, j]]
        g[f"{s}_player_id"] = g[f"{s}_player"] = [f"{ROLES[j % 5]}-player{i}" for i in rng.integers(0, 60, N)]
    x = rng.normal(0, 1, (N, 10, K))
    x[:, :, 0] += champion == 0
    return g, x, rng.normal(0, 0.8, N), champion


def columns(g, x, edge):
    past = Past(g, edge)
    return np.c_[past.summaries(past.styles(past.scaled(x))), past.changes(past.scaled(x))]


def test_uses_earlier_weeks_only():
    g, x, edge, _ = world()
    out = columns(g, x, edge)
    assert out.shape == (N, 7 * K + len(CHANGE_DAYS) * K) and np.isfinite(out).all()
    cut = 5000
    week = g.date.dt.to_period("W")
    same = (week <= week[cut]).to_numpy()  # that week too: nothing in it counts before the next one
    other_x, other_edge = x.copy(), edge.copy()
    other_x[cut:], other_edge[cut:] = -x[cut:][::-1], -edge[cut:]
    other = columns(g, other_x, other_edge)
    assert np.array_equal(other[same], out[same]) and not np.allclose(other[~same], out[~same])


def test_who_plays_doesnt_matter_and_sides_mirror():
    g, x, edge, _ = world()
    out, last = columns(g, x, edge), g.index[-1]
    other = g.copy()
    other.loc[last, [c for c in g if "player" in c]] = "somebody new"
    assert np.array_equal(columns(other, x, edge)[-1], out[-1])
    swap = {c: c.replace("blue", "tmp").replace("red", "blue").replace("tmp", "red") for c in g if c != "date"}
    sd = 1e-9 + np.abs(out).max(0)
    past, mirrored = Past(g, edge), Past(g.rename(columns=swap)[g.columns], -edge)
    turned = np.concatenate([x[:, 5:], x[:, :5]], 1)
    raw, raw_turned = (p.styles(p.scaled(v)) for p, v in ((past, x), (mirrored, turned)))
    assert np.allclose(raw_turned, np.concatenate([raw[:, 5:], raw[:, :5]], 1)) and (sd > 0).all()


def test_finds_a_style_and_a_change():
    g, x, edge, champion = world()
    # From the last 5 weeks on, champion 1 of a role has 1 more of stat 1 than before
    late = np.arange(N) >= N - 6 * 35
    x[:, :, 1] += (champion == 1) & late[:, None]
    past = Past(g, edge)
    z = past.scaled(x)
    styles = past.styles(z)[-50:]
    first, others = champion[-50:] == 0, champion[-50:] > 1
    assert styles[..., 0][first].mean() > 0.6 and abs(styles[..., 0][others].mean()) < 0.15
    lately = past.changes(z)[-50:, 1]  # half-life of 35 days, stat 1
    planted = ((champion[-50:] == 1) * SIGN).sum(1)
    assert np.corrcoef(lately, planted)[0, 1] > 0.5
