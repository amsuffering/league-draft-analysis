"""The theme tables on made-up games: a planted theme is found and noise isn't, and the lane pull moves only pairs with few games."""
import numpy as np
import pandas as pd

from draft_analysis.data.ingest import ROLES
from draft_analysis.model import soloq_themes as st
from draft_analysis.model.soloq_pairs import CHAMPS, SDS, pair_values

C, N = 40, 60000


def games(edge, seed=0):
    """Random teams of 40 champions. Each enemy pair in different lanes adds edge[a, b] logits. Returns ids, leftovers, information."""
    rng = np.random.default_rng(seed)
    ids = rng.integers(0, C, (N, 10))
    z = sum(edge[ids[:, i], ids[:, 5 + j]] for i, j in st.ENEMIES)
    return ids, (rng.random(N) < 1 / (1 + np.exp(-z))) - 0.5, np.full(N, 0.25)


def test_finds_a_planted_theme():
    """Rock-paper-scissors between three groups of ten, so no champion is stronger overall (soloq_pairs takes strength out first)."""
    edge = np.zeros((C, C))
    for k in range(3):
        x, y = slice(10 * k, 10 * k + 10), slice(10 * ((k + 1) % 3), 10 * ((k + 1) % 3) + 10)
        edge[x, y], edge[y, x] = 0.08, -0.08
    against, beside = st.leftovers(*games(edge), C)
    v = st.pooled(*against, "against")
    assert np.allclose(v, -v.T, atol=1e-5)
    assert 0.06 < v[edge > 0].mean() < 0.09 and v[edge > 0].min() > 0
    assert abs(v[edge == 0]).mean() < 0.015  # each of these pairs on its own is off by 0.04
    assert abs(st.pooled(*beside, "beside")).mean() < 0.01


def test_noise_gives_almost_nothing():
    against, _ = st.leftovers(*games(np.zeros((C, C))), C)
    assert abs(st.pooled(*against, "against")).mean() < 0.01


def test_lane_pull_moves_only_pairs_with_few_games():
    rng = np.random.default_rng(0)
    names = pd.Index([f"c{i:02d}" for i in range(C)])
    a, b = np.triu_indices(C, 1)
    theme = rng.normal(0, 0.03, (C, C))
    theme -= theme.T
    n = rng.choice([20, 20000], len(a))
    raw = 1.5 * theme[a, b] + rng.normal(0, 2 / np.sqrt(n))  # truth: 1.5 x the theme value
    shrunk = raw / (1 + 1 / (0.245 * n * SDS["lane"] ** 2))
    pairs = pd.DataFrame({"kind": "mid", "a": names[a], "b": names[b], "value": shrunk, "games": n})
    pull = st.lane_pull(pairs, names, theme, theme).value.to_numpy()
    few, x = n == 20, 1.5 * theme[a, b]
    assert np.abs(pull[few] - x[few]).max() < 0.03
    assert np.abs(pull[~few]).max() < 0.1 * np.abs(x[~few]).max()
    assert ((shrunk + pull - x)[few] ** 2).mean() < 0.5 * ((shrunk - x)[few] ** 2).mean()


def test_swapping_sides_flips_the_sign():
    rng = np.random.default_rng(0)
    names = np.array(list("ABCDEF"))
    g = pd.DataFrame({c: rng.choice(names, 50) for c in CHAMPS})
    swapped = g.rename(columns=lambda c: c.replace("blue_", "x_").replace("red_", "blue_").replace("x_", "red_"))
    a, b = np.triu_indices(6, 1)
    t = pd.concat([pd.DataFrame({"kind": k, "a": names[a], "b": names[b], "value": rng.normal(0, 1, len(a))})
                   for k in ("against", "beside", *ROLES)])
    x = st.theme_values(g, t)
    assert np.allclose(x, -st.theme_values(swapped, t))
    assert np.allclose(x - st.theme_values(g, t[t.kind.isin(["against", "beside"])]), pair_values(g, t).sum(1))  # the lane pull counts
