"""Champion strength from how games were won: finds what is planted, isn't fooled by style, uses only the games before the cut."""
import numpy as np
import pandas as pd
import pytest

from draft_analysis.data.ingest import ROLES
from draft_analysis.model import how_won
from draft_analysis.model.champions import ChampionStates
from draft_analysis.model.how_won import FADING, FADING_SD, GAME, HowWon, LASTING, CHAMPION_SD, LOGIT, STATS, strength_at

N, PATCHES, PER_ROLE = 12000, 12, 20
SIDES = ("blue", "red")


@pytest.fixture(scope="module")
def world():
    """Every champion plays one role. Its effects on the four numbers are drawn as the model believes, except champion mid0, which is all
    style: a lot of gold and kills, no strength."""
    rng = np.random.default_rng(0)
    patch = np.sort(rng.integers(0, PATCHES, N))
    g = pd.DataFrame({"game_id": np.arange(N).astype(str), "patch": [f"15.{p + 1:02d}" for p in patch], "date": pd.Timestamp("2025-01-01") + pd.to_timedelta(patch * 14 + 1, "D")})
    draw = lambda links, sd, shape: rng.standard_normal((*shape, 4)) @ np.linalg.cholesky(links).T * sd * LOGIT
    lasting = draw(LASTING, CHAMPION_SD, (5, PER_ROLE))
    lasting[2, 0] = [0, 1.0, 0, 1.0]
    fading = draw(FADING, FADING_SD, (5, PER_ROLE, PATCHES))
    for p in range(1, PATCHES):
        keep = np.exp(-1 / how_won.FADES)
        fading[:, :, p] = keep * fading[:, :, p - 1] + np.sqrt(1 - keep ** 2) * fading[:, :, p]
    fading[2, 0] = 0
    effect, teams = np.zeros((N, 4)), rng.normal(0, 0.8, N)
    for sign, s in zip((1, -1), SIDES):
        for r, role in enumerate(ROLES):
            pick = rng.integers(0, PER_ROLE, N)
            g[f"{s}_{role}_champion"] = [f"{role}{i}" for i in pick]
            effect += sign * (lasting[r, pick] + fading[r, pick, patch])
    # The result is a coin toss with the right odds. The other numbers follow it as closely as GAME says, around the draft's effect on them
    draft, p = effect[:, 0] / LOGIT, 1 / (1 + np.exp(-teams))
    g["blue_win"] = (rng.random(N) < 1 / (1 + np.exp(-(teams + draft)))).astype(int)
    luck = (g.blue_win.to_numpy() - p) / np.sqrt(p * (1 - p)) - effect[:, 0]
    rest = rng.standard_normal((N, 3)) @ np.linalg.cholesky(GAME[1:, 1:] - np.outer(GAME[0, 1:], GAME[0, 1:])).T
    stats = np.c_[g.blue_win, effect[:, 1:] + luck[:, None] * GAME[0, 1:] + rest + 0.8 * (2 * p - 1)[:, None]]
    return g, teams, draft, pd.DataFrame(stats, columns=STATS)


def fitted(world, monkeypatch, n=N - 2000, **changes):
    g, teams, _, stats = world
    monkeypatch.setattr(how_won, "team_stats", lambda games: stats.assign(**changes))
    cs = ChampionStates(g, reworks=False)
    return HowWon(g, cs).fit(n, teams[:n]), cs


def test_finds_planted_strength_on_the_right_scale(world, monkeypatch):
    late, draft = slice(N - 2000, None), world[2]
    found = fitted(world, monkeypatch)[0].predict(late)
    assert np.corrcoef(found, draft[late])[0, 1] > 0.6
    assert 0.75 < np.polyfit(found, draft[late], 1)[0] < 1.25


def test_style_isnt_strength(world, monkeypatch):
    how, _ = fitted(world, monkeypatch)
    assert abs(pd.Series(how.effects[0], how.champions)["mid0"]) < 0.2  # taken at face value its gold and kills say 2.2


def test_games_without_gold_count_with_their_result(world, monkeypatch):
    late, draft = slice(N - 2000, None), world[2]
    found = fitted(world, monkeypatch, gold_ratio=np.where(np.arange(N) % 2, np.nan, world[3].gold_ratio))[0].predict(late)
    assert np.corrcoef(found, draft[late])[0, 1] > 0.6


def test_uses_the_first_n_games_only(world, monkeypatch):
    g, teams, draft, stats = world
    n = 8000
    before = fitted(world, monkeypatch, n)[0].predict(slice(None))
    turned = np.where(np.arange(N) < n, 1, -1)
    other = g.assign(blue_win=np.where(turned > 0, g.blue_win, 1 - g.blue_win)), teams, draft, stats.mul(turned, axis=0)
    assert np.array_equal(fitted(other, monkeypatch, n)[0].predict(slice(None)), before)


def test_table_is_the_model(world, monkeypatch):
    """strength_at gives every champion's strength on a patch as predict() uses it, also in a role it never played."""
    how, cs = fitted(world, monkeypatch, N)
    g, last = world[0], PATCHES - 1
    names = sorted({c for s in SIDES for r in ROLES for c in g[f"{s}_{r}_champion"]})
    table = strength_at(cs, last, names, how.state())
    rows = np.flatnonzero(g.patch == g.patch.iloc[-1])
    pick = lambda s: np.stack([pd.Index(names).get_indexer(g.loc[rows, f"{s}_{r}_champion"]) for r in ROLES], 1)
    assert np.allclose(table[pick("blue"), range(5)].sum(1) - table[pick("red"), range(5)].sum(1), how.predict(rows))
    top0 = names.index("top0")
    assert np.isclose(table[top0, 1], pd.Series(how.effects[0], how.champions)["top0"])
