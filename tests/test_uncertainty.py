"""Is the ratings' uncertainty the right size, and does pick_confidence use it as it says?"""
import numpy as np
import pandas as pd
import pytest

from draft_analysis.data.ingest import ROLES
from draft_analysis.engine import search
from draft_analysis.engine.search import PASS, TIED, State, clear_best, move_values, pick_confidence
from draft_analysis.engine.strength_table import fit_path, load_table
from draft_analysis.model.draft_model import CACHE, sigmoid, slopes
from draft_analysis.paths import PROCESSED_DIR
from draft_analysis.ratings.baseline import TEST_START, WARMUP_END
from test_endgame import make_scorer


def stray_variance(residual, weight, sign, key, blue, red):
    """Variance (logits) of an effect shared by all rows with one key, from products of two games' residuals (result minus
    prediction). Two games with a team in common are left out: they also share the teams' errors. Rows: (game, sign, key)."""
    num, den = [], []
    order = np.argsort(key, kind="stable")
    for at in np.split(order, np.flatnonzero(np.diff(key[order])) + 1):
        i = at % len(residual)
        same = (blue[i, None] == blue[i]) | (red[i, None] == red[i]) | (blue[i, None] == red[i]) | (red[i, None] == blue[i])
        pairs, x = np.triu(~same, 1), residual[i] * sign[at]
        num.append(x @ pairs @ x)
        den.append(weight[i] @ pairs @ weight[i])
    num, den = np.array(num), np.array(den)
    trust = 1 / (1 + np.sqrt(2 * den) * 0.0075) ** 2  # windows with many games are limited by the effect itself
    return (num * trust).sum() / (den * trust).sum()


@pytest.fixture(scope="module")
def frozen():
    """2024-25 games predicted from the fit before their month. The draft part must stay frozen for the whole window: weekly
    refits inside it learn from the earlier games before predicting the later ones, which hides the very error measured
    here (it halves the result). Two of three reviewers fell for that."""
    run = CACHE / "W_2026-01-01_s0.12_r40.0.npz"
    if not (PROCESSED_DIR / "games.parquet").exists() or not run.exists():
        pytest.skip("weekly walk-forward run not cached")
    games = pd.read_parquet(PROCESSED_DIR / "games.parquet")
    use = ((games.date >= WARMUP_END) & (games.date < TEST_START)).to_numpy()
    month = games.date.dt.strftime("%Y-%m-01").to_numpy()[use]
    months = np.unique(month)
    if not all(fit_path(m, pairs=True).exists() for m in months):
        pytest.skip("monthly 2024-25 fits not cached")
    draft = np.zeros(use.sum())
    for m in months:
        draft[month == m] = np.load(fit_path(m, pairs=True))["draft_pred"][use][month == m]
    diff, _, side = np.nan_to_num(np.load(run)["out"])[:, use]
    games = games[use].reset_index(drop=True)
    y, X = games.blue_win.to_numpy(float), np.c_[diff, np.ones(len(games))]
    p = sigmoid(side + draft + X @ slopes(X, y, side + draft)[0])
    teams = pd.factorize(np.r_[games.blue_team_id.fillna(games.blue_team), games.red_team_id.fillna(games.red_team)])[0].reshape(2, -1)
    names = np.concatenate([(games[f"{s}_{r}_champion"] + "|" + r).to_numpy() for s in ("blue", "red") for r in ROLES])
    key = pd.factorize(names + "|" + np.tile(month, 10))[0]
    return games, month, p, key, np.repeat([1, -1], 5 * len(games)), teams, names


def test_ratings_are_as_uncertain_as_they_claim(frozen):
    """True strength strays from the table by sd 0.083 [0.061, 0.101] logits over the month after the fit; the table says ~0.08."""
    games, month, p, key, sign, teams, names = frozen
    seen = stray_variance(games.blue_win.to_numpy(float) - p, p * (1 - p), sign, key, *teams) ** 0.5
    assert 0.06 < seen < 0.10
    t = load_table("2025-07-01", "15.13", pairs=True)[0]  # one month stands for the rest: the sds barely move
    picked = pd.Series(names).value_counts()
    claimed = np.average(t.sd ** 2, weights=picked.reindex(t.champion + "|" + t.role).fillna(0)) ** 0.5
    assert abs(seen - claimed) < 0.02


def test_the_check_finds_a_planted_error(frozen):
    """Results simulated with a known sd come back out, so a pass above means something."""
    games, month, p, key, sign, teams, _ = frozen
    rng = np.random.default_rng(0)
    for sd in (0.0, 0.15):
        shift = (sign * rng.normal(0, sd, key.max() + 1)[key]).reshape(10, -1).sum(0)
        y = rng.random(len(p)) < sigmoid(np.log(p / (1 - p)) + shift)
        assert abs(stray_variance(y - p, p * (1 - p), sign, key, *teams) - sd ** 2) < 0.006


@pytest.mark.parametrize("taken", [0, 3, 14, 15])
def test_pick_confidence(monkeypatch, taken):
    sc = make_scorer(np.random.default_rng(taken), 40, playable=1.0)
    c = list(range(12))
    st = State("blue", {"blue": [], "red": []}, [PASS] * 6)
    for i in range(min(taken, 6)):
        st = st.after(c[i])
    for i in range(4 if taken > 6 else 0):
        st = st.after(PASS)
    for i in range(6, 6 + max(taken - 12, 0)):
        st = st.after(c[i])
    moves, z = move_values(sc, st)
    value = z if st.to_move()[0] == "blue" else -z
    p, group = pick_confidence(sc, st, moves, z)
    order = np.argsort(-value, kind="stable")
    assert p[order[0]] == 0.5 and (p >= 0.5).all() and group[order[0]] == 1
    assert (np.diff(group[order]) >= 0).all() and ((p < TIED) == (group == 1)).all()  # equal sds: groups follow the order
    sc.sd = sc.sd / 1000
    monkeypatch.setattr(search, "LATER", 0.0)
    assert (pick_confidence(sc, st, moves, z)[0][order[1:]] > 0.99).mean() > 0.9  # nearly certain ratings: no ties left


def test_clear_best_needs_a_lead_over_every_other_pick():
    assert clear_best(np.array([0.9, 0.5, 0.76]))
    assert not clear_best(np.array([0.9, 0.5, 0.74]))  # one rival is close
    assert not clear_best(np.array([0.5]))
