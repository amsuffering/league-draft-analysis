"""The results that changes are measured against, recomputed from the cached walk-forward runs and fits (seconds, no
refitting). Skipped when the caches for the current games.parquet are missing. A number that moves here means the model
or data changed: rerun the comparison (draft_model test --bar 0.12 40 0) before editing it."""
import numpy as np
import pandas as pd
import pytest

from draft_analysis.data.ingest import ROLES
from draft_analysis.engine import scorer as scorer_module
from draft_analysis.engine.scorer import Scorer
from draft_analysis.engine.strength_table import fit_path, load_table
from draft_analysis.model.draft_model import CACHE, paired_bootstrap
from draft_analysis.paths import PROCESSED_DIR
from draft_analysis.model.soloq_themes import learn_weight, theme_values, themes_path
from draft_analysis.ratings.baseline import WARMUP_END, features, in_test, log_loss, walk_forward

RUNS = {"ratings alone": ("D_all_s0_r0", 0.5970),
        "draft model v1": ("D_all_s0.12_r40.0", 0.5914),
        "v1 + SoloQ pairs": ("D_all_s0.12_r40.0_pr1n2949442", 0.5903)}
# The first version of the themes. The tool's newer tables wait for the games after baseline.TEST_END: don't score them on 2026.
THEMES = "v1 + SoloQ pairs + themes, the bar to beat", 0.5893
CUT, PATCH = "2026-10-01", "16.20"


@pytest.fixture(scope="module")
def games():
    if not (PROCESSED_DIR / "games.parquet").exists():
        pytest.skip("games.parquet not built")
    return pd.read_parquet(PROCESSED_DIR / "games.parquet")


@pytest.fixture(scope="module")
def predictions(games):
    if not all((CACHE / f"{name}.npz").exists() for name, _ in RUNS.values()):
        pytest.skip("walk-forward runs not cached for this games.parquet")
    X, out = features(games, {}), {}
    for label, (name, _) in RUNS.items():
        diff, draft, _ = np.load(CACHE / f"{name}.npz")["out"]
        X["logit"] = np.nan_to_num(diff + draft)
        out[label] = walk_forward(games, X, ["logit", "blue_first_pick"])[0].to_numpy()
    # Themes (soloq_themes.py): each month its own table and weight, from SoloQ and pro games before it
    if not all(themes_path(f"2026-{m:02d}-01", soft=True).exists() for m in range(1, 11)):
        pytest.skip("theme tables not built")
    diff, draft, side = np.nan_to_num(np.load(CACHE / f"{RUNS['v1 + SoloQ pairs'][0]}.npz")["out"])
    y, month = games.blue_win.to_numpy(float), games.date.dt.strftime("%Y-%m-01")
    p = out["v1 + SoloQ pairs"]
    logit = np.log(p / (1 - p))
    for m in sorted(set(month[in_test(games)])):
        table = pd.read_parquet(themes_path(m, soft=True))
        past, now = ((games.date >= WARMUP_END) & (games.date < m)).to_numpy(), (month == m).to_numpy()
        logit[now] += theme_values(games[now], table) * learn_weight(theme_values(games[past], table), y[past], diff[past], (draft + side)[past])
    out[THEMES[0]] = 1 / (1 + np.exp(-logit))
    return out


def test_2026_log_loss(games, predictions):
    t, y = in_test(games), games.blue_win.to_numpy()
    assert {k: round(log_loss(y[t], p[t]), 4) for k, p in predictions.items()} == {k: want for k, (_, want) in RUNS.items()} | dict([THEMES])


def test_each_step_is_a_real_gain(games, predictions):
    """95% interval above 0, resampling whole series (same teams, same day)."""
    t, y = in_test(games), games.blue_win.to_numpy()
    teams = games[["blue_team_id", "red_team_id"]].fillna("").to_numpy()
    series = games.date.dt.strftime("%F") + pd.Series([min(x) + max(x) for x in teams])
    steps = list(predictions.values())
    for worse, better in zip(steps, steps[1:]):
        assert paired_bootstrap(y[t], worse[t], better[t], series.to_numpy()[t])[1][0] > 0


def month_drafts(games, sc):
    rows = np.flatnonzero((games.date.dt.strftime("%Y-%m-01") == CUT) & (games.patch == PATCH))
    ids = lambda s: np.array([sc.ids(c) for c in games.loc[rows, [f"{s}_{r}_champion" for r in ROLES]].to_numpy()])
    return rows, ids("blue"), ids("red")


@pytest.mark.parametrize("pairs", [False, True])
def test_tool_scores_drafts_like_the_model(games, pairs):
    """Raw table (+ pairs) = the fitted model's draft part + side, on games after the fit. The off-role part is left
    out: the table takes role shares at the cut, the model at each game's day (`endgame validate` reports that gap)."""
    if not fit_path(CUT, pairs).exists():
        pytest.skip("fit not cached")
    f = np.load(fit_path(CUT, pairs))
    t, side, *extra = load_table(CUT, PATCH, games, pairs=pairs)
    extra = [p[~p.kind.isin(["against", "beside"])].assign(value=p.value - p.pull) for p in extra]  # the themes are added on top of the fit
    sc = Scorer(t.assign(strength=t.chain), side, *extra, kappa=0, scale=(1, 1))
    rows, blue, red = month_drafts(games, sc)
    assert len(rows) > 200
    assert np.allclose(sc.score_roles(blue, red), f["draft_pred"][rows] - f["offrole_pred"][rows] + f["side"], atol=1e-12)


def test_solver_gives_real_teams_their_real_roles(games, monkeypatch):
    """What MIN_SHARE is for: without it, weak champions escape to roles they've barely been played in."""
    if not fit_path(CUT).exists():
        pytest.skip("fit not cached")
    right = {}
    for share in (0.0, scorer_module.MIN_SHARE):
        monkeypatch.setattr(scorer_module, "MIN_SHARE", share)
        sc = Scorer(*load_table(CUT, PATCH, games))
        _, blue, red = month_drafts(games, sc)
        right[share] = (sc.team_value(np.r_[blue, red], return_perm=True)[1] == np.arange(5)).all(1).mean()
    assert right[0.0] < 0.8 and right[share] > 0.9
