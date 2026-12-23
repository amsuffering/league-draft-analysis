"""Ratings + side baseline: how well can pro games be predicted without looking at the draft?

Every draft model has to beat this. Evaluation is walk-forward: for each month of
the test period, fit on all earlier games and predict that month. Ratings are
always computed from earlier games only.

Usage:
    python -m draft_analysis.ratings.baseline
Run time: ~2.5 min.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from draft_analysis.data.leagues import home_leagues
from draft_analysis.paths import PROCESSED_DIR
from draft_analysis.ratings.elo import pregame_ratings, run_openskill

WARMUP_END = "2024-01-01"  # earlier games only warm up the ratings
TEST_START = "2026-01-01"
# Closed window, so newly ingested games can't change what "the 2026 test" means. Games from TEST_END on are the
# next, untouched test set.
TEST_END = "2026-10-31"
K_GRID = [8, 16, 24, 32, 48, 64]
# (tau: skill drift per game, inactivity_sigma: uncertainty added per year away)
OPENSKILL_GRID = [(tau, inactive) for tau in (0.04, 0.083, 0.17, 0.33) for inactive in (1.0, 3.0)]

MODELS = {
    "side + first pick": ["blue_first_pick"],
    "Elo + side + first pick": ["elo_diff", "blue_first_pick"],
    "OpenSkill + side + first pick": ["openskill_diff", "blue_first_pick"],
}


def in_test(games):
    return ((games.date >= TEST_START) & (games.date < TEST_END)).to_numpy()


def log_loss(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def scores(y, p):
    return {
        "accuracy": float(np.mean((p > 0.5) == (y == 1))),
        "log_loss": log_loss(y, p),
        "brier": float(np.mean((p - y) ** 2)),
    }


def choose_k(games):
    """Pick the Elo K with the best log loss on the training years (never looks at the test period)."""
    fit = (games.date >= WARMUP_END) & (games.date < TEST_START)
    y = games.loc[fit, "blue_win"].to_numpy()
    losses = {}
    for k in K_GRID:
        r = pregame_ratings(games, k)[fit]
        losses[k] = log_loss(y, 1 / (1 + 10 ** ((r.red_rating - r.blue_rating).to_numpy() / 400)))
    print("Elo K -> training log loss:", {k: round(v, 4) for k, v in losses.items()})
    return min(losses, key=losses.get)


def choose_openskill(games):
    """Pick OpenSkill settings by training-years log loss of a one-feature logistic fit on the rating difference.

    The fit makes the comparison independent of the rating scale. Returns the best settings and their ratings.
    """
    fit = ((games.date >= WARMUP_END) & (games.date < TEST_START)).to_numpy()
    y = games.blue_win.to_numpy()[fit]
    best = None
    for tau, inactive in OPENSKILL_GRID:
        ratings, _ = run_openskill(games, tau, inactive)
        diff = ((ratings.blue_rating - ratings.red_rating) / 100).to_numpy()[fit, None]
        loss = log_loss(y, LogisticRegression().fit(diff, y).predict_proba(diff)[:, 1])
        print(f"OpenSkill tau={tau}, inactivity_sigma={inactive} -> training log loss {loss:.4f}")
        if best is None or loss < best[0]:
            best = (loss, (tau, inactive), ratings)
    return best[1], best[2]


def features(games, ratings_by_engine):
    X = pd.DataFrame(index=games.index)
    for engine, ratings in ratings_by_engine.items():
        X[f"{engine}_diff"] = (ratings.blue_rating - ratings.red_rating) / 100
    # Through 2025 blue always had first pick, so this is constant until 2026 data arrives. The intercept is
    # unpenalized and this coefficient is, so the side effect lands in the intercept until first pick varies.
    X["blue_first_pick"] = games.first_pick_side.map({"Blue": 1.0, "Red": -1.0}).fillna(0.0)
    return X


def walk_forward(games, X, cols):
    """Predict each test month with a model fit on all games before that month."""
    y = games.blue_win.to_numpy()
    months = games.date.dt.to_period("M")
    trainable = (games.date >= WARMUP_END).to_numpy()
    pred = pd.Series(np.nan, index=games.index)
    model = None
    for m in sorted(months[in_test(games)].unique()):
        train = trainable & (months < m).to_numpy()
        test = (months == m).to_numpy()
        model = LogisticRegression().fit(X.loc[train, cols], y[train])
        pred[test] = model.predict_proba(X.loc[test, cols])[:, 1]
    return pred, model


def calibration_table(y, p, bins=10):
    df = pd.DataFrame({"pred": p, "won": y})
    df["bucket"] = pd.qcut(df.pred, bins, duplicates="drop")
    return df.groupby("bucket", observed=True).agg(games=("won", "size"), predicted=("pred", "mean"), actual=("won", "mean"))


def main():
    games = pd.read_parquet(PROCESSED_DIR / "games.parquet")
    k = choose_k(games)
    print(f"using K = {k}\n")
    (tau, inactive), openskill = choose_openskill(games)
    print(f"using OpenSkill tau = {tau}, inactivity_sigma = {inactive}\n")
    X = features(games, {"elo": pregame_ratings(games, k), "openskill": openskill})

    test = in_test(games)
    y = games.blue_win.to_numpy()[test]
    red_fp = (games.first_pick_side == "Red").to_numpy()[test]
    homes = home_leagues(games)
    intl = (homes.blue_home != homes.red_home).to_numpy()[test]
    rows = {"coin flip (50%)": scores(y, np.full(len(y), 0.5))}
    for name, cols in MODELS.items():
        pred, model = walk_forward(games, X, cols)
        p = pred.to_numpy()[test]
        rows[name] = scores(y, p)
        rows[f"{name}, only games where red had first pick"] = scores(y[red_fp], p[red_fp])
        rows[f"{name}, only games between teams from different leagues"] = scores(y[intl], p[intl])
        print(f"{name}: last fit intercept (blue side) = {model.intercept_[0]:+.3f}, "
              f"coefficients = {dict(zip(cols, np.round(model.coef_[0], 3)))}")

    print("\nblue side win rate by year:", games.groupby(games.date.dt.year).blue_win.mean().round(3).to_dict())
    print(f"Test period: {TEST_START} to {TEST_END}, {test.sum()} games "
          f"({red_fp.sum()} with red first pick, {intl.sum()} between teams from different leagues)")
    print(pd.DataFrame(rows).T.round(4).to_string())
    print(f"\nCalibration of '{name}' on the test period:")
    print(calibration_table(y, p).round(3).to_string())


if __name__ == "__main__":
    main()
