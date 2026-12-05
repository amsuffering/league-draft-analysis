"""League levels and globally comparable player ratings.

Plain Elo can't compare leagues that rarely meet. So a player's global rating is split
into two parts:
  - how far above their own league's average they are (from Elo, within the league), and
  - how strong their league is (its "level", LCK = 0).

League levels are fit from two kinds of evidence at once:
  - games between teams from different leagues (Worlds, MSI, EMEA Masters...), with each
    team's within-league rating taken into account and recent games counting more;
  - players who moved between leagues (see transfers.py), used only when at least one of
    the two leagues is below tier 1. Between two tier-1 leagues the games say more, and
    a star moving abroad isn't a typical player.

Usage:
    python -m draft_analysis.ratings.levels [--engine elo|openskill]
Run time: ~35 s.
"""
import numpy as np
import pandas as pd
import argparse

from scipy.optimize import minimize

from draft_analysis.data.ingest import ROLES
from draft_analysis.data.leagues import LEAGUE_LINEAGE, home_leagues, tier1_leagues
from draft_analysis.paths import PROCESSED_DIR
from draft_analysis.ratings.elo import ELO_K, ENGINES, player_history, player_key, run_elo
from draft_analysis.ratings.transfers import league_gaps

HALF_LIFE_DAYS = 730  # an international game from two years ago counts half as much
ELO_TO_LOGIT = np.log(10) / 400  # OpenSkill ratings are scaled to match (see ratings.OPENSKILL_SCALE)


def relative_ratings(games, history):
    """Every player-game's rating minus the player's home league average that year, plus those averages."""
    h = history.copy()
    homes = home_leagues(games)
    g = h.game.to_numpy()
    h["home"] = np.where(h.side == "blue", homes.blue_home.to_numpy()[g], homes.red_home.to_numpy()[g])
    h["year"] = games.date.dt.year.to_numpy()[g]
    domestic = h[h.home == games.league.replace(LEAGUE_LINEAGE).to_numpy()[g]]
    league_mean = domestic.groupby(["home", "year"]).rating.mean()
    h["rel"] = h.rating - league_mean.reindex(pd.MultiIndex.from_arrays([h.home, h.year])).to_numpy()
    return h, league_mean


def fit_league_levels(games, history):
    """Each league's level in rating points relative to LCK."""
    homes = home_leagues(games)
    tier1 = tier1_leagues(games, homes)
    gaps = league_gaps(games, history).reset_index()
    gaps = gaps[~(gaps.prev_home.isin(tier1) & gaps.home.isin(tier1))]

    h, _ = relative_ratings(games, history)
    team_rel = h.groupby(["game", "side"]).rel.mean().unstack()
    cross = np.where((homes.blue_home != homes.red_home).to_numpy())[0]
    x = pd.DataFrame({
        "blue": homes.blue_home.to_numpy()[cross],
        "red": homes.red_home.to_numpy()[cross],
        "rel_diff": (team_rel.blue - team_rel.red).reindex(cross).to_numpy(),
        "y": games.blue_win.to_numpy()[cross],
        "w": 0.5 ** ((games.date.max() - games.date.iloc[cross]).dt.days.to_numpy() / HALF_LIFE_DAYS),
    }).dropna()

    leagues = sorted(set(x.blue) | set(x.red) | set(gaps.prev_home) | set(gaps.home))
    index = {lg: i for i, lg in enumerate(leagues)}
    bi, ri = x.blue.map(index).to_numpy(), x.red.map(index).to_numpy()
    ai, ti = gaps.prev_home.map(index).to_numpy(), gaps.home.map(index).to_numpy()
    rel_diff, y, w = x.rel_diff.to_numpy(), x.y.to_numpy(), x.w.to_numpy()
    gap, gap_w = gaps.gap_elo.to_numpy(), 1 / gaps.se_elo.to_numpy() ** 2

    def loss(theta):
        """Weighted log loss on cross-league games + squared misfit to the transfer gaps."""
        level, side = theta[:-1], theta[-1]
        p = 1 / (1 + np.exp(-(ELO_TO_LOGIT * (level[bi] - level[ri] + rel_diff) + side)))
        p = np.clip(p, 1e-12, 1 - 1e-12)
        misfit = level[ti] - level[ai] - gap
        value = -np.sum(w * (y * np.log(p) + (1 - y) * np.log(1 - p))) + 0.5 * np.sum(gap_w * misfit ** 2)
        grad = np.zeros_like(level)
        err = w * (p - y) * ELO_TO_LOGIT
        np.add.at(grad, bi, err)
        np.add.at(grad, ri, -err)
        np.add.at(grad, ti, gap_w * misfit)
        np.add.at(grad, ai, -gap_w * misfit)
        return value, np.append(grad, np.sum(w * (p - y)))

    result = minimize(loss, np.zeros(len(leagues) + 1), jac=True, method="L-BFGS-B")
    level = pd.Series(result.x[:-1], index=leagues)
    return level - level["LCK"]


def player_rankings(games, history, level):
    """Each player's latest global rating: rating relative to their league's average + that league's level."""
    h, _ = relative_ratings(games, history)
    domestic = h[h.home == games.league.replace(LEAGUE_LINEAGE).to_numpy()[h.game]]
    latest = domestic.sort_values("game").groupby("player").tail(1).copy()
    latest["level"] = latest.home.map(level)
    latest["global"] = latest.rel + latest.level
    latest["games"] = latest.player.map(h.groupby("player").size())
    latest["last_game"] = games.date.to_numpy()[latest.game]

    slots = [(s, r) for s in ("blue", "red") for r in ROLES]
    seen = pd.DataFrame([
        (player_key(pid, name), name, role)
        for s, role in slots
        for pid, name in zip(games[f"{s}_{role}_player_id"], games[f"{s}_{role}_player"])
    ], columns=["player", "name", "role"])
    seen["order"] = np.tile(np.arange(len(games)), len(slots))
    last_seen = seen.dropna(subset=["player"]).sort_values("order").drop_duplicates("player", keep="last").set_index("player")
    latest = latest.join(last_seen[["name", "role"]], on="player")
    cols = ["name", "role", "home", "global", "rel", "level", "games", "last_game"]
    return latest[cols].sort_values("global", ascending=False, ignore_index=True)


def level_aware_elo(games):
    """Two passes: fit league levels from plain Elo, then re-run Elo so games between leagues
    compare league-adjusted ratings, and refit the levels on that."""
    level = fit_league_levels(games, player_history(games, "elo"))
    history = run_elo(games, ELO_K, league_levels=level.to_dict())[1]
    return history, fit_league_levels(games, history)


def main():
    parser = argparse.ArgumentParser(description="Fit league levels and rank players globally.")
    parser.add_argument("--engine", choices=ENGINES + ("elo-levels",), default="elo")
    engine = parser.parse_args().engine

    games = pd.read_parquet(PROCESSED_DIR / "games.parquet")
    if engine == "elo-levels":
        history, level = level_aware_elo(games)
    else:
        history = player_history(games, engine)
        level = fit_league_levels(games, history)
    homes = home_leagues(games)
    league = games.league.replace(LEAGUE_LINEAGE)
    # In events and cups (EM, EWC, KeSPA Cup...) most teams have a different home league; in real leagues almost none do.
    visitor_share = ((homes.blue_home != league).groupby(league).mean() + (homes.red_home != league).groupby(league).mean()) / 2
    leagues_2026 = [lg for lg in league[games.date >= "2026-01-01"].unique() if visitor_share[lg] < 0.5]
    print(f"League levels ({engine} rating points relative to LCK), leagues played in 2026:")
    print(level.reindex(leagues_2026).dropna().sort_values(ascending=False).round(0).to_string())

    ranks = player_rankings(games, history, level)
    active = ranks[(ranks.games >= 50) & (ranks.last_game >= pd.Timestamp("2026-07-01"))].reset_index(drop=True)
    active.index += 1
    active["last_game"] = active.last_game.dt.date
    print("\nTop 25 active players (50+ games, played since 2026-07-01):")
    print(active.head(25).round(0).to_string())


if __name__ == "__main__":
    main()
