"""Player ratings, computed game by game so each game only sees earlier games.

Two engines, both returning (team ratings per game, every player's rating before each game):

- run_elo: plain Elo. A team's rating is the average of its players' ratings, and every
  player on a team moves by the same amount.
- run_openskill: OpenSkill (a TrueSkill-style system built for team games). Each player
  has a skill estimate and an uncertainty, and after a game each player moves in
  proportion to their own uncertainty: a newcomer moves a lot, an established player
  little. Newcomers start at their league's current average, and uncertainty grows
  again while a player is inactive.

Both report ratings on an Elo-like scale (1500 = default) so the rest of the code can
treat them the same.
"""
import numpy as np
import pandas as pd
from openskill.models import PlackettLuce

from draft_analysis.data.ingest import ROLES
from draft_analysis.data.leagues import LEAGUE_LINEAGE, home_leagues

START = 1500.0
MU, SIGMA = 25.0, 25 / 3  # OpenSkill defaults
# 1 point of OpenSkill skill ≈ 35 Elo points: calibrated so a 100-point gap predicts about the
# same win probability in both engines (from the baseline's fitted coefficients).
OPENSKILL_SCALE = 35.0
LEAGUE_AVERAGE_RATE = 0.02  # how fast each league's running average skill follows its players

# Settings chosen by training-years log loss in baseline.py.
ELO_K = 48
OPENSKILL_TAU, OPENSKILL_INACTIVITY_SIGMA = 0.33, 3.0
ENGINES = ("elo", "elo-league-start", "openskill")


def player_history(games, engine):
    """Every player's rating before each game, from the chosen engine with its tuned settings."""
    if engine == "elo":
        return run_elo(games, ELO_K)[1]
    if engine == "elo-league-start":
        return run_elo(games, ELO_K, league_starts=True)[1]
    return run_openskill(games, OPENSKILL_TAU, OPENSKILL_INACTIVITY_SIGMA)[1]


def player_key(player_id, name):
    """Oracle's Elixir player ids survive name changes and tell apart players who share a name."""
    if isinstance(player_id, str):
        return player_id
    if isinstance(name, str):
        return "name:" + name
    return None


def rosters(games):
    out = {}
    for s in ("blue", "red"):
        ids = games[[f"{s}_{r}_player_id" for r in ROLES]].to_numpy()
        names = games[[f"{s}_{r}_player" for r in ROLES]].to_numpy()
        out[s] = [[player_key(i, n) for i, n in zip(row_ids, row_names)] for row_ids, row_names in zip(ids, names)]
    return out


def team_rating(players, ratings):
    known = [ratings.get(p, START) for p in players if p is not None]
    return float(np.mean(known)) if known else START


def pregame_ratings(games, k):
    """Each game's blue and red team Elo ratings just before it was played. `games` must be sorted by date."""
    return run_elo(games, k)[0]


def run_elo(games, k, league_starts=False, league_levels=None):
    """With `league_starts`, a newcomer starts at their league's current average instead of 1500.

    Otherwise a rookie joining a league whose average has drifted far above 1500 (LCK is ~2000)
    makes their team look weak, and their veteran teammates farm points when it isn't.

    With `league_levels` (league -> level, from levels.py), each team's rating is compared as
    rating - its league's current average + its league's level. Raw ratings from different
    leagues are separate pools and not comparable: without this, Galions (LFL) was expected to
    beat T1 Academy (LCKC) 70-79% because LCKC's pool sits lower. Within a league it cancels.
    """
    default_level = float(np.median(list(league_levels.values()))) if league_levels else 0.0
    teams = rosters(games)
    homes = home_leagues(games)
    league = games.league.replace(LEAGUE_LINEAGE).to_numpy()
    ratings = {}
    league_avg = {}
    out = np.empty((len(games), 2))
    history = []
    for g, (blue, red, blue_win, bh, rh) in enumerate(zip(
        teams["blue"], teams["red"], games["blue_win"].to_numpy(), homes.blue_home.to_numpy(), homes.red_home.to_numpy()
    )):
        for players, home in ((blue, bh), (red, rh)):
            for p in players:
                if p is not None and p not in ratings:
                    ratings[p] = league_avg.get(home, START) if league_starts else START
        rb, rr = team_rating(blue, ratings), team_rating(red, ratings)
        if league_levels is not None:
            rb += league_levels.get(bh, default_level) - league_avg.get(bh, rb) + START
            rr += league_levels.get(rh, default_level) - league_avg.get(rh, rr) + START
        out[g] = rb, rr
        expected = 1 / (1 + 10 ** ((rr - rb) / 400))
        delta = k * (blue_win - expected)
        for side, players, sign in (("blue", blue, 1), ("red", red, -1)):
            for p in players:
                if p is not None:
                    history.append((g, side, p, ratings[p]))
                    ratings[p] += sign * delta
        for players, home in ((blue, bh), (red, rh)):
            if home == league[g]:  # only domestic games define a league's average
                avg = team_rating(players, ratings)
                league_avg[home] = league_avg.get(home, avg) * (1 - LEAGUE_AVERAGE_RATE) + avg * LEAGUE_AVERAGE_RATE
    team = pd.DataFrame(out, columns=["blue_rating", "red_rating"], index=games.index)
    return team, pd.DataFrame(history, columns=["game", "side", "player", "rating"])


def run_openskill(games, tau, inactivity_sigma):
    """`tau`: how much skill can drift each game. `inactivity_sigma`: uncertainty added per year away."""
    model = PlackettLuce(tau=tau)
    teams = rosters(games)
    homes = home_leagues(games)
    league = games.league.replace(LEAGUE_LINEAGE).to_numpy()
    dates = games.date.to_numpy()
    state = {}  # player -> (mu, sigma, date of last game)
    league_mu = {}

    out = np.empty((len(games), 2))
    history = []
    for g, (blue, red, blue_win, bh, rh) in enumerate(zip(
        teams["blue"], teams["red"], games["blue_win"].to_numpy(), homes.blue_home.to_numpy(), homes.red_home.to_numpy()
    )):
        date = dates[g]
        lineup = []
        for side, players, home in (("blue", blue, bh), ("red", red, rh)):
            team = []
            for p in players:
                if p is None:
                    continue
                if p not in state:
                    state[p] = (league_mu.get(home, MU), SIGMA, date)
                mu, sigma, last = state[p]
                years_away = (date - last) / np.timedelta64(365, "D")
                sigma = min(SIGMA, np.sqrt(sigma ** 2 + inactivity_sigma ** 2 * years_away))
                team.append(model.rating(mu=mu, sigma=sigma, name=p))
                history.append((g, side, p, START + (mu - MU) * OPENSKILL_SCALE, sigma))
            lineup.append(team)
        out[g] = [START + (np.mean([r.mu for r in t]) - MU) * OPENSKILL_SCALE if t else START for t in lineup]
        if not lineup[0] or not lineup[1]:
            continue

        new = model.rate(lineup, ranks=[0, 1] if blue_win else [1, 0])
        for team, home in zip(new, (bh, rh)):
            for r in team:
                state[r.name] = (r.mu, r.sigma, date)
            if home == league[g]:  # only domestic games define a league's average
                avg = np.mean([r.mu for r in team])
                league_mu[home] = league_mu.get(home, avg) * (1 - LEAGUE_AVERAGE_RATE) + avg * LEAGUE_AVERAGE_RATE

    team = pd.DataFrame(out, columns=["blue_rating", "red_rating"], index=games.index)
    return team, pd.DataFrame(history, columns=["game", "side", "player", "rating", "sigma"])
