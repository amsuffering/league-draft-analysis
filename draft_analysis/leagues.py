"""Which league each team belongs to, and which league codes are the same league renamed."""
import numpy as np
import pandas as pd

# League codes that are the same league under another name, so they share one history.
LEAGUE_LINEAGE = {
    "EU LCS": "LEC",  # 2019 rebrand
    "NA LCS": "LCS",  # 2019 rebrand
    "LTA N": "LCS",  # 2025 only
    "LTA S": "CBLOL",  # 2025 only
    "CK": "LCKC",  # Challengers Korea -> LCK Challengers League, 2021
    "LMS": "PCS",  # LMS + LST merged into PCS for 2020
    "OPL": "LCO",  # 2021
    "LSPL": "LDL",  # 2018
    "SLO": "LVP SL",  # Superliga Orange lost its sponsor name
}

# International events: games here compare leagues directly.
INTERNATIONAL_EVENTS = ["WLDs", "MSI", "FST", "EWC"]
# A league whose teams have played at one of these counts as tier 1. Not EWC: it has invited tier-2 teams (e.g. LFL).
TIER1_EVENTS = ["WLDs", "MSI", "FST"]


def team_key(team_id, name):
    if isinstance(team_id, str):
        return team_id
    if isinstance(name, str):
        return "name:" + name
    return None


def home_leagues(games):
    """A team's home league in a calendar year is the league it played the most games in that year."""
    year = games.date.dt.year
    teams = {s: [team_key(i, n) for i, n in zip(games[f"{s}_team_id"], games[f"{s}_team"])] for s in ("blue", "red")}
    league = games.league.replace(LEAGUE_LINEAGE)
    long = pd.DataFrame({
        "year": np.concatenate([year, year]),
        "team": teams["blue"] + teams["red"],
        "league": np.concatenate([league, league]),
    }).dropna()
    counts = long.groupby(["year", "team", "league"]).size().rename("n").reset_index()
    home = counts.sort_values("n", ascending=False).drop_duplicates(["year", "team"]).set_index(["year", "team"]).league
    return pd.DataFrame(
        {f"{s}_home": [home.get((y, t), "unknown") for y, t in zip(year, teams[s])] for s in ("blue", "red")},
        index=games.index,
    )


def tier1_leagues(games, homes):
    at_events = games.league.isin(TIER1_EVENTS)
    return set(homes.blue_home[at_events]) | set(homes.red_home[at_events])
