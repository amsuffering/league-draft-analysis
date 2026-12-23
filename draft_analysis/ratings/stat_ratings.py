"""Player ratings from individual lane stats instead of team wins and losses.

Win/loss can't tell teammates apart: five players who always win together get the same
credit. Lane stats can. Rules:

1. Each player-game is scored by its gold, XP and CS differences at 15 minutes against the
   direct lane opponent, each standardized within role (a support is only compared with
   supports), then averaged.
2. A player's score uses only games in their own league, so LCK players are judged
   against LCK opponents. Recent games count more and few games are pulled toward 0.
3. Leagues are placed relative to each other only by lane matchups at international
   events (Worlds, MSI, First Stand, EWC): if an LCK mid scoring +0.3 at home ties an LPL mid
   scoring +0.3 at home, the two leagues are level. Other cross-league games (regional
   cups, academy and collegiate events) are ignored: they form clusters of lower-tier teams
   that drift relative to the majors. A league with too few international matchups gets no
   global placement — there's no direct evidence for it.

Usage:
    python -m draft_analysis.ratings.stat_ratings
"""
import numpy as np
import pandas as pd

from draft_analysis.data.ingest import ROLES
from draft_analysis.data.leagues import INTERNATIONAL_EVENTS, LEAGUE_LINEAGE, home_leagues, tier1_leagues
from draft_analysis.paths import PROCESSED_DIR, RAW_OE_DIR, versioned
from draft_analysis.ratings.elo import player_key

STATS = ["golddiffat15", "xpdiffat15", "csdiffat15"]
HALF_LIFE_DAYS = 365
PRIOR_GAMES = 20  # a player with n games keeps n / (n + PRIOR_GAMES) of their average
MIN_CROSS_MATCHUPS = 200  # international lane matchups needed for a league to enter the fit
RECENT_DAYS, MIN_RECENT_MATCHUPS = 730, 100  # ...and recently enough to get a global placement


def player_games(games):
    """One row per player per game with lane stats, home league and whether it was a domestic game."""
    path = versioned("player_games").with_suffix(".parquet")
    if not path.exists():
        cols = ["gameid", "position", "side", "playerid", "playername"] + STATS
        raw = pd.concat((pd.read_csv(p, usecols=cols, low_memory=False)
                         for p in sorted(RAW_OE_DIR.glob("*_LoL_esports_match_data_from_OraclesElixir.csv"))))
        raw = raw[raw.position.isin(ROLES)]
        raw.loc[raw.playername == "MISSING", ["playername", "playerid"]] = np.nan
        path.parent.mkdir(parents=True, exist_ok=True)
        raw.to_parquet(path, index=False)
    pg = pd.read_parquet(path)
    pg["player"] = [player_key(i, n) for i, n in zip(pg.playerid, pg.playername)]

    homes = home_leagues(games)
    info = pd.DataFrame({"gameid": games.game_id, "date": games.date, "league": games.league.replace(LEAGUE_LINEAGE),
                         "Blue": homes.blue_home, "Red": homes.red_home})
    pg = pg.merge(info, on="gameid")  # drops games that ingest dropped
    pg["home"] = np.where(pg.side == "Blue", pg.Blue, pg.Red)
    pg["opp_home"] = np.where(pg.side == "Blue", pg.Red, pg.Blue)
    return pg.drop(columns=["Blue", "Red"]).dropna(subset=["player"] + STATS)


def lane_score(pg):
    """Average of the lane stats, each standardized within role."""
    z = [(pg[s] - pg.groupby("position")[s].transform("mean")) / pg.groupby("position")[s].transform("std") for s in STATS]
    return sum(z) / len(z)


def player_scores(pg):
    """Each player's recency-weighted, shrunk average lane score over domestic games."""
    dom = pg[pg.home == pg.league]
    w = 0.5 ** ((pg.date.max() - dom.date).dt.days / HALF_LIFE_DAYS)
    agg = pd.DataFrame({"player": dom.player, "ws": w * dom.score, "w": w}).groupby("player").sum()
    n = dom.groupby("player").size()
    return agg.ws / agg.w * (n / (n + PRIOR_GAMES))


def league_levels(pg, score):
    """Level per league (LCK = 0) from cross-league lane matchups, in lane-score units.

    For a matchup between p (league A) and q (league B): p's score that game ≈
    (score_p + level_A) - (score_q + level_B). Solved by weighted least squares.
    """
    cross = pg[(pg.home != pg.opp_home) & pg.league.isin(INTERNATIONAL_EVENTS)]
    blue = cross[cross.side == "Blue"].set_index(["gameid", "position"])
    red = cross[cross.side == "Red"].set_index(["gameid", "position"]).add_suffix("_opp")
    m = blue[["player", "home", "score", "date"]].join(red[["player_opp", "home_opp"]], how="inner")
    counts = pd.concat([m.home, m.home_opp]).value_counts()
    keep = set(counts[counts >= MIN_CROSS_MATCHUPS].index)
    m = m[m.home.isin(keep) & m.home_opp.isin(keep)]
    # Only place leagues that have been to internationals lately. PCS, VCS and LJL sent teams to
    # Worlds until 2024 but are tier 2 under LCP since 2025; their old level doesn't describe today's players.
    recent = m[m.date >= pg.date.max() - pd.Timedelta(days=RECENT_DAYS)]
    current = set(pd.concat([recent.home, recent.home_opp]).value_counts().loc[lambda c: c >= MIN_RECENT_MATCHUPS].index)

    leagues = sorted(keep)
    index = {lg: i for i, lg in enumerate(leagues)}
    A = np.zeros((len(m) + 1, len(leagues)))
    A[np.arange(len(m)), m.home.map(index)] = 1
    A[np.arange(len(m)), m.home_opp.map(index)] = -1
    b = np.append(m.score - m.player.map(score).fillna(0).to_numpy() + m.player_opp.map(score).fillna(0).to_numpy(), 0)
    w = np.append(0.5 ** ((pg.date.max() - m.date).dt.days.to_numpy() / HALF_LIFE_DAYS), 1e6)
    A[-1, index["LCK"]] = 1  # pin LCK at 0
    sw = np.sqrt(w)
    level = pd.Series(np.linalg.lstsq(A * sw[:, None], b * sw, rcond=None)[0], index=leagues)
    level = (level - level["LCK"])[lambda s: s.index.isin(current)]
    return level, counts


def main():
    games = pd.read_parquet(PROCESSED_DIR / "games.parquet")
    pg = player_games(games)
    pg["score"] = lane_score(pg)
    score = player_scores(pg)
    level, counts = league_levels(pg, score)
    tier1 = tier1_leagues(games, home_leagues(games))

    print("League levels in lane-score units (LCK = 0), leagues with enough cross-league matchups:")
    print(pd.DataFrame({"level": level, "matchups": counts.reindex(level.index), "tier 1": level.index.isin(tier1)})
          .sort_values("level", ascending=False).round(3).to_string())

    latest = pg[pg.home == pg.league].sort_values("date").groupby("player").tail(1).set_index("player")
    out = pd.DataFrame({"name": latest.playername, "role": latest.position, "home": latest.home,
                        "score": score, "level": latest.home.map(level), "last_game": latest.date.dt.date,
                        "games": pg[pg.home == pg.league].groupby("player").size()}).dropna(subset=["name"])
    out["global"] = out.score + out.level
    active = out[(out.games >= 50) & (pd.to_datetime(out.last_game) >= pd.Timestamp("2026-07-01"))]

    ranked = active.dropna(subset=["global"]).sort_values("global", ascending=False).reset_index(drop=True)
    ranked.index += 1
    ranked["tier 1"] = ranked.home.isin(tier1)
    print("\nTop 25 active players by lane stats (global):")
    print(ranked.head(25)[["name", "role", "home", "tier 1", "global", "score", "level", "games"]].round(3).to_string())
    unplaced = active[active.level.isna()].sort_values("score", ascending=False)
    print(f"\n{len(unplaced)} active players are in leagues without enough cross-league matchups and get no global rank.")
    for role in ROLES:
        top = active[(active.home == "LCK") & (active.role == role)].sort_values("score", ascending=False).head(3)
        print(f"LCK {role}: " + ", ".join(f"{n} ({s:+.2f})" for n, s in zip(top.name, top.score)))


if __name__ == "__main__":
    main()
