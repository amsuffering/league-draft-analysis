"""How a game was won, as a second look at team strength.

Why: a win or loss says little about one game's teams. The final gold, towers, kills and farm say about 2.5 times as much: on
2018-2023 games the win alone correlates 0.33 with how strong the teams were rated beforehand, all stats together 0.48. So the
joint fit (joint_ratings.py) also gets one number per game, the margin: the mix of stats that says most about strength,

    margin = a * (blue strength - red strength + side) + what the champions do to the stats + noise.

- The mix is learned on 2018-2023 only, by ridge regression of the strength difference forecast *before* each game on the stats
  that game ended with. The forecast never saw the game, so a stat gets weight only for what it says about the teams.
- Champions get terms of their own here (one per champion, role and year): farm-heavy or bloody champions change how a win looks
  without making it likelier. Letting the margin teach champion strength made predictions worse: the draft part doubled the
  farm-heavy champions (design_notes.md).
- Leagues without 15-minute stats (LPL) still have the final ones, so each game uses the richest set of stats it has.

The win counts fully next to it, so a game is used twice and the ratings come out too large: about 0.7 of a difference shows up in
results. draft_model.rescale_ratings corrects that. Counting only what the margin says beyond the win did worse.
"""
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from draft_analysis.data.ingest import ROLES
from draft_analysis.paths import RAW_OE_DIR, versioned

LEARN = ("2018-01-01", "2024-01-01")  # the mix of stats comes from these games
# Final totals every league has, then the ones a few games lack, then gold, XP and CS differences during the game.
CORE = ["win", "gold_ratio", "gold_per_min", "win_speed", "kills", "kills_per_min", "towers", "dragons", "barons", "damage", "cs"]
FINAL = CORE + ["inhibitors", "vision", "wards_killed", "wards_placed"]
TIMED = ["golddiffat10", "golddiffat15", "golddiffat20", "golddiffat25", "xpdiffat15", "xpdiffat25", "csdiffat15"]
SETS = [FINAL + TIMED, FINAL, CORE]
RAW = {"damagetochampions": "damage", "total cs": "cs", "visionscore": "vision", "wardskilled": "wards_killed", "wardsplaced": "wards_placed"}


def team_stats(games):
    """One row per game: each stat blue minus red (or as a log ratio), nan where Oracle's Elixir has none."""
    path = versioned("team_stats").with_suffix(".parquet")
    if not path.exists():
        cols = ["gameid", "side", "position", "totalgold", "gamelength", "kills", "towers", "dragons", "barons", "inhibitors", *RAW, *TIMED]
        raw = pd.concat((pd.read_csv(p, usecols=cols, low_memory=False)
                         for p in sorted(RAW_OE_DIR.glob("*_LoL_esports_match_data_from_OraclesElixir.csv"))))
        # LPL's team rows lack some stats that its player rows have, so those are summed over the players
        players = raw[raw.position != "team"].groupby(["gameid", "side"])[list(RAW)].sum(min_count=5)
        teams = raw[raw.position == "team"].drop(columns=["position", *RAW]).drop_duplicates(["gameid", "side"]).set_index(["gameid", "side"])
        path.parent.mkdir(parents=True, exist_ok=True)
        teams.join(players).reset_index().to_parquet(path, index=False)
    t = pd.read_parquet(path).set_index(["gameid", "side"]).astype(float)
    blue, red = (t.xs(s, level="side").reindex(games.game_id) for s in ("Blue", "Red"))
    minutes = blue.gamelength.to_numpy() / 60
    x = pd.DataFrame({"win": 2.0 * games.blue_win.to_numpy() - 1}, index=games.index)
    x["gold_ratio"] = np.log(blue.totalgold.to_numpy() / red.totalgold.to_numpy())
    x["gold_per_min"] = (blue.totalgold.to_numpy() - red.totalgold.to_numpy()) / minutes
    x["win_speed"] = x.win * 30 / minutes
    for c in ("kills", "towers", "dragons", "barons", "inhibitors"):
        x[c] = blue[c].to_numpy() - red[c].to_numpy()
    x["kills_per_min"] = x.kills / minutes
    for c, name in RAW.items():
        x[name] = np.log((blue[c].to_numpy() + 1) / (red[c].to_numpy() + 1))
    for c in TIMED:
        x[c] = blue[c].to_numpy() / 1000  # the blue row is already blue minus red
    return x.replace([np.inf, -np.inf], np.nan)


def margins(games, forecast):
    """[(margin per game, a, noise sd)], one entry per set of stats, nan for games another set covers. forecast: blue minus red
    strength in logits, predicted before each game of LEARN (draft_model.strength_forecast), nan elsewhere."""
    x, out, left = team_stats(games), [], np.ones(len(games), bool)
    learn = np.isfinite(forecast) & ((games.date >= LEARN[0]) & (games.date < LEARN[1])).to_numpy()
    for cols in SETS:
        have = x[cols].notna().all(axis=1).to_numpy()
        m = have & learn
        mix = make_pipeline(StandardScaler(), RidgeCV(np.logspace(-1, 4, 8))).fit(x.loc[m, cols], forecast[m])
        fitted = mix.predict(x.loc[m, cols])
        a = np.cov(fitted, forecast[m])[0, 1] / forecast[m].var()
        value = np.full(len(games), np.nan)
        value[have & left] = mix.predict(x.loc[have & left, cols])
        out.append((value - fitted.mean() + a * SIDE, a, float(np.std(fitted - a * forecast[m]))))
        left &= ~have
    return out


SIDE = 0.12  # blue's average edge in logits, about what the fit finds: margins are centred on it, because the model adds side to them


def champion_styles(games):
    """games x (champion, role, year): +1 for each blue champion, -1 for each red."""
    n, rows, keys, signs = len(games), [], [], []
    for side, sign in (("blue", 1.0), ("red", -1.0)):
        for r in ROLES:
            rows.append(np.arange(n))
            keys.append(games[f"{side}_{r}_champion"].to_numpy() + "|" + r + "|" + games.date.dt.year.astype(str).to_numpy())
            signs.append(np.full(n, sign))
    col, names = pd.factorize(np.concatenate(keys))
    return sp.csr_matrix((np.concatenate(signs), (np.concatenate(rows), col)), shape=(n, len(names)))
