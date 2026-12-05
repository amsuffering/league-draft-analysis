"""Turn raw Oracle's Elixir CSVs into one row per game with the full draft.

Oracle's Elixir has 12 rows per game: per side, 5 player rows (who played which
champion in which role) and 1 team row (bans and picks, in the order that team
made them). Combined with which side had first pick, that is the full draft.

Usage:
    python -m draft_analysis.data.ingest
Run time: ~1 min.
"""
import numpy as np
import pandas as pd

from draft_analysis.paths import PROCESSED_DIR, RAW_OE_DIR

ROLES = ["top", "jng", "mid", "bot", "sup"]
SIDES = ["Blue", "Red"]
GAME_COLS = {
    "gameid": "game_id",
    "datacompleteness": "data_completeness",
    "league": "league",
    "year": "season",  # competition season, not calendar year: fall qualifiers count toward next year
    "split": "split",
    "playoffs": "playoffs",
    "date": "date",
    "game": "game_in_series",
    "patch": "patch",
}


def load_raw():
    paths = sorted(RAW_OE_DIR.glob("*_LoL_esports_match_data_from_OraclesElixir.csv"))
    if not paths:
        raise SystemExit(f"No CSVs in {RAW_OE_DIR}; run `python -m draft_analysis.data.download` first.")
    # Patch must stay a string: "13.10" and "13.01" are different patches.
    return pd.concat((pd.read_csv(p, dtype={"patch": str}, low_memory=False) for p in paths), ignore_index=True)


def build_games(raw):
    raw = raw.copy()
    # "MISSING" is a placeholder that shares one fake player id; don't let it look like a real player.
    missing = raw.playername == "MISSING"
    raw.loc[missing, ["playername", "playerid"]] = np.nan

    team_rows = raw[raw.position == "team"]
    player_rows = raw[raw.position != "team"]
    blue = team_rows[team_rows.side == "Blue"].set_index("gameid")

    games = blue[list(GAME_COLS)[1:]].copy()
    games["date"] = pd.to_datetime(games["date"])
    games["blue_win"] = blue["result"]
    # First pick is a separate choice from side since 2026, so the draft order hangs off this, not side.
    games["first_pick_side"] = blue["firstPick"].map({1: "Blue", 0: "Red"})

    for side in SIDES:
        s = side.lower()
        team = team_rows[team_rows.side == side].set_index("gameid")
        games[f"{s}_team"] = team["teamname"]
        games[f"{s}_team_id"] = team["teamid"]
        for i in range(1, 6):
            games[f"{s}_ban{i}"] = team[f"ban{i}"]
        for i in range(1, 6):
            games[f"{s}_pick{i}"] = team[f"pick{i}"]
        players = player_rows[player_rows.side == side].pivot(
            index="gameid", columns="position", values=["champion", "playername", "playerid"]
        )
        for role in ROLES:
            games[f"{s}_{role}_champion"] = players["champion"][role]
            games[f"{s}_{role}_player"] = players["playername"][role]
            games[f"{s}_{role}_player_id"] = players["playerid"][role]

    games = drop_inconsistent(games, team_rows)
    games.index.name = "gameid"
    return games.reset_index().rename(columns=GAME_COLS).sort_values("date", ignore_index=True)


def drop_inconsistent(games, team_rows):
    """Drop the handful of games whose data contradicts itself."""
    all_bans = [f"{s}_ban{i}" for s in ("blue", "red") for i in range(1, 6)]
    played = {s: [f"{s}_{role}_champion" for role in ROLES] for s in ("blue", "red")}
    mismatch = pd.Series(False, index=games.index)
    for s in ("blue", "red"):
        picks = games[[f"{s}_pick{i}" for i in range(1, 6)]]
        has_order = picks.notna().all(axis=1)
        mismatch |= has_order & (picks.apply(frozenset, axis=1) != games[played[s]].apply(frozenset, axis=1))
    all_played = games[played["blue"] + played["red"]]

    checks = {
        "no single winner (remake/bugged game)": team_rows.groupby("gameid")["result"].sum().reindex(games.index) != 1,
        "pick list doesn't match champions played": mismatch,
        "champion both banned and picked": pd.concat(
            [all_played.eq(games[b], axis=0).any(axis=1) for b in all_bans], axis=1
        ).any(axis=1),
    }
    bad = pd.Series(False, index=games.index)
    for reason, mask in checks.items():
        print(f"dropping {mask.sum()} games: {reason}")
        bad |= mask
    return games[~bad]


def main():
    games = build_games(load_raw())
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out = PROCESSED_DIR / "games.parquet"
    games.to_parquet(out, index=False)
    print(f"wrote {len(games)} games to {out}")


if __name__ == "__main__":
    main()
