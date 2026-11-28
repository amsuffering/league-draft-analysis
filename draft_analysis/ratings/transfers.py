"""How much stronger is league B than league A? Measured from players who moved A -> B.

Ratings are measured relative to the player's league average that year, because plain
Elo leagues drift apart in absolute level (leagues that win internationally soak up
points). A player who was +100 above A's average and settles at +20 above B's average
lost 80 relative points by moving. Subtract the relative change similar players in A
see if they stay (regression to the mean: highly rated players tend to drift back
down), and what's left is the gap between the leagues in Elo points.

Usage:
    python -m draft_analysis.ratings.transfers [--engine elo|openskill]
"""
import argparse

import numpy as np
import pandas as pd

from draft_analysis.paths import PROCESSED_DIR
from draft_analysis.ratings.elo import ENGINES, player_history
from draft_analysis.data.leagues import LEAGUE_LINEAGE, home_leagues

N_AFTER = 30  # domestic games in the new league before measuring the settled rating
MIN_MOVES = 15


def domestic_history(games, history):
    """Every player's rating before each domestic game, with that game's home league and stint."""
    h = history.copy()
    homes = home_leagues(games)
    g = h.game.to_numpy()
    h["home"] = np.where(h.side == "blue", homes.blue_home.to_numpy()[g], homes.red_home.to_numpy()[g])
    h = h[h.home == games.league.replace(LEAGUE_LINEAGE).to_numpy()[g]]  # skip international/cup games
    h = h.sort_values(["player", "game"], ignore_index=True)
    new_stint = (h.player != h.player.shift()) | (h.home != h.home.shift())
    h["stint"] = new_stint.cumsum()
    h["pos"] = h.groupby("stint").cumcount()
    h["stint_len"] = h.groupby("stint").game.transform("size")
    h["prev_home"] = h.groupby("player").home.shift().where(new_stint & (h.player == h.player.shift()))
    return h


def value_after(h, col, pos_offset):
    """`col` from `pos_offset` games later in the same stint (NaN if the stint is too short)."""
    later = h[["stint", "pos", col]].assign(pos=h.pos - pos_offset)
    return h[["stint", "pos"]].merge(later, on=["stint", "pos"], how="left")[col].to_numpy()


def league_gaps(games, history):
    """Gap per league pair = the median mover's excess drop.

    Median, not mean: a few extreme moves would otherwise set the gap — veterans dropping a
    tier and dominating (YellOwStaR, Rekkles, Thayger: 380-560 points), or a whole roster
    promoted together and overperforming (Team BDS 2023: three players at once).
    """
    moves = transfer_moves(games, history)
    out = moves.groupby(["prev_home", "home"]).excess_drop.agg(["size", "median", "sem"])
    out["sem"] *= 1.25  # a median is ~25% noisier than a mean of normal-ish data
    out = out[out["size"] >= MIN_MOVES].rename(columns={"size": "moves", "median": "gap_elo", "sem": "se_elo"})
    return out.sort_values("moves", ascending=False)


def transfer_moves(games, history):
    """One row per player move A -> B, with how much more their relative rating dropped than if they'd stayed."""
    h = domestic_history(games, history)
    h["year"] = games.date.dt.year.to_numpy()[h.game]
    league_mean = h.groupby(["home", "year"]).rating.mean()
    h["rel"] = h.rating - league_mean.reindex(pd.MultiIndex.from_arrays([h.home, h.year])).to_numpy()
    h["change"] = value_after(h, "rel", N_AFTER) - h.rel

    # Expected relative change for a player who stays in league A, as a function of where they stand in it.
    stay = h.dropna(subset=["change"])
    fits = {lg: np.polyfit(d.rel, d.change, 1) for lg, d in stay.groupby("home") if len(d) > 200}

    moves = h[(h.pos == 0) & h.prev_home.notna() & h.change.notna() & h.prev_home.isin(list(fits))].copy()
    # At their first game in B the rating is still the one earned in A, so measure it against A's average.
    before = moves.rating - league_mean.reindex(pd.MultiIndex.from_arrays([moves.prev_home, moves.year])).to_numpy()
    after = value_after(h, "rel", N_AFTER)[moves.index]
    moves["expected_if_stayed"] = [np.polyval(fits[a], r) for a, r in zip(moves.prev_home, before)]
    moves["before"], moves["after"] = before, after
    moves["excess_drop"] = moves.expected_if_stayed - (after - before)
    return moves.dropna(subset=["excess_drop"])


def main():
    parser = argparse.ArgumentParser(description="Measure league gaps from players who moved between leagues.")
    parser.add_argument("--engine", choices=ENGINES, default="elo")
    engine = parser.parse_args().engine

    games = pd.read_parquet(PROCESSED_DIR / "games.parquet")
    gaps = league_gaps(games, player_history(games, engine))
    print(f"B stronger than A by gap_elo (rating points per player, {engine}); moves with {N_AFTER}+ games in B:")
    print(gaps.round(0).to_string())


if __name__ == "__main__":
    main()
