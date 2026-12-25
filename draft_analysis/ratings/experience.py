"""How new each player is to pro play and to the champion they picked, as team terms for the joint fit.

Why: the joint ratings start a newcomer at their league's average, and newcomers play worse than that. Each player in one of
their first pro games costs their team, and the cost fades with experience. The same goes for a champion the player has never
played in a pro game. These terms belong to the players, not the draft: the tool judges drafts with both teams equal, so they
only keep champion ratings from being blamed for who played them.

Counts are career games in the data before the game's day. Bins instead of a curve, one learned weight each.
"""
from collections import defaultdict

import numpy as np

from draft_analysis.data.ingest import ROLES
from draft_analysis.ratings.elo import rosters

CAREER = (0, 5, 10, 20, 40, 80, 160)  # career games: 0-4, 5-9, ..., 80-159. Players with 160 or more are the reference
ON_CHAMPION = (0, 1, 3, 8, 20)  # games on the picked champion: none, 1-2, 3-7, 8-19. 20 or more is the reference
SIDE = np.r_[np.ones(5), -np.ones(5)]


def counts(games):
    """games x 10 slots (blue top..sup, red top..sup): career games and games on the picked champion, both before the
    day of the game. nan for a player the data can't name."""
    teams = rosters(games)
    picks = np.c_[tuple(games[f"{s}_{r}_champion"].to_numpy() for s in ("blue", "red") for r in ROLES)]
    day = games.date.dt.floor("D").to_numpy()
    career, champion = np.full((len(games), 10), np.nan), np.full((len(games), 10), np.nan)
    played = defaultdict(int)
    starts = np.r_[0, np.where(day[1:] != day[:-1])[0] + 1, len(games)]
    for a, b in zip(starts[:-1], starts[1:]):
        slots = [(g, k, p) for g in range(a, b) for k, p in enumerate(teams["blue"][g] + teams["red"][g]) if p is not None]
        for g, k, p in slots:
            career[g, k], champion[g, k] = played[p], played[p, picks[g, k]]
        for g, k, p in slots:
            played[p] += 1
            played[p, picks[g, k]] += 1
    return career, champion


def share_per_bin(count, bins):
    """games x bins: share of blue's five players in each bin, minus red's."""
    return np.stack([(((count >= lo) & (count < hi)) * SIDE).sum(1) / 5 for lo, hi in zip(bins[:-1], bins[1:])], 1)


def experience_terms(games):
    """games x 10: the newcomer bins, then the bins for the picked champion."""
    career, champion = counts(games)
    return np.c_[share_per_bin(career, CAREER), share_per_bin(champion, ON_CHAMPION)]
