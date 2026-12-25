"""Positions for a blind review: early picks where the pros and the tool disagree most, without saying which is whose.

The tool says pros lose ~3.8 win% points per early pick. Results can't settle who is right: they only show how the picks
pros made did, never the ones the tool wanted. League knowledge can, if it comes before the tool's opinion: Arvind picks
one of two champions and gives a reason (REASONS), and only then sees which was the tool's. Reasons that keep coming back
point at what the model is missing.

Each position is the real 2026 draft up to one of the first six picks (before TEST_END, tool on the fit from before the game's month),
with two options in random order. At most one position per game and CAP per champion on either side, or a few champions
the tool overrates would fill the list. Real picks in a role the tool doesn't allow are left out: that's a known limit,
not a disagreement about strength.

Writes data/blind_review/positions.json (safe to look at) and key.json (row in games.parquet, whose pick is whose, cost).

Usage:
    python -m draft_analysis.analysis.blind_review [-n 40] [--games 240]    # ~1 min
"""
import argparse
import json
from collections import Counter
from multiprocessing import get_context

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from draft_analysis.data.ingest import ROLES
from draft_analysis.engine import search
from draft_analysis.engine.endgame import win_prob
from draft_analysis.engine.scorer import Scorer
from draft_analysis.engine.search import DEPTH, ORDER, PASS, PHASE2_BANS, WIDTH, game_state, pick_confidence, role_gains, roles_so_far, shallow, shallow_moves
from draft_analysis.engine.strength_table import load_table
from draft_analysis.model.champions import fearless_locks
from draft_analysis.paths import DATA_DIR, PROCESSED_DIR

OUT = DATA_DIR / "blind_review"
CAP = 2
REASONS = {"comp": "fits or completes the team better", "matchup": "better into what the enemy has or will pick",
           "safe": "safer this early (hard to counter, or a flex)", "strength": "simply the stronger champion right now",
           "execution": "the other one is too hard to play well", "deny": "keeps it from the enemy", "other": "something else (say what)"}
_POOL = {}


def disagreements(g):
    """The six early picks of one game: (cost of the real pick in win% points, step, tool's pick, real pick, their roles, p)."""
    games, locks, scorers = _POOL["games"], _POOL["locks"], _POOL["scorers"]
    row, out = games.iloc[g], []
    sc = scorers[row.date.strftime("%Y-%m-01"), row.patch]
    with threadpool_limits(1):
        for step in range(6, PHASE2_BANS):
            st = game_state(sc, row, locks[g], step)
            side, _ = st.to_move()
            real = game_state(sc, row, locks[g], step + 1).picks[side][-1]
            fills = role_gains(sc, roles_so_far(sc, st.picks), side)
            if fills[real].max() < -1:  # only fits a role the tool doesn't allow (scorer.PENALTY)
                continue
            moves, z = shallow_moves(sc, st)
            if real not in moves:
                moves, z = np.r_[moves, real], np.r_[z, shallow(sc, st.after(real), DEPTH - 1, WIDTH)]
            p = 100 * win_prob(z, side)
            best, r = p.argmax(), list(moves).index(real)
            if best != r:
                out.append((p[best] - p[r], g, step, int(moves[best]), int(real), *(ROLES[fills[moves[i]].argmax()] for i in (best, r)),
                            pick_confidence(sc, st, moves, z)[0][r]))
    return out


def main():
    parser = argparse.ArgumentParser(description="Positions for a blind review of early picks.")
    parser.add_argument("-n", type=int, default=40, help="positions")
    parser.add_argument("--games", type=int, default=240, help="games to look through")
    args = parser.parse_args()
    games = pd.read_parquet(PROCESSED_DIR / "games.parquet")
    sample = search.sample_games(games, args.games, seed=12)
    keys = {(games.date.iat[g].strftime("%Y-%m-01"), games.patch.iat[g]) for g in sample}
    _POOL.update(games=games, locks=fearless_locks(games), scorers={k: Scorer(*load_table(*k, games=games, pairs=True)) for k in keys})
    with get_context("fork").Pool(6) as pool:
        found = sorted((x for xs in pool.map(disagreements, sample, chunksize=4) for x in xs), reverse=True)
    positions, key, used, seen = [], {}, set(), Counter()
    rng = np.random.default_rng(0)
    for cost, g, step, tool, real, tool_role, real_role, p in found:
        row = games.iloc[g]
        sc = _POOL["scorers"][row.date.strftime("%Y-%m-01"), row.patch]
        name = lambda c: None if c == PASS else sc.names[c]
        if len(positions) == args.n or g in used or max(seen["tool", tool], seen["real", real]) >= CAP:
            continue
        used.add(g)
        seen.update([("tool", tool), ("real", real)])
        st = game_state(sc, row, _POOL["locks"][g], step)
        bans, picks = iter(st.bans), {s: iter(st.picks[s]) for s in st.picks}
        options = [{"champion": name(tool), "role": tool_role}, {"champion": name(real), "role": real_role}]
        positions.append({"patch": row.patch, "first": st.first, "side": st.to_move()[0], "fearless": sorted(_POOL["locks"][g]),
                          "moves": [name(next(bans if kind == "ban" else picks[st.team(t)])) for t, kind in ORDER[:step]],
                          "options": [options[i] for i in rng.permutation(2)],
                          "_key": {"game": int(g), "tool": name(tool), "real": name(real), "cost": round(float(cost), 2), "tool_beats_real": round(float(p), 2)}})
    for i, k in enumerate(rng.permutation(len(positions)), 1):  # not sorted by size
        positions[k]["id"] = i
        key[i] = positions[k].pop("_key")
    OUT.mkdir(parents=True, exist_ok=True)
    positions.sort(key=lambda x: x["id"])
    (OUT / "positions.json").write_text(json.dumps({"reasons": REASONS, "positions": positions}, indent=1))
    (OUT / "key.json").write_text(json.dumps(key, indent=1))
    costs = [k["cost"] for k in key.values()]
    print(f"{len(positions)} positions from {len(sample)} games; the tool prefers its pick by {min(costs):.1f} to {max(costs):.1f} points. Saved to {OUT}")


if __name__ == "__main__":
    main()
