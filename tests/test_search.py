"""The phase-2 ban search against a slow, separate brute force on small made-up champion pools."""
import numpy as np
import pytest

from draft_analysis.engine.endgame import final_roles, solve
from draft_analysis.engine.search import GRID, ORDER, PASS, PHASE2_BANS, Phase2, State, phase2_moves
from test_endgame import make_scorer


def start(rng, n, playable):
    sc = make_scorer(rng, n, playable=playable)
    order = [int(c) for c in rng.permutation(n)]
    return sc, State(("blue", "red")[int(rng.integers(2))], {"blue": order[:3], "red": order[3:6]}, [PASS] * 6)


def slow_value(sc, st, memo):
    """Blue logit under best play: every legal move to the end of the draft (test_endgame.py checks final_roles)."""
    done = st.step == len(ORDER)  # then bans no longer matter
    key = st.step, *(frozenset(x) for x in ((() if done else st.gone()), st.picks["blue"], st.picks["red"]))
    if key not in memo:
        if done:
            memo[key] = final_roles(sc, st.draft())[1]
        else:
            side, kind = st.to_move()
            left = [int(c) for c in st.draft().available(len(sc.names))] + [PASS] * (kind == "ban")
            memo[key] = (max if side == "blue" else min)(slow_value(sc, st.after(c), memo) for c in left)
    return memo[key]


@pytest.mark.parametrize("seed", range(8))
def test_ban_values_match_brute_force(seed):
    sc, st = start(np.random.default_rng(seed), 14, (0.45, 0.6)[seed % 2])
    st = State(st.first, st.picks, st.bans + [PASS] * (1 + seed % 2))  # 3 or 2 bans to go
    moves, z = phase2_moves(sc, st, dict(n=99, counters=1, replies=1, duos=1))  # every champion in the pool
    memo = {}
    for c, v in zip(moves, z):
        assert abs(v - slow_value(sc, st.after(int(c)), memo)) <= GRID + 1e-5


def test_endgame_table_matches_the_solver():
    for seed in range(6):
        sc, st = start(np.random.default_rng(seed), 40, 0.4)
        p = Phase2(sc, st, dict(n=99, counters=1, replies=1, duos=1))
        z = solve(sc, st.draft())[1]
        assert len(p.U) == 34 and ORDER[PHASE2_BANS + 4] == ("S", "pick")
        assert np.isclose(p.logit(p.end_value(p.full)), z.max() if st.team("S") == "blue" else z.min(), atol=1e-5)
