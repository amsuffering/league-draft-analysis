"""The phase-2 ban search against a slow, separate brute force on small made-up champion pools."""
import numpy as np
import pandas as pd
import pytest

from draft_analysis.engine.endgame import final_roles, solve, win_prob
from draft_analysis.engine import search
from draft_analysis.engine.scorer import Scorer
from draft_analysis.engine.search import GRID, ORDER, PASS, PHASE2_BANS, Phase2, State, example_row, move_values, phase2_moves
from draft_analysis.engine.strength_table import load_table
from draft_analysis.paths import PROCESSED_DIR
from draft_analysis.ratings.baseline import TEST_END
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


def test_example_never_replays_reserved_games():
    """Rows: an older full draft, the last one before TEST_END, one without a full pick order, two reserved ones."""
    end = pd.Timestamp(TEST_END)
    second, day = pd.Timedelta(seconds=1), pd.Timedelta(days=1)
    games = pd.DataFrame({"date": [end - day, end - 2 * second, end - second, end, end + day], "first_pick_side": "Blue"})
    games = games.assign(**{f"{s}_pick{i}": "Ashe" for s in ("blue", "red") for i in range(1, 6)})
    games.loc[2, "red_pick5"] = None
    assert example_row(games) == 1
    assert example_row(games, 0) == 0
    for row in (2, 3, 4, -1, 5):
        with pytest.raises(SystemExit):
            example_row(games, row)


@pytest.mark.parametrize("args, row", [([], None), (["-n", "100297"], 100297)])
def test_example_command_passes_the_row_on(monkeypatch, args, row):
    asked = []
    monkeypatch.setattr(search, "example", asked.append)
    monkeypatch.setattr("sys.argv", ["search", "example", *args])
    search.main()
    assert asked == [row]


def test_first_phase_values_dont_jump():
    """Playing the search's own best move shouldn't change the value. One greedy play-out per move used to swing it by
    5 points in a draft (blue 51% before red's best first ban, 57% after)."""
    if not (PROCESSED_DIR / "games.parquet").exists():
        pytest.skip("games.parquet not built")
    games = pd.read_parquet(PROCESSED_DIR / "games.parquet")
    row = games.iloc[example_row(games)]
    sc = Scorer(*load_table(row.date.strftime("%Y-%m-01"), row.patch, games, pairs=True))
    st, blue = State("red", {"blue": [], "red": []}), []
    for _ in range(PHASE2_BANS):
        moves, z = move_values(sc, st)
        best = (z.argmax if st.to_move()[0] == "blue" else z.argmin)()
        blue.append(100 * win_prob(z[best], "blue"))
        st = st.after(int(moves[best]))
    assert np.abs(np.diff(blue)).max() < 2
