"""The web page's server: the same numbers as the command line, and no way to a reserved game."""
import json

import numpy as np
import pandas as pd
import pytest

from draft_analysis.app import server
from draft_analysis.engine.endgame import final_roles, win_prob
from draft_analysis.engine.scorer import PENALTY
from draft_analysis.engine.search import ORDER, move_values
from draft_analysis.paths import PROCESSED_DIR
from draft_analysis.ratings.baseline import TEST_END
from test_endgame import make_scorer

needs_data = pytest.mark.skipif(not (PROCESSED_DIR / "games.parquet").exists(), reason="games.parquet not built")


@pytest.fixture
def scorer(monkeypatch):
    sc = make_scorer(np.random.default_rng(0), 40)
    sc.recent = np.ones_like(sc.coverage)
    monkeypatch.setattr(server, "scorer_for", lambda row: sc)
    return sc


def unpenalize(sc, out):
    """The made-up champions often fit no allowed role; the page leaves that penalty out."""
    odd = [sum(r[s] is not None and r[s]["champion"] in out["odd_picks"] for r in out["lineup"]) for s in ("blue", "red")]
    return PENALTY * (odd[0] - odd[1])


@pytest.mark.parametrize("step", [0, 6, 12, 16, 19])
def test_evaluate_matches_the_search(scorer, step):
    moves = [None, *scorer.names[:step]][:step]
    out = json.loads(json.dumps(server.evaluate("red", moves, actual="C39", has_actual=True), allow_nan=False))
    st = server.position(scorer, "red", moves, [])
    assert (out["side"], out["kind"]) == st.to_move()
    p = 100 * win_prob(move_values(scorer, st)[1] + unpenalize(scorer, out), out["side"])
    assert out["suggestions"][0]["win"] == pytest.approx(p.max())
    assert out["actual"]["cost"] == pytest.approx(p.max() - out["actual"]["win"])


def test_completed_draft(scorer):
    out = server.evaluate("blue", scorer.names[:20])
    z = final_roles(scorer, server.position(scorer, "blue", scorer.names[:20], []).draft())[1] + unpenalize(scorer, out)
    assert out["odd_picks"]  # so this also covers the penalty
    assert out["complete"] and out["blue_win"] == pytest.approx(100 * win_prob(z, "blue"))
    # side + ratings + lanes (once) + duos add up to the draft's logit
    total = out["side_points"]
    for r in out["lineup"]:
        total += r["blue"]["rating"] - r["red"]["rating"] + r["blue"]["lane"]
        total += (r["blue"]["duo"] - r["red"]["duo"]) if r["role"] == "bot" else 0
    assert total / server.POINTS == pytest.approx(z, abs=1e-5)


@pytest.mark.parametrize("moves, fearless", [(["C01", "C01"], []), (["C01"], ["C01"]), (["nobody"], []), ([None] * 7, [])])
def test_impossible_drafts_are_refused(scorer, moves, fearless):
    with pytest.raises(server.BadRequest):
        server.position(scorer, "blue", moves, fearless)


@needs_data
def test_reserved_games_are_not_offered():
    games = pd.read_parquet(PROCESSED_DIR / "games.parquet", columns=["date"])
    reserved = np.flatnonzero((games.date >= TEST_END).to_numpy())
    assert len(server.replayable()) and not np.isin(server.replayable(), reserved).any()
    if len(reserved):
        with pytest.raises(server.BadRequest):
            server.scorer_for(int(reserved[0]))


@needs_data
def test_real_draft_has_every_move():
    game = server.one_game(int(server.replayable()[-1]))
    assert len(game["moves"]) == len(ORDER)
    assert not any("player" in k for k in game)


@needs_data
def test_a_flex_pick_moves_its_team_around():
    """TES vs BLG: Maokai goes jungle, which moves Ambessa from jungle to top."""
    game = server.one_game(100297)
    if game["moves"][18] != "Maokai":
        pytest.skip("games.parquet has different rows now")
    out = server.evaluate(game["first"], game["moves"][:18], game["fearless"], 100297, "Maokai", True)
    assert out["actual"]["role"] == "jng" and out["actual"]["lane_vs"] == "Pantheon"
    zed = next(x for x in out["suggestions"] if x["champion"] == "Zed")
    assert zed["role"] == "mid" and zed["lane_vs"] == "Syndra"  # Syndra doesn't dodge him by going bot
