"""The web page's server: the same numbers as the command line, and no way to a reserved game."""
import json

import numpy as np
import pandas as pd
import pytest

from draft_analysis.app import server
from draft_analysis.data.ingest import ROLES
from draft_analysis.engine.endgame import final_roles, win_prob
from draft_analysis.engine.scorer import PENALTY
from draft_analysis.engine.search import ORDER, clear_best, move_values, pick_confidence
from draft_analysis.paths import PROCESSED_DIR
from draft_analysis.ratings.baseline import TEST_END
from test_endgame import make_scorer

needs_data = pytest.mark.skipif(not (PROCESSED_DIR / "games.parquet").exists(), reason="games.parquet not built")


@pytest.fixture
def scorer(monkeypatch):
    sc = make_scorer(np.random.default_rng(0), 40)
    sc.recent = np.ones_like(sc.coverage)
    monkeypatch.setattr(server, "scorer_for", lambda row: sc)
    sc.soloq = np.zeros_like(sc.coverage)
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


@pytest.mark.parametrize("step", [0, 8, 12, 17])
def test_hover_card_agrees_with_the_analysis(scorer, step):
    moves = [None, *scorer.names[:step]][:step]
    out = json.loads(json.dumps(server.evaluate("blue", moves, actual="C39", has_actual=True), allow_nan=False))
    assert set(out["pool"]) == set(scorer.names) - set(moves)
    for s in [*out["suggestions"], out["actual"]]:
        card = out["pool"].get(s["champion"])
        if card and card["roles"]:
            assert card["win"] == pytest.approx(s["win"])
            assert card["roles"][0] == {k: s[k] for k in card["roles"][0] if k != "outlook"} | {
                k: v for k, v in card["roles"][0].items() if k == "outlook"}  # the likeliest role comes first


def test_a_flex_champion_gets_a_card_line_per_open_role(scorer):
    top, jng = 0, 1
    scorer.eligible[:2] = [[True, True, False, False, False], [True, False, False, False, False]]
    scorer.search_value = np.where(scorer.eligible, scorer.value, scorer.value - PENALTY)
    roles = lambda moves: {o["role"] for o in server.evaluate("blue", moves)["pool"][scorer.names[top]]["roles"]}
    bans = [None] * 6
    assert roles(bans) == {"top", "jng"}
    # C01 only plays top, and the first-pick team is on the clock again at pick 4
    others = [scorer.names[i] for i in (10, 11)]
    assert roles([*bans, scorer.names[jng], *others]) == {"jng"}


def test_a_flex_pick_stays_flex_until_a_teammate_takes_a_role(scorer):
    scorer.eligible[:3] = [[True, True, False, False, False], [True, False, False, False, False], [True, False, False, False, False]]
    scorer.search_value = np.where(scorer.eligible, scorer.value, scorer.value - PENALTY)
    flex, top, enemy_top = scorer.names[:3]
    picks = lambda *names: set(server.evaluate("blue", [None] * 6 + list(names))["possible_roles"][flex])
    assert picks(flex) == picks(flex, enemy_top, scorer.names[9]) == {"top", "jng"}
    assert picks(flex, enemy_top, scorer.names[9], top) == {"jng"}


def test_soloq_only_roles_are_shown_apart(scorer):
    """Annie support: common in SoloQ, not allowed by the model, and gone once a teammate takes support."""
    mid, sup = [False, False, True, False, False], [False, False, False, False, True]
    scorer.eligible[:2] = [mid, sup]
    scorer.search_value = np.where(scorer.eligible, scorer.value, scorer.value - PENALTY)
    scorer.soloq[0, 4] = 0.12
    flex, support = scorer.names[:2]
    alone = server.possible_roles(scorer, [0])
    assert alone == {"possible_roles": {flex: ["mid"]}, "soloq_roles": {flex: ["sup"]}}
    assert server.possible_roles(scorer, [0, 1])["soloq_roles"] == {flex: [], support: []}


def test_early_picks_are_options_without_an_order(scorer):
    moves = [None] * 6 + scorer.names[:2]
    out = server.evaluate("blue", moves)
    names, z = move_values(scorer, server.position(scorer, "blue", moves, []))
    best = [scorer.names[c] for c in names[np.argsort(z if out["side"] == "blue" else -z)[::-1]]]
    fits = [n for n in best if out["pool"][n]["roles"]]
    assert set(out["options"]) == set(fits[:server.OPTIONS])
    where = [(ROLES.index(out["pool"][n]["roles"][0]["role"]), n) for n in out["options"]]
    assert where == sorted(where)  # by role, then name
    assert "group" not in out["pool"][best[0]] and "beaten" not in out["pool"][best[0]]
    for later in ([None] * 5, [None, *scorer.names[:15]], [None, *scorer.names[:16]]):  # bans and the last picks keep theirs
        assert "options" not in server.evaluate("blue", later)


def test_only_a_clearly_better_early_pick_is_called_out(scorer):
    """It's the tool's own best pick, judged by the tool's own certainty (search.clear_best)."""
    moves = [None] * 6
    st = server.position(scorer, "blue", moves, [])
    c, r = 30, int(scorer.search_value[30].argmax())
    called = []
    for lead in (0, 5):  # a champion like the others, then one far above them
        scorer.value[c, r] += lead
        scorer.search_value[c, r] += lead
        out = server.evaluate("blue", moves)
        root, z = move_values(scorer, st)
        sure = clear_best(pick_confidence(scorer, st, root, z)[0])
        assert out["clear"] == (out["suggestions"][0]["champion"] if sure else None)
        assert len(out["options"]) == server.OPTIONS  # the alternatives stay
        called.append(out["clear"])
    assert called == [None, scorer.names[c]] and called[1] in out["options"]


def test_outlook_only_names_champions_that_can_still_come(scorer):
    moves = [None] * 6 + scorer.names[:3]
    out = server.evaluate("blue", moves)
    main = dict(zip(scorer.names, scorer.search_value.argmax(1)))
    taken = {s: {i for i, r in enumerate(out["lineup"]) if r[s]} for s in ("blue", "red")}
    mine, theirs = taken[out["side"]], taken["red" if out["side"] == "blue" else "blue"]
    seen = 0
    for x in out["pool"].values():
        for o in x["roles"]:
            for k, names in o["outlook"].items():
                seen += len(names)
                assert not set(names) & set(moves) and not {main[n] for n in names} & (mine if k == "with" else theirs)
    assert seen


def test_ties_are_the_command_lines(scorer):
    moves = [None, *scorer.names[:17]][:17]
    pool = server.evaluate("blue", moves)["pool"]
    st = server.position(scorer, "blue", moves, [])
    root, z = move_values(scorer, st)
    beaten, group = pick_confidence(scorer, st, root, z)
    assert [pool[scorer.names[c]]["group"] for c in root] == group.tolist()
    assert [pool[scorer.names[c]]["beaten"] for c in root] == pytest.approx(beaten)
    assert "group" not in server.evaluate("blue", moves[:13])["pool"]["C39"]  # bans have none


@pytest.fixture
def review(scorer, tmp_path, monkeypatch):
    """One made-up position; the server may only say whose pick is whose after the answer."""
    names = scorer.names
    options = [{"champion": names[i], "role": "top"} for i in (20, 21)]
    (tmp_path / "positions.json").write_text(json.dumps({"reasons": {"comp": "", "other": ""}, "positions": [
        {"id": 7, "patch": "16.1", "first": "blue", "side": "red", "fearless": [], "moves": names[:7], "options": options}]}))
    (tmp_path / "key.json").write_text(json.dumps({"7": {"game": 5, "tool": names[21], "real": names[20], "cost": 6.0, "tool_beats_real": 0.9}}))
    monkeypatch.setattr(server, "REVIEW", tmp_path)
    scorer.eligible[20:22] = [[True, True, False, False, False], [True, False, False, False, False]]
    monkeypatch.setattr(server, "game_row", lambda row: {"row": row, "blue": "Team A"})
    return names


def test_review_keeps_its_key_until_the_answer(review):
    before = server.review_position(7)
    assert before["key"] is None and before["answer"] is None
    assert not any(word in json.dumps([before, server.review()]) for word in ("tool", "real", "cost", "Team A", '"game"'))
    assert server.unreviewed() == [5]
    after = server.save_review(7, {"choice": review[20], "reason": "comp", "note": " x "})
    assert after["key"]["tool"] == review[21] and after["key"]["blue"] == "Team A"
    assert json.loads((server.REVIEW / "answers.json").read_text()) == {"7": {"choice": review[20], "reason": "comp", "note": "x"}}
    assert server.unreviewed() == []
    with pytest.raises(server.BadRequest):  # changing it after seeing the key would defeat the point
        server.save_review(7, {"choice": review[21], "reason": "comp"})


@pytest.mark.parametrize("answer", [{"choice": "C30", "reason": "comp"}, {"choice": "C20"}, {"choice": "C20", "reason": "other"}, {}])
def test_unfinished_review_answers_are_refused(review, answer):
    with pytest.raises(server.BadRequest):
        server.save_review(7, answer)
    assert not (server.REVIEW / "answers.json").exists()


def test_completed_draft(scorer):
    out = server.evaluate("blue", scorer.names[:20])
    z = final_roles(scorer, server.position(scorer, "blue", scorer.names[:20], []).draft())[1] + unpenalize(scorer, out)
    assert out["odd_picks"]  # so this also covers the penalty
    assert out["complete"] and out["blue_win"] == pytest.approx(100 * win_prob(z, "blue"))
    # side + ratings + lanes (once) + duos + themes add up to the draft's logit. Halving the difference counts each pair of
    # themes once: teammates show it twice on one side, enemies once on each side with opposite signs.
    total = out["side_points"]
    for r in out["lineup"]:
        total += r["blue"]["rating"] - r["red"]["rating"] + r["blue"]["lane"] + (r["blue"]["themes"] - r["red"]["themes"]) / 2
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
    zed = out["pool"]["Zed"]["roles"][0]
    assert zed["role"] == "mid" and zed["lane_vs"] == "Syndra"  # Syndra doesn't dodge him by going bot
