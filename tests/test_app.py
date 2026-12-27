"""The web page's server: the same numbers as the command line, and no way to a reserved game."""
import json

import numpy as np
import pandas as pd
import pytest

from draft_analysis.app import server
from draft_analysis.data.ingest import ROLES
from draft_analysis.engine.endgame import final_roles, win_prob
from draft_analysis.engine.scorer import LOW_DATA, PENALTY, RARE_LATELY
from draft_analysis.engine.search import CLOSE, ORDER, PASS, clear_best, move_values, pick_confidence, value_after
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
            early = {"outlook", "blind"}  # only on the card
            assert {k: v for k, v in card["roles"][0].items() if k not in early} == {
                k: s[k] for k in card["roles"][0] if k not in early}  # the likeliest role comes first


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


@pytest.mark.parametrize("step", [0, 5, 8])
def test_every_champion_is_searched_as_deep(scorer, step):
    moves = [None, *scorer.names[:step]][:step]
    st, out = server.position(scorer, "blue", moves, []), server.evaluate("blue", moves)
    assert set(st.draft().available(len(scorer.names))) == set(move_values(scorer, st)[0].tolist()) - {PASS}
    c = [c for c, n in enumerate(scorer.names) if n in out["pool"] and out["pool"][n]["win"] is not None][-1]
    fix = unpenalize(scorer, out)
    assert out["pool"][scorer.names[c]]["win"] == pytest.approx(100 * win_prob(value_after(scorer, st, c) + fix, out["side"]))


@pytest.mark.parametrize("step", [0, 6, 16])
def test_enough_suggestions_stay_when_labels_are_hidden(scorer, step):
    """Without a label the usual ones; with labels, more are sent until TOP have none."""
    moves = [None, *scorer.names[:step]][:step]
    scorer.coverage = np.full(scorer.coverage.shape, 2.0 * LOW_DATA)
    usual = server.evaluate("blue", moves)["suggestions"]
    assert len(usual) == server.TOP or step == 6  # an early pick without an open role isn't an option
    scorer.coverage = scorer.coverage * (np.arange(40) % 2)[:, None]
    more = server.evaluate("blue", moves)["suggestions"]
    assert [s["champion"] for s in more[:server.TOP]] == [s["champion"] for s in usual[:server.TOP]]
    plain = [s for s in more if not s.get("low_data")]
    assert len(plain) >= server.TOP and len(more) > server.TOP
    assert step < 16 or all(s["then"] for s in more)


def test_labels_are_about_the_role_the_champion_would_play(scorer):
    r = int(scorer.search_value[30].argmax())
    seen = lambda: {k: server.evaluate("blue", [None] * 6)["pool"]["C30"]["roles"][0][k] for k in ("role", "low_data", "rare")}
    scorer.coverage, scorer.recent = np.zeros((2, *scorer.coverage.shape))  # little data in every other role
    scorer.coverage[30, r], scorer.recent[30, r] = LOW_DATA, RARE_LATELY
    assert seen() == {"role": ROLES[r], "low_data": False, "rare": False}
    scorer.coverage[30, r], scorer.recent[30, r] = LOW_DATA - 1, RARE_LATELY / 2
    assert seen() == {"role": ROLES[r], "low_data": True, "rare": True}


def test_early_picks_are_options_without_an_order(scorer):
    scorer.coverage = np.full(scorer.coverage.shape, 2.0 * LOW_DATA)
    moves = [None] * 6 + scorer.names[:2]
    out = server.evaluate("blue", moves)
    names, z = move_values(scorer, server.position(scorer, "blue", moves, []))
    best = [scorer.names[c] for c in names[np.argsort(z if out["side"] == "blue" else -z)[::-1]]]
    fits = [n for n in best if out["pool"][n]["roles"]]
    win = {n: out["pool"][n]["win"] for n in fits}
    assert out["options"] == [n for n in fits if win[n] >= win[fits[0]] - CLOSE] and out["close"] == CLOSE  # the page sorts them by role
    assert len(out["options"]) < len(fits)
    assert "group" not in out["pool"][best[0]] and "beaten" not in out["pool"][best[0]]
    for later in ([None] * 5, [None, *scorer.names[:15]], [None, *scorer.names[:16]]):  # bans and the last picks keep theirs
        assert "options" not in server.evaluate("blue", later)


def test_close_options_remain_when_the_best_are_hidden(scorer):
    """The page measures CLOSE from the best one it shows, so the options reach that far below the best one without a label."""
    moves = [None] * 6
    scorer.coverage = np.full(scorer.coverage.shape, 2.0 * LOW_DATA)
    usual = server.evaluate("blue", moves)["options"]
    scorer.coverage[scorer.ids(usual)] = 0
    out = server.evaluate("blue", moves)
    win = {n: x["win"] for n, x in out["pool"].items() if x["roles"]}
    best = max(w for n, w in win.items() if n not in usual)
    assert set(out["options"]) == {n for n, w in win.items() if w >= best - CLOSE} > set(usual)


def test_blind_labels_only_describe(scorer):
    """Thirds of pros' usual champions before any pick, dropping once the enemy has picked, and without any effect on the options."""
    everyone, n = np.ones(40, bool), len(scorer.names)
    usual = np.zeros((n, 5), bool)
    usual.ravel()[np.argsort(-np.where(scorer.eligible, scorer.recent, 0), axis=None)[:100]] = True
    found = server.blind_labels(scorer, everyone, np.ones(5, bool))
    for k in ("safe", "risky"):
        assert (found[usual] == k).mean() == pytest.approx(1 / 3, abs=0.02)
    assert (server.blind_labels(scorer, everyone, np.zeros(5, bool)) == "safe").all()
    before = server.evaluate("blue", [None] * 6)
    assert {o["blind"] for x in before["pool"].values() for o in x["roles"]} == {"safe", "risky", None}
    json.dumps(before)
    assert "blind" not in str(server.evaluate("blue", [None] * 5)["pool"])
    scorer.lane = np.zeros_like(scorer.lane)  # games before 2025: nothing to tell
    assert {o["blind"] for x in server.evaluate("blue", [None] * 6)["pool"].values() for o in x["roles"]} == {None}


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
