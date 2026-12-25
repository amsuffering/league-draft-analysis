"""Rules of the completed-draft scorer, on made-up champions."""
import numpy as np
import pandas as pd

from draft_analysis.data.ingest import ROLES
from draft_analysis.engine.scorer import Scorer
from test_endgame import make_scorer


def test_role_eligibility():
    """5+ recency-weighted games in the role, and 5% of the champion's own games. Lulu's one-off jungle game once put
    her there, because an unknown role's average strength beat her weak support."""
    coverage = {"Lulu": dict(sup=500, jng=1), "Ambessa": dict(top=900, mid=20), "Flex": dict(top=100, mid=10),
                "Barely played": dict(top=2, mid=1), "Never played": {}}
    t = pd.DataFrame([(c, r, float(n.get(r, 0))) for c, n in coverage.items() for r in ROLES], columns=["champion", "role", "coverage"])
    sc = Scorer(t.assign(strength=0.0, sd=0.1, games=t.coverage.astype(int)), 0.1)
    may = {c: {r for r, ok in zip(ROLES, sc.eligible[i]) if ok} for i, c in enumerate(sc.names)}
    assert may == {"Lulu": {"sup"}, "Ambessa": {"top"}, "Flex": {"top", "mid"},
                   "Barely played": {"top"}, "Never played": set(ROLES)}  # main role; anything


def test_common_soloq_role_is_allowed():
    """A role pros barely play counts if it's 30% of the champion's SoloQ games."""
    t = pd.DataFrame([("Pantheon", r, c, s) for r, c, s in zip(ROLES, (900, 150, 2, 0, 1), (0.4, 0.1, 0.15, 0.0, 0.35))],
                     columns=["champion", "role", "coverage", "soloq"])
    sc = Scorer(t.assign(strength=0.0, sd=0.1, games=t.coverage), 0.1)
    assert [r for r, ok in zip(ROLES, sc.eligible[0]) if ok] == ["top", "jng", "sup"]


def test_a_pick_is_worth_its_parts():
    """Swapping one champion moves the win logit by what the page and the command line show for it: rating, lane, duo, themes."""
    sc = make_scorer(np.random.default_rng(1), 30)
    blue, red = np.arange(5), np.arange(5, 10)
    for r in range(5):
        def shown(c):
            duo = sc.duo[c, blue[4]] if r == 3 else sc.duo[blue[3], c] if r == 4 else 0
            return sc.value[c, r] + sc.lane[r, c, red[r]] + duo + sum(v for _, _, v in sc.themes(c, r, blue, red))
        other = blue.copy()
        other[r] = 20
        change = sc.score_roles(other[None], red[None])[0] - sc.score_roles(blue[None], red[None])[0]
        assert np.isclose(change, shown(20) - shown(r))


def test_standout_needs_both_the_tool_and_the_pros():
    rows = {"Both": (0.1, 0.7), "Only the tool": (0.1, 0.2), "Only pros": (0.0, 0.9)}
    t = pd.DataFrame([(c, r, s if r == "mid" else -1.0, p if r == "mid" else 0.0) for c, (s, p) in rows.items() for r in ROLES],
                     columns=["champion", "role", "strength", "recent"]).assign(sd=0.1, coverage=100.0, games=100)
    sc = Scorer(t, 0.1, scale=(1, 1))
    assert [c for c, on in zip(sc.names, sc.standout) if on] == ["Both"]
    assert not Scorer(t.drop(columns="recent"), 0.1, scale=(1, 1)).standout.any()


def test_outlook_shows_what_the_pairs_are_worth():
    """The values are the ones the scorer adds for that pair, and only champions still open are named."""
    sc = make_scorer(np.random.default_rng(2), 30)
    open_to = np.arange(30) >= 10
    for r in range(5):
        out = sc.outlook(0, r, open_to)
        assert all(len(v) == 3 for v in out.values())
        for kind, pairs in out.items():
            for c, q, v in pairs:
                assert c >= 10
                if kind == "with":
                    assert q != r and v > 0 and v == (sc.duo[0, c] if (r, q) == (3, 4) else sc.duo[c, 0] if (r, q) == (4, 3) else sc.beside[0, c])
                else:
                    assert (v > 0) == (kind == "good into") and v == (sc.lane[r, 0, c] if q == r else sc.against[0, c])


def test_only_side_favours_blue():
    """Equal teams: swapping the two drafts flips everything except the side term."""
    rng = np.random.default_rng(0)
    sc = make_scorer(rng, 30)
    drafts = np.array([rng.permutation(30)[:10] for _ in range(50)])
    x, y = drafts[:, :5], drafts[:, 5:]
    assert np.allclose(sc.score_roles(x, y) - sc.side, -(sc.score_roles(y, x) - sc.side))
