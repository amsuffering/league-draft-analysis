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


def test_only_side_favours_blue():
    """Equal teams: swapping the two drafts flips everything except the side term."""
    rng = np.random.default_rng(0)
    sc = make_scorer(rng, 30)
    drafts = np.array([rng.permutation(30)[:10] for _ in range(50)])
    x, y = drafts[:, :5], drafts[:, 5:]
    assert np.allclose(sc.score_roles(x, y) - sc.side, -(sc.score_roles(y, x) - sc.side))
