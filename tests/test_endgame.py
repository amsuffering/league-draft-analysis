"""The matchup endgame solver against a slow, separate brute force on small made-up champion pools."""
import itertools

import numpy as np
import pandas as pd
import pytest

from draft_analysis.data.ingest import ROLES
from draft_analysis.engine import endgame
from draft_analysis.engine.endgame import Draft, exact, final_roles, minimax, solve
from draft_analysis.engine.scorer import PENALTY, Scorer


def make_scorer(rng, n, lanes=0.3, duos=0.2, playable=0.5, themes=0.1):
    names = [f"C{i:02d}" for i in range(n)]
    t = pd.DataFrame([(c, r) for c in names for r in ROLES], columns=["champion", "role"])
    t = t.assign(strength=rng.normal(0, 0.1, len(t)), sd=0.1, coverage=np.where(rng.random(len(t)) < playable, 50.0, 0.0), games=1)
    rows = [(r, a, b, rng.normal(0, lanes)) for r in ROLES for a, b in itertools.combinations(names, 2)]
    rows += [("duo", a, b, rng.normal(0, duos)) for a, b in itertools.permutations(names, 2)]
    rows += [(k, a, b, rng.normal(0, themes)) for k in ("against", "beside") for a, b in itertools.combinations(names, 2)]
    return Scorer(t, 0.1, pd.DataFrame(rows, columns=["kind", "a", "b", "value"]))


def slow_final(sc, s, f):
    """S's logit without the side term: F fixes its roles, S responds; ineligible slots only when unavoidable."""
    def ways(team):
        bad = {p: sum(not sc.eligible[c, r] for r, c in enumerate(p)) for p in itertools.permutations(team)}
        return [p for p in bad if bad[p] == min(bad.values())]

    def own(p):
        beside = sum(sc.beside[p[i], p[j]] for i, j in itertools.combinations(range(5), 2) if (i, j) != (3, 4))
        return sum(sc.value[c, r] - PENALTY * (not sc.eligible[c, r]) for r, c in enumerate(p)) + sc.duo[p[3], p[4]] + beside

    def versus(p, q):
        return sum(sc.lane[r, p[r], q[r]] for r in range(5)) + sum(sc.against[p[i], q[j]] for i, j in itertools.permutations(range(5), 2))

    return min(max(own(p) - own(q) + versus(p, q) for p in ways(s)) for q in ways(f))


def slow_solve(sc, d):
    seq, S, F = d.remaining(), d.team("S"), d.team("F")
    memo = {}

    def value(s, f, k):
        if k == len(seq):
            key = (frozenset(s), frozenset(f))
            if key not in memo:
                memo[key] = slow_final(sc, s, f)
            return memo[key]
        left = [c for c in range(len(sc.names)) if c not in s + f and c not in d.gone]
        return max(value(s + [c], f, k + 1) for c in left) if seq[k] == S else min(value(s, f + [c], k + 1) for c in left)

    s, f = d.picks[S], d.picks[F]
    out = [value(s + [c], f, 1) if seq[0] == S else value(s, f + [c], 1) for c in d.available(len(sc.names))]
    return sc.side + np.array(out) * (1 if S == "blue" else -1)


@pytest.mark.parametrize("seed", range(24))
def test_solver_matches_brute_force(seed):
    rng = np.random.default_rng(seed)
    k = seed % 4  # endgame picks already made
    sc = make_scorer(rng, 12 + (k > 0), playable=(0.35, 0.6)[seed // 4 % 2])
    order = [int(c) for c in rng.permutation(len(sc.names))]
    first, S = ("blue", "red") if seed % 8 < 4 else ("red", "blue")
    n = {S: 3 + (k > 0), first: 3 + max(0, k - 1)}
    d = Draft(first, {S: order[:n[S]], first: order[n[S]:n[S] + n[first]]}, set())
    root, z, pv = solve(sc, d)
    assert np.allclose(z, slow_solve(sc, d), atol=1e-5)
    seq = d.remaining()
    for i in range(len(root)):  # the reported best line really is worth its value
        end = d
        for side, c in zip(seq, pv(i)):
            end = end.after(side, c)
        assert len(set(end.picks["blue"] + end.picks["red"])) == 10
        assert np.isclose(final_roles(sc, end)[1], z[i], atol=1e-5)


def test_without_pairs_it_equals_the_additive_solver(monkeypatch):
    rng = np.random.default_rng(1)
    sc = make_scorer(rng, 40, lanes=0, duos=0, themes=0)
    order = [int(c) for c in rng.permutation(40)]
    for ns, nf in ((3, 3), (4, 3), (4, 4), (4, 5)):
        d = Draft("blue", {"red": order[:ns], "blue": order[ns:ns + nf]}, set(order[-3:]))
        a, z, _ = solve(sc, d)
        monkeypatch.setattr(sc, "lane", None)
        b, y = exact(sc, d)
        monkeypatch.undo()
        assert (a == b).all() and np.allclose(z, y, atol=1e-5)


@pytest.mark.parametrize("seed", range(4))
def test_minimax_pruning_is_exact_without_pairs(seed):
    """Four champions per role are enough: with at most 3 other picks to come, a better one is always left."""
    rng = np.random.default_rng(seed)
    sc = make_scorer(rng, 40)
    sc.lane = None
    order = [int(c) for c in rng.permutation(40)]
    d = Draft("blue", {"red": order[:3], "blue": order[3:6]}, set())
    (a, z, _), (b, y) = minimax(sc, d), exact(sc, d)
    assert (a == b).all() and np.allclose(z, y)


@pytest.mark.parametrize("seed", range(4))
def test_shortcuts_change_nothing(monkeypatch, seed):
    rng = np.random.default_rng(seed)
    sc = make_scorer(rng, 34, playable=0.45)
    order = [int(c) for c in rng.permutation(34)]
    d = Draft("blue", {"red": order[:3], "blue": order[3:6]}, set())
    fast = solve(sc, d)[1]
    monkeypatch.setattr(endgame, "PROBES", 100)
    monkeypatch.setattr(endgame, "CHUNK", 10 ** 6)
    assert np.array_equal(fast, solve(sc, d)[1])


def test_additive_shortcuts_refuse_matchups():
    sc = make_scorer(np.random.default_rng(0), 20)
    with pytest.raises(AssertionError):
        exact(sc, Draft("blue", {"red": [0, 1, 2], "blue": [3, 4, 5]}, set()))
