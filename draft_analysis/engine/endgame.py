"""Exact minimax for the last pick phase, and a CLI that recommends picks in a live draft.

Draft order relative to the first-pick team F and the other team S: bans F S F S F S, picks F S S F F S,
bans S F S F, picks S F F S. After the phase-2 bans the endgame is S's 4th pick, F's 4th and 5th, S's 5th.
S maximizes its win probability, F minimizes it. A pick commits a champion, and its role is settled at the
end by the team's best assignment (flex picks), so search only chooses champions. Unavailable: picked,
banned, and locked out by fearless (champions.fearless_locks), which count as extra bans.

Three solvers. solve() is the one the recommend command uses: it has the lane counters, bot-sup duos and themes learned
from SoloQ, which passed the 2026 test. The other two are for additive scorers (champion strengths only), used by validate
and the tests:
- minimax(): general. Scores every leaf with scorer.score (any scorer: pairwise terms later), all legal moves
  at the root, and deeper only the top PER_ROLE champions per (team, role that team can still fill). For an
  additive scorer that pruning is exact: a champion outside the top 4 for a role always has a better one for
  that role still available (at most 3 other picks remain), which is at least as good for the picker and
  denies the opponent at least as much. With pairwise terms it becomes a heuristic.
- exact(): additive fast path. Each team's value depends only on its own five champions, so the teams interact
  only through the shared pool: tables of each team's value for every pair of added champions, and "best
  remaining" via top-k lists. Exact over all moves without pruning. Used for validation (fast) and as the
  correctness check on minimax().
- solve(): with matchups. See its docstring; tests/test_endgame.py checks it against brute force. ~1 s for S4.

Usage:
    python -m draft_analysis.engine.endgame recommend --first-pick red --blue "Ambessa,Xin Zhao,Azir" \\
        --red "Rumble,Vi,Taliyah" --bans "..." [--fearless "..."] [--patch 16.20] [--kappa 1]
    python -m draft_analysis.engine.endgame validate    # 2026, monthly fits, ~6 min
"""
import argparse
import itertools
from dataclasses import dataclass, field
from multiprocessing import get_context

import numpy as np
import pandas as pd

from draft_analysis.model.champions import fearless_locks, patch_order
from draft_analysis.data.ingest import ROLES
from draft_analysis.paths import PROCESSED_DIR, versioned
from draft_analysis.engine.scorer import KAPPA, LOW_DATA, PENALTY, PERMS, RARE_LATELY, SCALE, Scorer, data_label
from draft_analysis.engine.strength_table import data_note, fit, fit_path, load_table

ENDGAME = "SFFS"
PER_ROLE = 4
PROBES, CHUNK = 6, 32  # solve(): speed only, any values give the same answer


@dataclass
class Draft:
    first: str  # side with first pick, "blue" or "red"
    picks: dict  # side -> champion ids in that team's own pick order
    gone: set = field(default_factory=set)  # banned or fearless-locked champion ids

    def team(self, letter):
        return self.first if letter == "F" else ("red" if self.first == "blue" else "blue")

    def remaining(self):
        """Sides still to pick, in order, or None before the endgame (fewer than 3 picks each)."""
        nf, ns = len(self.picks[self.team("F")]), len(self.picks[self.team("S")])
        if nf < 3 or ns < 3:
            return None
        done = (ns - 3) + (nf - 3)
        if ENDGAME[:done].count("S") != ns - 3:
            raise ValueError(f"pick counts F {nf}, S {ns} don't match the draft order")
        return [self.team(x) for x in ENDGAME[done:]]

    def available(self, n):
        taken = set(self.picks["blue"]) | set(self.picks["red"]) | self.gone
        return np.array([c for c in range(n) if c not in taken])

    def after(self, side, champ):
        return Draft(self.first, {**self.picks, side: self.picks[side] + [champ]}, self.gone)


def open_roles(scorer, champs):
    """Roles a team could still fill: complements of every assignment of its champions to roles they've played."""
    roles = set()
    for perm in itertools.permutations(range(5), len(champs)):
        if all(scorer.eligible[c, r] for c, r in zip(champs, perm)):
            roles |= set(range(5)) - set(perm)
    return sorted(roles) if roles else list(range(5))


def candidates(scorer, draft, avail, seq, per_role=PER_ROLE):
    out = set()
    for side in set(seq):
        for r in open_roles(scorer, draft.picks[side]):
            out |= set(avail[np.argsort(-scorer.search_value[avail, r], kind="stable")[:per_role]])
    return np.array(sorted(out))


def minimax(scorer, draft, per_role=PER_ROLE, root=None):
    """Blue win logit under best play after each root move (default: every legal move), and the principal
    variation (best continuation) after each. Blue maximizes the logit, red minimizes it."""
    seq = draft.remaining()
    avail = draft.available(len(scorer.names))
    root = avail if root is None else np.asarray(root)
    U = candidates(scorer, draft, avail, seq, per_role)
    levels = [root] + [U] * (len(seq) - 1)
    grid = np.meshgrid(*levels, indexing="ij")
    teams = {}
    for side in ("blue", "red"):
        cols = [np.full(grid[0].size, c) for c in draft.picks[side]]
        cols += [grid[j].ravel() for j, s in enumerate(seq) if s == side]
        teams[side] = np.stack(cols, 1)
    z = scorer.score(teams["blue"], teams["red"]).reshape(grid[0].shape)
    args = [None] * len(seq)
    for j in range(len(seq) - 1, 0, -1):  # deepest pick first; a champion already taken earlier is illegal
        ids = [levels[k].reshape([1] * k + [-1] + [1] * (j - k)) for k in range(j + 1)]
        bad = np.zeros(z.shape, bool)
        for k in range(j):
            bad |= ids[j] == ids[k]
        blue = seq[j] == "blue"
        z = np.where(bad, -np.inf if blue else np.inf, z)
        args[j] = z.argmax(j) if blue else z.argmin(j)
        z = z.max(j) if blue else z.min(j)

    def pv(i):
        path = [i]
        for j in range(1, len(seq)):
            path.append(args[j][tuple(path)])
        return [int(levels[j][path[j]]) for j in range(len(seq))]

    return root, z, pv


def _top(values, k):
    """Indices of the k largest entries along the last axis, largest first."""
    k = min(k, values.shape[-1])
    part = np.argpartition(-values, k - 1, axis=-1)[..., :k]
    order = np.argsort(-np.take_along_axis(values, part, -1), axis=-1, kind="stable")
    return np.take_along_axis(part, order, -1)


def _best_excluding(order, values, excluded):
    """values[order[..., k]] for the first k whose entry isn't in `excluded` (list of arrays broadcastable)."""
    ok = np.ones(np.broadcast_shapes(order.shape[:-1], *[e.shape for e in excluded]) + order.shape[-1:], bool)
    for e in excluded:
        ok &= order != e[..., None]
    first = ok.argmax(-1)
    picked = np.take_along_axis(np.broadcast_to(order, ok.shape), first[..., None], -1)[..., 0]
    return values[picked]


def exact(scorer, draft, pool=None):
    """Additive fast path: blue win logit under best play after every legal move (same as minimax(root=all)).
    pool: only these champions (still legal ones) are considered, e.g. a candidate set that's exact by dominance."""
    seq = draft.remaining()
    S, F = draft.team("S"), draft.team("F")
    avail = draft.available(len(scorer.names))
    if pool is not None:
        avail = np.intersect1d(avail, pool)
    m = len(avail)
    a = np.arange(m)
    tv = lambda fixed, *added: scorer.team_value(np.stack([np.full(added[0].size if added else 1, c) for c in fixed]
                                                          + [x.ravel() for x in added], 1))

    def pair(side):  # value of the team with each pair of added champions (diagonal unused)
        A, B = np.meshgrid(avail, avail, indexing="ij")
        return tv(draft.picks[side], A, B).reshape(m, m)

    d = len(seq)
    if d == 4:  # S picks x; F picks two (f, g); S picks y
        vs, vf = pair(S), pair(F)
        np.fill_diagonal(vs, -np.inf)
        order = _top(vs, 4)  # S's best last picks after x, best first
        f, g = a[None, :, None], a[None, None, :]
        best = np.stack([_best_excluding(order[x], vs[x], [a[:, None], a[None, :]]) for x in range(m)])  # (x, f, g)
        u = best - vf[None]
        u[(f == g) | (f == a[:, None, None]) | (g == a[:, None, None])] = np.inf
        u = u.min((1, 2))
    elif d == 3:  # F picks x then g; S picks y
        vs1, vf = tv(draft.picks[S], avail), pair(F)
        order = _top(vs1[None], 3)[0]
        u = _best_excluding(order, vs1, [a[:, None], a[None, :]]) - vf
        u[a[:, None] == a[None, :]] = np.inf
        u = u.min(1)
    elif d == 2:  # F picks x; S picks y
        vs1, vf1 = tv(draft.picks[S], avail), tv(draft.picks[F], avail)
        u = _best_excluding(_top(vs1[None], 2)[0], vs1, [a]) - vf1
    else:  # S picks y
        u = tv(draft.picks[S], avail) - tv(draft.picks[F])
    z = u if S == "blue" else -u
    return avail, z + scorer.side


@dataclass
class Lineups:
    """The role assignments worth considering for a list of teams: per team, those with the fewest ineligible slots."""
    champs: np.ndarray  # (rows, 5) champion ids in role order, rows of one team next to each other
    value: np.ndarray  # strengths + bot-sup duo + themes among teammates, minus the penalty for ineligible slots
    team: np.ndarray  # which team each row belongs to
    bad: np.ndarray  # per team: ineligible slots

    def of(self, teams):
        """Only these teams (ascending), renumbered."""
        new = np.full(len(self.bad), -1)
        new[teams] = np.arange(len(teams))
        keep = new[self.team] >= 0
        return Lineups(self.champs[keep], self.value[keep], new[self.team[keep]], self.bad[teams])

    def starts(self):
        return np.flatnonzero(np.r_[True, np.diff(self.team) > 0])


def lineups(scorer, fixed, added):
    """Lineups of the teams `fixed` + each row of `added`."""
    teams = np.c_[np.tile(np.array(fixed, int), (len(added), 1)), added].astype(int)
    P, r = teams[:, PERMS], np.arange(5)
    bad = (~scorer.eligible[P, r]).sum(2)
    team, perm = np.where(bad == bad.min(1, keepdims=True))
    c = P[team, perm]
    value = scorer.value[c, r].sum(1) + scorer.duo_net[c[:, 3], c[:, 4]] + scorer.team_themes(teams)[team] - PENALTY * bad.min(1)[team]
    return Lineups(c, value.astype(np.float32), team, bad.min(1))


def settled(scorer, s, f):
    """(teams of s x teams of f): s's logit without the side term, once both settle their flex roles. s, which picks
    last, responds to f's roles. The order hardly matters: in 96% of real drafts it moves nothing by 0.25 points."""
    q = s.value[:, None] - f.value[None]
    for r in range(5):
        q += scorer.lane32[r][s.champs[:, r]][:, f.champs[:, r]]
    return np.minimum.reduceat(np.maximum.reduceat(q, s.starts(), axis=0), f.starts(), axis=1) + themes_between(scorer, s, f)


def themes_between(scorer, s, f):
    """(teams of s x teams of f): s's theme edge over f. The same whatever the roles (scorer.lane_net takes the lanes out again)."""
    edge = scorer.against32[s.champs[s.starts()]].sum(1)  # each team of s against every champion
    return sum(edge[:, c] for c in f.champs[f.starts()].T)


def solve(scorer, draft):
    """minimax() for a scorer with lane counters and duos: exact over all legal moves, with both teams' roles settled
    together: F's best assignment against S's best answer, since S picks last. (Letting F answer instead changes few
    drafts; ignoring the enemy's roles moves 30% of real ones by 0.25+ win% points.) Lane counters tie the teams'
    values to each other, so neither exact()'s tables nor minimax()'s pruning holds. Instead final teams of S meet final teams of F, one matrix per root pick. Two shortcuts, both exact:
    - Teams that need an ineligible role are dropped wherever enough others stay available that the penalty would
      never be worth paying. (With only ~6 champions left in all, F could pay it to leave S none that fit.)
    - For S's 4th pick, F's pairs are first scored against only PROBES of S's last picks. That can only underrate S's
      best reply, so a pair that already looks worse for F than another pair's full value can't be F's choice."""
    seq = draft.remaining()
    S, F = draft.team("S"), draft.team("F")
    avail = draft.available(len(scorer.names))
    m, nS, nF = len(avail), seq.count(S), seq.count(F)
    pairs = np.array(list(itertools.combinations(range(m), 2)))
    options = {0: np.zeros((1, 0), int), 1: np.arange(m)[:, None], 2: pairs}
    fo = options[nF]
    s, f = lineups(scorer, draft.picks[S], avail[options[nS]]), lineups(scorer, draft.picks[F], avail[fo])

    def replies(s_teams, zs, f, fo):
        """S's best last pick against each team of f: its value, and which of zs (positions in avail) it is."""
        q = settled(scorer, s.of(s_teams), f)
        for col in fo.T:  # already picked by F
            q[zs[:, None] == col[None]] = -np.inf
        k = q.argmax(0)
        return q[k, np.arange(q.shape[1])], zs[k]

    def enough(bad, n):  # fewest ineligible slots that leaves n teams to choose from
        return bad <= np.sort(bad)[min(n, len(bad)) - 1]

    u, lines = np.empty(m), [None] * m
    if nS == 2:
        index = np.zeros((m, m), int)
        index[pairs[:, 0], pairs[:, 1]] = index[pairs[:, 1], pairs[:, 0]] = np.arange(len(pairs))
        for level in np.unique(f.bad):  # F needs a team left whichever champion S takes
            f_teams = np.flatnonzero(f.bad <= level)
            if np.bincount(fo[f_teams].ravel(), minlength=m).max() < len(f_teams):
                break
        f, fo = f.of(f_teams), fo[f_teams]
        best = np.full(len(s.bad), -np.inf, np.float32)
        np.maximum.at(best, s.team, s.value)
        for x in range(m):
            zs = np.delete(np.arange(m), x)
            zs = zs[enough(s.bad[index[x, zs]], 3)]
            probes = np.sort(zs[np.argsort(-best[index[x, zs]], kind="stable")[:PROBES]])
            low = replies(index[x, probes], probes, f, fo)[0]
            low[(fo == x).any(1)] = np.inf
            order = np.argsort(low, kind="stable")
            u[x] = np.inf
            for k in range(0, len(order), CHUNK):
                j = order[k:k + CHUNK]
                j = np.sort(j[low[j] < u[x]])
                if not len(j):
                    break
                v, z = replies(index[x, zs], zs, f.of(j), fo[j])
                i = v.argmin()
                if v[i] < u[x]:
                    u[x], lines[x] = v[i], [x, *fo[j[i]], z[i]]
    elif nF == 0:
        u, lines = settled(scorer, s, f)[:, 0], [[x] for x in range(m)]
    else:
        zs = np.flatnonzero(enough(s.bad, nF + 1))
        v, z = replies(zs, zs, f, fo)
        for x in range(m):
            j = np.flatnonzero((fo == x).any(1))
            j = j[v[j].argmin()]
            u[x], lines[x] = v[j], [x, *fo[j][fo[j] != x], z[j]]
    return avail, scorer.side + (u if S == "blue" else -u), lambda i: [int(avail[k]) for k in lines[i]]


def final_roles(scorer, draft):
    """A completed draft's settled roles: {side: champions in role order}, and blue's logit."""
    S, F = draft.team("S"), draft.team("F")
    s, f = (lineups(scorer, draft.picks[x], np.zeros((1, 0), int)) for x in (S, F))
    q = s.value[:, None] - f.value[None] + sum(scorer.lane32[r][np.ix_(s.champs[:, r], f.champs[:, r])] for r in range(5))
    q += themes_between(scorer, s, f)
    j = q.max(0).argmin()
    i = q[:, j].argmax()
    return {S: s.champs[i], F: f.champs[j]}, scorer.side + float(q[i, j]) * (1 if S == "blue" else -1)


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def win_prob(z, side):
    return sigmoid(z if side == "blue" else -z)


def recommend(scorer, draft, top=5, maybes=0):
    """Top moves for whoever is on the clock: P(win) under best play, drop to the next move, coverage, PV.
    With matchups, also the pick's lane edge and duo value (logits) at the end of that line.
    maybes: add this many of the next best picks with little pro data (rows keep their rank as index)."""
    seq = draft.remaining()
    side = seq[0]
    root, z, pv = (minimax if scorer.lane is None else solve)(scorer, draft)
    p = win_prob(z, side)
    order = np.argsort(-p, kind="stable")
    rows = {}
    for rank, i in enumerate(order):
        if rank >= top and (len(rows) >= top + maybes or scorer.coverage[root[i]][scorer.eligible[root[i]]].min() >= LOW_DATA):
            continue
        line = pv(i)
        final = draft
        for s, c in zip(seq, line):
            final = final.after(s, c)
        matchup = {}
        if scorer.lane is None:
            _, perm = scorer.team_value(np.array([final.picks[side]]), return_perm=True)
            role = int(np.where(np.array(final.picks[side])[perm[0]] == root[i])[0][0])
        else:
            roles, _ = final_roles(scorer, final)
            own, enemy = roles[side], roles["red" if side == "blue" else "blue"]
            role = int(np.where(own == root[i])[0][0])
            matchup["matchup"] = f"{scorer.lane[role, own[role], enemy[role]]:+.2f} vs {scorer.names[enemy[role]]}"
            if role >= 3:
                matchup["matchup"] += f", {scorer.duo[own[3], own[4]]:+.2f} with {scorer.names[own[7 - role]]}"
            why = scorer.themes(root[i], role, own, enemy)
            matchup["themes"] = (f"{sum(v for _, _, v in why):+.2f}: " + ", ".join(f"{v:+.2f} {how} {scorer.names[c]}" for how, c, v in why[:2]))
        if rank >= top and not (scorer.eligible[root[i], role] and scorer.coverage[root[i], role] < LOW_DATA):
            continue
        cont = " → ".join(f"{s} {scorer.names[c]}" for s, c in zip(seq[1:], line[1:]))
        rows[rank + 1] = ({"pick": scorer.names[root[i]], "role": ROLES[role], "win%": 100 * p[i],
                     "drop": 100 * (p[i] - p[order[rank + 1]]) if rank + 1 < len(order) else np.nan,
                     "coverage": scorer.coverage[root[i], role], "data": data_label(scorer.coverage[root[i], role], scorer.recent[root[i], role]),
                     "strength": scorer.strength[root[i], role], "sd": scorer.sd[root[i], role], **matchup, "then": cont})
    return side, pd.DataFrame.from_dict(rows, orient="index")


def describe_team(scorer, champs):
    """Best role assignment of a team's picks so far (any number), as text, and its search value."""
    roles = max(itertools.permutations(range(5), len(champs)), key=lambda p: scorer.search_value[champs, list(p)].sum())
    pairs = sorted(zip(roles, champs))
    return ", ".join(f"{ROLES[r]} {scorer.names[c]} {scorer.strength[c, r]:+.2f} (cov {scorer.coverage[c, r]:.0f})"
                     for r, c in pairs), scorer.search_value[champs, list(roles)].sum()


# --- validation on 2026 pro drafts ----------------------------------------------------------------------

DECISIONS = [("S4", "S", 3, 3), ("F4", "F", 3, 4), ("F5", "F", 4, 4), ("S5", "S", 5, 4)]  # (name, mover, F picks, S picks)
MONTHS = [f"2026-{m:02d}-01" for m in range(1, 12)]


def endgame_rows(games, locks, ix):
    """Every 2026 game with full pick order: per endgame decision, the draft before it and the actual pick."""
    from draft_analysis.ratings.baseline import in_test

    out = []
    for g in np.where(in_test(games))[0]:
        row = games.iloc[g]
        if not isinstance(row.first_pick_side, str):
            continue
        F = row.first_pick_side.lower()
        S = "red" if F == "blue" else "blue"
        picks = {s: [row[f"{s}_pick{i}"] for i in range(1, 6)] for s in ("blue", "red")}
        if any(pd.isna(c) for s in picks for c in picks[s]) or pd.isna(row.patch):
            continue
        bans = [row[f"{s}_ban{i}"] for s in ("blue", "red") for i in range(1, 6)]
        gone = {ix[c] for c in list(locks[g]) + [b for b in bans if isinstance(b, str)]}
        ids = {s: [ix[c] for c in picks[s]] for s in picks}
        for name, mover, nf, ns in DECISIONS:
            side = F if mover == "F" else S
            d = Draft(F, {F: ids[F][:nf], S: ids[S][:ns]}, gone)
            actual = ids[side][nf if mover == "F" else ns]
            out.append((g, name, side, d, actual))
    return out


_POOL = {}


def _regret_chunk(items):
    from threadpoolctl import threadpool_limits
    with threadpool_limits(1):  # forked processes x many BLAS threads oversubscribe the CPU
        return _regret_items(items)


def _regret_items(items):
    res = []
    for g, name, side, d, actual, key in items:
        scorer = _POOL["scorers"][key]
        avail, z = exact(scorer, d)
        if actual not in avail:  # fearless inference or data says it was unavailable
            continue
        p = win_prob(z, side)
        a = p[np.searchsorted(avail, actual)]
        res.append((g, name, side, int((p > a + 1e-12).sum()) + 1, p.max() - a, p.max(), a))
    return res


def regrets(games, rows, kappa, procs=8, scale=SCALE):
    names = Scorer(load_table(MONTHS[0], patch_order(games)[-1], games)[0], 0).names
    scorers, items = {}, []
    month = games.date.dt.strftime("%Y-%m-01").to_numpy()
    for g, name, side, d, actual in rows:
        key = (month[g], games.patch.iat[g])
        if key not in scorers:
            t, s = load_table(*key, games=games)
            scorers[key] = Scorer(t, s, kappa=kappa, scale=scale)
            assert scorers[key].names == names
        items.append((g, name, side, d, actual, key))
    _POOL["scorers"] = scorers
    with get_context("fork").Pool(procs) as pool:
        chunks = pool.map(_regret_chunk, [items[i::procs] for i in range(procs)])
    return pd.DataFrame([r for c in chunks for r in c], columns=["game", "decision", "side", "rank", "regret", "best", "actual"]), scorers


def consistency(games):
    """Table scorer with roles (kappa 0) vs the fitted model's own predict_draft + side, per monthly fit, on the
    month's games (forecast states) and the previous month's (training states). Chains: must match exactly.
    Off-role part: the table uses role shares as of the cut, the model as of each game's day, so it's reported
    as a gap rather than checked. Returns (max chain gap, mean and max off-role gap), in logits."""
    worst, off = 0.0, []
    for i, cut in enumerate(MONTHS):
        f = np.load(fit_path(cut))
        draft_pred, offrole_pred, side = f["draft_pred"], f["offrole_pred"], float(f["side"])
        lo = MONTHS[i - 1] if i else "2025-12-01"
        hi = MONTHS[i + 1] if i + 1 < len(MONTHS) else "2027-01-01"
        rows = np.where(((games.date >= lo) & (games.date < hi)).to_numpy())[0]
        for patch, r in pd.Series(rows).groupby(games.patch.to_numpy()[rows]):
            t, s = load_table(cut, patch, games)
            chain = Scorer(t.assign(strength=t.chain), s, kappa=0, scale=(1, 1))
            full = Scorer(t, s, kappa=0, scale=(1, 1))
            r = r.to_numpy()
            ids = {x: np.array([chain.ids(c) for c in games[[f"{x}_{ro}_champion" for ro in ROLES]].to_numpy()[r]]) for x in ("blue", "red")}
            z_chain = chain.score_roles(ids["blue"], ids["red"])
            worst = max(worst, np.abs(z_chain - (draft_pred[r] - offrole_pred[r] + side)).max())
            off.append(np.abs(full.score_roles(ids["blue"], ids["red"]) - z_chain - offrole_pred[r]))
    off = np.concatenate(off)
    return worst, off.mean(), off.max()


def validate(kappas=(KAPPA,)):
    games = pd.read_parquet(PROCESSED_DIR / "games.parquet")
    missing = [c for c in MONTHS if not fit_path(c).exists() or "offrole_w" not in np.load(fit_path(c))]
    if missing:
        fit(missing)
    chain, off_mean, off_max = consistency(games)
    print(f"Consistency over 2026 games and Dec 2025: chains max |table - Model.predict_draft| {chain:.2e} logits; "
          f"off-role part (table at the cut vs the model at each game's day) mean {off_mean:.4f}, max {off_max:.3f}")

    locks = fearless_locks(games)
    names = Scorer(load_table(MONTHS[0], patch_order(games)[-1], games)[0], 0).names
    ix = {c: i for i, c in enumerate(names)}
    rows = endgame_rows(games, locks, ix)
    print(f"{len(rows) // 4} games of 2026 with full pick order, {len(rows)} endgame decisions")

    # minimax (pruned, scorer leaves) vs exact (all moves, tables) on a sample of decisions
    rng = np.random.default_rng(0)
    month = games.date.dt.strftime("%Y-%m-01").to_numpy()
    diff = 0.0
    for k in rng.choice(len(rows), 60, replace=False):
        g, _, _, d, _ = rows[k]
        sc = Scorer(*load_table(month[g], games.patch.iat[g], games), kappa=KAPPA)
        r1, z1, _ = minimax(sc, d)
        r2, z2 = exact(sc, d)
        assert (r1 == r2).all()
        diff = max(diff, np.abs(z1 - z2).max())
    print(f"minimax (top {PER_ROLE} per role below the root) vs exact fast path, 60 decisions: max diff {diff:.2e} logits")

    for kappa in kappas:
        res, scorers = regrets(games, rows, kappa)
        print(f"\nkappa = {kappa}: how the pros' endgame picks rank among all legal picks (win prob for the picker under best play)")
        summ = res.groupby("decision").agg(n=("rank", "size"), top1=("rank", lambda r: (r == 1).mean()),
                                           top5=("rank", lambda r: (r <= 5).mean()), median_rank=("rank", "median"),
                                           mean_regret_pts=("regret", lambda x: 100 * x.mean()),
                                           median_regret_pts=("regret", lambda x: 100 * x.median()))
        print(summ.loc[[d[0] for d in DECISIONS]].round(3).to_string())
        if kappa == kappas[0]:
            outcome_check(games, res)
            examples(games, rows, res, scorers)


def without_penalties(res):
    """Drop games where a real pick only fits in an ineligible role. PENALTY makes its regret 30+ points (others stay
    under ~13), which isn't a claim about strength, and those few games swamp the slope of result on regret."""
    return res[~res.game.isin(res.game[res.regret > 0.3])]


def outcome_check(games, res):
    """Do teams that deviated more from the solver lose more? Logistic regression of the result on the
    regret difference (red's total minus blue's, in win-probability units), with bootstrap over series."""
    from sklearn.linear_model import LogisticRegression

    res = without_penalties(res)
    tot = res.pivot_table(index="game", columns="side", values="regret", aggfunc="sum").dropna()
    g = tot.index.to_numpy()
    y = games.blue_win.to_numpy()[g]
    x = (tot["red"] - tot["blue"]).to_numpy()
    wf = np.load(versioned("walk_forward") / "D_all_s0.12_r40.0.npz")["out"]  # (rating diff, draft, side)
    rating = np.nan_to_num(wf[0][g])
    a, b = games.blue_team_id.fillna("").to_numpy()[g], games.red_team_id.fillna("").to_numpy()[g]
    series = pd.factorize(games.date.dt.date.astype(str).to_numpy()[g] + np.where(a < b, a + b, b + a))[0]
    rng = np.random.default_rng(0)
    groups = [np.where(series == s)[0] for s in range(series.max() + 1)]
    for label, X in (("regret diff", x[:, None]), ("regret diff + rating diff", np.c_[x, rating])):
        coef = LogisticRegression(C=1e6).fit(X, y).coef_[0][0]
        boot = []
        for _ in range(500):
            pick = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
            boot.append(LogisticRegression(C=1e6).fit(X[pick], y[pick]).coef_[0][0])
        lo, hi = np.percentile(boot, [2.5, 97.5])
        print(f"  {label}: {coef:.2f} logits per unit of win probability [{lo:.2f}, {hi:.2f}] (a right model gives ~3 / ~4)")
    big = np.abs(x) > 0.02
    print(f"  games where one team's regret is 2+ points larger ({big.sum()}): that team won {np.mean((x[big] > 0) != (y[big] == 1)):.3f}")
    print(f"  mean total regret per team-game: {100 * tot.to_numpy().mean():.2f} points")


def examples(games, rows, res, scorers, n=4):
    """Recent Worlds games at the S4 decision: the solver's top picks next to what was played."""
    by = {(g, name): (side, d, actual) for g, name, side, d, actual in rows}
    month = games.date.dt.strftime("%Y-%m-01").to_numpy()
    s4 = res[res.decision == "S4"].set_index("game")
    worlds = [g for g in s4.index if games.league.iat[g] == "WLDs"]
    picks = worlds[-n:] + [int(s4.loc[worlds].regret.idxmax())]
    for g in picks:
        side, d, actual = by[(g, "S4")]
        sc = scorers[(month[g], games.patch.iat[g])]
        row = games.iloc[g]
        print(f"\n=== {row.date:%Y-%m-%d} {row.league} {row.blue_team} (blue) vs {row.red_team} (red), patch {row.patch}, "
              f"first pick {d.first}; {'blue' if row.blue_win else 'red'} won")
        for s in ("blue", "red"):
            print(f"  {s} so far: {', '.join(sc.names[c] for c in d.picks[s])}")
        print(f"  unavailable: {', '.join(sorted(sc.names[c] for c in d.gone))}")
        _, rec = recommend(sc, d)
        print(f"  {side} to pick (S4). Solver:")
        print(rec.round(2).to_string())
        r = s4.loc[g]
        final = {s: sc.ids([row[f"{s}_pick{i}"] for i in range(1, 6)]) for s in ("blue", "red")}
        print(f"  actual: {sc.names[actual]} (rank {r['rank']}, {100 * r.actual:.1f}% vs best {100 * r.best:.1f}%); "
              f"rest of the actual endgame: {', '.join(f'{s} ' + row[f'{s}_pick{i}'] for s, i in [(d.team('F'), 4), (d.team('F'), 5), (side, 5)])}")
        for s in ("blue", "red"):
            desc, v = describe_team(sc, final[s])
            print(f"  final {s}: {desc}")
        print(f"  final draft (search values): blue {100 * sigmoid(sc.score(np.array([final['blue']]), np.array([final['red']]))[0]):.1f}%")


# --- CLI ------------------------------------------------------------------------------------------------

def parse_names(scorer, text):
    out = []
    for n in filter(None, (x.strip() for x in (text or "").split(","))):
        key = "".join(ch for ch in n.lower() if ch.isalnum())
        if key not in scorer.ix:
            close = [c for c in scorer.names if key[:3] in c.lower().replace(" ", "")]
            raise SystemExit(f"unknown champion {n!r}" + (f"; did you mean {', '.join(close[:5])}?" if close else ""))
        out.append(scorer.ix[key])
    return out


def main():
    parser = argparse.ArgumentParser(description="Endgame minimax: recommend picks in the last pick phase.")
    sub = parser.add_subparsers(dest="mode", required=True)
    rec = sub.add_parser("recommend")
    rec.add_argument("--first-pick", choices=["blue", "red"], required=True, help="side with first pick")
    rec.add_argument("--blue", default="", help="blue's picks so far, in blue's pick order, comma-separated")
    rec.add_argument("--red", default="", help="red's picks so far, in red's pick order")
    rec.add_argument("--bans", default="", help="all bans so far")
    rec.add_argument("--fearless", default="", help="champions locked out by fearless (earlier games of the series)")
    rec.add_argument("--bans-done", action="store_true", help="phase-2 bans are complete even though fewer than 10 are listed")
    rec.add_argument("--patch", help="default: latest patch in the data")
    rec.add_argument("--cut", help="use the fit on games before this date (default: all games)")
    rec.add_argument("--kappa", type=float, default=KAPPA, help="search values = strength - kappa x sd")
    rec.add_argument("--top", type=int, default=5)
    sub.add_parser("validate")
    args = parser.parse_args()
    if args.mode == "validate":
        return validate()

    sc = Scorer(*load_table(args.cut, args.patch, pairs=True), kappa=args.kappa)
    print(data_note(args.cut, args.patch, pairs=True))
    picks = {"blue": parse_names(sc, args.blue), "red": parse_names(sc, args.red)}
    bans, locks = parse_names(sc, args.bans), parse_names(sc, args.fearless)
    d = Draft(args.first_pick, picks, set(bans) | set(locks))
    seq = d.remaining()
    for s in ("blue", "red"):
        if picks[s]:
            desc, _ = describe_team(sc, picks[s])
            print(f"{s}: {desc}")
    if seq == []:
        z = final_roles(sc, d)[1]
        print(f"Completed draft: blue wins {100 * sigmoid(z):.1f}% (side + draft, equal teams, kappa {args.kappa})")
        return
    if seq is None or (len(bans) < 10 and not args.bans_done):
        print(f"Before the endgame ({len(picks['blue'])} + {len(picks['red'])} picks, {len(bans)} bans): "
              "use search recommend; only the picks so far are scored above.")
        return
    on_clock, table = recommend(sc, d, args.top, maybes=3)
    print(f"\n{on_clock} to pick ({ENDGAME[4 - len(seq)]}{len(picks[on_clock]) + 1}), "
          f"patch {args.patch or 'latest'}, kappa {args.kappa}. win% = {on_clock}'s win probability under best play by both "
          "teams (side + draft, equal teams, champion values strength - kappa x sd); coverage = recency-weighted pro games "
          f"of that champion-role, under {LOW_DATA:.0f} = little data: maybe good, the data can't say; "
          f"rare lately = picked in that role or banned in under {RARE_LATELY:.0%} of the last 90 days' pro games; sd = uncertainty of its "
          "strength (0.04 is ~1 win% point); matchup = its lane edge (and bot-sup duo), themes = what it adds next to its other "
          "teammates and into the enemies of other lanes, with the two biggest, if the draft ends as in "
          "then = best continuation.")
    print(table[:args.top].round(3).to_string())
    if len(table) > args.top:
        print("\nMaybe good, but little pro data (their overall rank on the left):")
        print(table[args.top:].round(3).to_string())


if __name__ == "__main__":
    main()
