"""Search before the endgame: bans and picks from the start of the draft, recommending for whoever is on the clock.

Full order relative to the first-pick team F and the other team S (rebuilt from first_pick_side, not side):
bans F S F S F S, picks F S S F F S, bans S F S F, picks S F F S. Values are minimax under the draft model,
blue win logit (side + draft, equal teams), as in endgame.py.

Phase-2 bans (S F S F, then the endgame) are solved exactly. With additive champion values only the top champions
per (team, role it can still fill) can matter: with n removals (bans + picks) left, a champion outside the top n
for every such (team, role) always has a better one left when anyone picks, so banning it equals not banning
(PASS) and nobody ever picks it. Search: alpha-beta (prunes lines that can't change the result) over those
candidates plus PASS, with the leaves solved by endgame.exact on its own exact pool (top 4 per team and role).

Phase 1 (bans and picks 1-6) is too deep to solve exactly. shallow() runs alpha-beta DEPTH moves ahead over the
WIDTH best candidates by a greedy score (picks: own value + denial of the opponent's best; bans: the opponent's
denial minus our own, ties to the opponent's most valuable; candidate bans are ordered by value to the opponent),
and values the leaves by playing greedily to the endgame and solving that exactly. The ROOT best-scoring moves are
searched at the root. Calibrated where the exact answer exists (phase-2 first bans, real 2026 states): the choice
gives up ~0.1-0.2 win-probability points vs the exact best, and states are valued within ~0.3-0.6 points. In
phase 1 the rollouts are longer, and state values move ~0.8 points between depths 1 and 3, so differences
smaller than that between phase-1 moves are noise.

Usage:
    python -m draft_analysis.engine.search recommend --first-pick red --blue-bans "A,B,C" --red-bans "D,E,F" \
        --blue-picks "G" --red-picks "H,I" [--fearless "..."] [--patch 16.20]   # team orders; "none" = no ban
    python -m draft_analysis.engine.search check [--wide]   # phase-2 pruning vs wider candidate sets
    python -m draft_analysis.engine.search calibrate        # shallow search vs exact at phase-2 states
    python -m draft_analysis.engine.search validate -n 240  # pros' bans and early picks vs the search, ~4 min
    python -m draft_analysis.engine.search example [-n ROW]  # one real draft, decision by decision (default: last game)
"""
import argparse
import itertools
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from draft_analysis.engine.endgame import Draft, candidates, exact, minimax, open_roles, win_prob
from draft_analysis.data.ingest import ROLES
from draft_analysis.engine.scorer import KAPPA, LOW_DATA, Scorer, data_label

ORDER = ([("F", "ban"), ("S", "ban")] * 3 + [("F", "pick"), ("S", "pick"), ("S", "pick"), ("F", "pick"), ("F", "pick"), ("S", "pick")]
         + [("S", "ban"), ("F", "ban")] * 2 + [("S", "pick"), ("F", "pick"), ("F", "pick"), ("S", "pick")])
PHASE2_BANS, ENDGAME_START = 12, 16  # positions in ORDER
PASS = -1  # a ban that removes nothing that matters (or a missed ban)
DEPTH, WIDTH, ROOT = 2, 6, 20  # phase-1 search (depth 2 calibrated best; see calibrate)


@dataclass
class State:
    first: str  # side with first pick
    picks: dict  # side -> champion ids in that team's pick order
    bans: list = field(default_factory=list)  # ban ids in draft order, both teams, PASS for none
    locked: frozenset = frozenset()  # fearless lock-outs

    def team(self, letter):
        return self.first if letter == "F" else ("red" if self.first == "blue" else "blue")

    @property
    def step(self):
        n = len(self.bans) + len(self.picks["blue"]) + len(self.picks["red"])
        done = ORDER[:n]
        if (sum(k == "ban" for _, k in done) != len(self.bans)
                or any(sum(1 for t, k in done if k == "pick" and self.team(t) == s) != len(self.picks[s]) for s in ("blue", "red"))):
            raise ValueError("picks and bans so far don't match the draft order")
        return n

    def to_move(self):
        letter, kind = ORDER[self.step]
        return self.team(letter), kind

    def gone(self):
        return {b for b in self.bans if b != PASS} | set(self.locked)

    def draft(self):
        return Draft(self.first, self.picks, self.gone())

    def after(self, champ):
        side, kind = self.to_move()
        if kind == "ban":
            return State(self.first, self.picks, self.bans + [champ], self.locked)
        return State(self.first, {**self.picks, side: self.picks[side] + [champ]}, self.bans, self.locked)


def endgame_value(scorer, st):
    """Blue win logit of a state at the start of the endgame (phase-2 bans done), under best play."""
    d = st.draft()
    avail = d.available(len(scorer.names))
    _, z = exact(scorer, d, candidates(scorer, d, avail, ["blue", "red"]))
    return z.max() if d.team("S") == "blue" else z.min()


class Phase2:
    """Exact search over the phase-2 bans from one state. Picks don't change during these bans, so each team's
    value for every pair of added champions is computed once over the candidate pool U, and a leaf (the endgame
    after the bans) is a lookup on the still-available part of U: best play over the top 4 per team and open
    role, as in endgame.exact. Availability is a bitmask over U, which also keys the memo."""

    def __init__(self, scorer, st, extra=0):
        self.sc, self.st, self.extra = scorer, st, extra  # extra: wider candidate sets than exactness needs (check)
        d = st.draft()
        self.S, self.F = d.team("S"), d.team("F")
        avail = d.available(len(scorer.names))
        self.U = U = candidates(scorer, d, avail, ["blue", "red"], per_role=len(ORDER) - st.step + extra)
        m = len(U)
        A, B = np.meshgrid(U, U, indexing="ij")
        tv = lambda side: scorer.team_value(np.stack([np.full(m * m, c) for c in st.picks[side]] + [A.ravel(), B.ravel()], 1)).reshape(m, m)
        self.vs, self.vf = tv(self.S), tv(self.F)
        np.fill_diagonal(self.vs, -np.inf)
        self.orders = [np.argsort(-scorer.search_value[U, r], kind="stable")
                       for side in ("blue", "red") for r in open_roles(scorer, st.picks[side])]
        self.threat = {side: scorer.search_value[U][:, open_roles(scorer, st.picks["red" if side == "blue" else "blue"])].max(1)
                       for side in ("blue", "red")}
        self.sign = 1.0 if self.S == "blue" else -1.0
        self.memo, self.leaves = {}, {}

    def bits(self, mask):
        return (mask >> np.arange(len(self.U), dtype=object) & 1).astype(bool)

    def top_available(self, mask, n):
        avail = self.bits(mask)
        return np.unique(np.concatenate([o[avail[o]][:n] for o in self.orders]))

    def leaf(self, mask):
        if mask in self.leaves:
            return self.leaves[mask]
        P = self.top_available(mask, 4 + self.extra)
        vs, vf = self.vs[np.ix_(P, P)], self.vf[np.ix_(P, P)]
        m = len(P)
        a = np.arange(m)
        order = np.argsort(-vs, axis=1, kind="stable")[:, :4]  # S's best last picks after its 4th pick x
        f, g = a[None, :, None, None], a[None, None, :, None]
        ok = (order[:, None, None, :] != f) & (order[:, None, None, :] != g)  # (x, f, g, k)
        best = vs[a[:, None, None], np.take_along_axis(np.broadcast_to(order[:, None, None, :], ok.shape), ok.argmax(-1)[..., None], -1)[..., 0]]
        u = best - vf[None]
        u[(a[None, :, None] == a[None, None, :]) | (a[None, :, None] == a[:, None, None]) | (a[None, None, :] == a[:, None, None])] = np.inf
        self.leaves[mask] = v = self.sc.side + self.sign * u.min((1, 2)).max()
        return v

    def value(self, mask, step, alpha=-np.inf, beta=np.inf):
        """Blue win logit under best play, alpha-beta with a memo on (available set, position)."""
        if step == ENDGAME_START:
            return self.leaf(mask)
        key = (mask, step)
        if key in self.memo:
            flag, v = self.memo[key]
            if flag == 0 or (flag > 0 and v >= beta) or (flag < 0 and v <= alpha):
                return v
        blue = self.st.team(ORDER[step][0]) == "blue"
        a0, b0 = alpha, beta
        best = -np.inf if blue else np.inf
        for i in self.moves(mask, step):
            v = self.value(mask & ~(1 << int(i)) if i >= 0 else mask, step + 1, alpha, beta)
            if blue:
                best, alpha = max(best, v), max(alpha, v)
            else:
                best, beta = min(best, v), min(beta, v)
            if alpha >= beta:
                break
        self.memo[key] = (0 if a0 < best < b0 else (1 if best >= b0 else -1), best)
        return best

    def moves(self, mask, step):
        """Candidate bans (positions in U, -1 = PASS): exact top-n per team and open role, n = removals left,
        most threatening to the other team first."""
        c = self.top_available(mask, len(ORDER) - step + self.extra)
        side = self.st.team(ORDER[step][0])
        return list(c[np.argsort(-self.threat[side][c], kind="stable")]) + [-1]


def phase2_moves(scorer, st, extra=0):
    """Value of every distinct ban at a phase-2 ban decision: the exact candidates plus PASS (any other ban is
    equivalent to PASS). Returns (champion ids, PASS = -1; blue logits)."""
    p = Phase2(scorer, st, extra)
    full = (1 << len(p.U)) - 1
    moves = p.moves(full, st.step)
    z = np.array([p.value(full & ~(1 << int(i)) if i >= 0 else full, st.step + 1) for i in moves])
    return np.array([p.U[i] if i >= 0 else PASS for i in moves]), z


PERMS_K = {k: np.array(list(itertools.permutations(range(5), k))) for k in range(1, 5)}


def gains(scorer, champs):
    """Each champion's value to a team as its next pick: its best role among those the team's current best
    assignment leaves open (no re-assignment of earlier picks; the exact endgame handles flex at the end)."""
    if len(champs) == 5:
        return np.full(len(scorer.names), -np.inf)
    used = []
    if champs:
        P = PERMS_K[len(champs)]
        used = P[scorer.search_value[np.array(champs, int)[None, :], P].sum(1).argmax()]
    return scorer.search_value[:, [r for r in range(5) if r not in used]].max(1)


def denial(g):
    """How much a team loses if each champion disappears: best minus second-best for its best champion, else 0."""
    out = np.zeros(len(g))
    if np.isfinite(g).sum() >= 2:
        i = int(np.argmax(g))
        out[i] = g[i] - np.partition(g, -2)[-2]
    return out


def greedy_move(scorer, picks, side, kind, avail):
    """The greedy choice: picks take own value + denial of the opponent's best; bans take the opponent's
    denial minus our own (don't ban what we'd lose ourselves)."""
    other = "red" if side == "blue" else "blue"
    gT, gO = gains(scorer, picks[side]), gains(scorer, picks[other])
    gT[~avail], gO[~avail] = -np.inf, -np.inf
    if kind == "pick":
        score = gT + denial(gO)
    else:  # ties (e.g. both teams empty, so both want the same champion) go to the opponent's most valuable
        score = denial(gO) - denial(gT) + 1e-3 * np.where(np.isfinite(gO), gO, 0)
    score[~avail] = -np.inf
    return score


def rollout(scorer, st):
    """Play greedily up to the endgame (phase-2 bans done), so the exact endgame can value the state."""
    avail = np.ones(len(scorer.names), bool)
    avail[list(st.gone() | set(st.picks["blue"]) | set(st.picks["red"]))] = False
    picks, bans = {s: list(v) for s, v in st.picks.items()}, list(st.bans)
    for step in range(st.step, ENDGAME_START):
        letter, kind = ORDER[step]
        side = st.team(letter)
        c = int(np.argmax(greedy_move(scorer, picks, side, kind, avail)))
        (picks[side] if kind == "pick" else bans).append(c)
        avail[c] = False
    return State(st.first, picks, bans, st.locked)


def shallow(scorer, st, depth, width, alpha=-np.inf, beta=np.inf):
    """Depth-limited alpha-beta over the `width` best greedy candidates per move (plus PASS at bans); leaves
    valued by a greedy rollout to the endgame and the exact endgame. Blue win logit."""
    if st.step >= ENDGAME_START:
        return endgame_value(scorer, st)
    if depth == 0:
        return endgame_value(scorer, rollout(scorer, st))
    side, kind = st.to_move()
    blue = side == "blue"
    best = -np.inf if blue else np.inf
    for c in shallow_candidates(scorer, st, width):
        v = shallow(scorer, st.after(c), depth - 1, width, alpha, beta)
        if blue:
            best, alpha = max(best, v), max(alpha, v)
        else:
            best, beta = min(best, v), min(beta, v)
        if alpha >= beta:
            break
    return best


def shallow_candidates(scorer, st, width):
    side, kind = st.to_move()
    avail = np.zeros(len(scorer.names), bool)
    avail[st.draft().available(len(scorer.names))] = True
    if kind == "ban":  # worth considering: what the opponent would most like to have (the greedy ban only scores its best)
        score = gains(scorer, st.picks["red" if side == "blue" else "blue"])
        score[~avail] = -np.inf
    else:
        score = greedy_move(scorer, st.picks, side, kind, avail)
    top = [int(c) for c in np.argsort(-score, kind="stable")[:width] if np.isfinite(score[c])]
    return top + ([PASS] if kind == "ban" else [])


def shallow_moves(scorer, st, depth=DEPTH, width=WIDTH, root=ROOT):
    """Values of the `root` best greedy candidates at the current decision, each searched `depth` - 1 deeper."""
    moves = shallow_candidates(scorer, st, root)
    return np.array(moves), np.array([shallow(scorer, st.after(c), depth - 1, width) for c in moves])


def move_values(scorer, st):
    """Blue win logit under best play after each candidate move at the current decision: exact in the endgame
    (every legal pick) and phase-2 bans (every distinct ban), shallow search in phase 1 (the ROOT best by greedy
    score). Returns (champion ids, PASS = no ban; logits)."""
    if st.step >= ENDGAME_START:
        root, z, _ = minimax(scorer, st.draft())
        return root, z
    if st.step >= PHASE2_BANS:
        return phase2_moves(scorer, st)
    return shallow_moves(scorer, st)


def recommend(scorer, st, top=5):
    side, kind = st.to_move()
    other = "red" if side == "blue" else "blue"
    moves, z = move_values(scorer, st)
    p = win_prob(z, side)
    order = np.argsort(-p, kind="stable")
    rows = []
    for rank, i in enumerate(order[:top]):
        c = int(moves[i])
        row = {"move": "no ban" if c == PASS else scorer.names[c], "win%": 100 * p[i],
               "drop": 100 * (p[i] - p[order[rank + 1]]) if rank + 1 < len(order) else np.nan}
        if c != PASS:  # the role it would fill: for picks our own, for bans the opponent's
            team = st.picks[side if kind == "pick" else other]
            g = np.full(5, -np.inf)
            for r in range(5):
                if r in (open_roles(scorer, team) if len(team) < 5 else []):
                    g[r] = scorer.search_value[c, r]
            r = int(np.argmax(g)) if np.isfinite(g).any() else int(np.argmax(scorer.search_value[c]))
            row |= {"role": ROLES[r], "strength": scorer.strength[c, r], "sd": scorer.sd[c, r], "coverage": scorer.coverage[c, r],
                    "data": data_label(scorer.coverage[c, r])}
        rows.append(row)
    return side, kind, pd.DataFrame(rows, index=range(1, len(rows) + 1))


def game_state(scorer, row, locks, step):
    """The real draft of a game (row of games.parquet) as it stood before position `step` of ORDER. A missing
    ban counts as PASS."""
    F = row.first_pick_side.lower()
    st = State(F, {"blue": [], "red": []}, [], frozenset(scorer.ids(list(locks))))
    n = {"ban": {"blue": 0, "red": 0}, "pick": {"blue": 0, "red": 0}}
    for letter, kind in ORDER[:step]:
        side = st.team(letter)
        n[kind][side] += 1
        c = row[f"{side}_{kind}{n[kind][side]}"]
        st = st.after(scorer.ids([c])[0] if isinstance(c, str) else PASS)
    return st


def sample_games(games, n, seed=0):
    from draft_analysis.ratings.baseline import in_test

    rows = np.where(in_test(games) & games.first_pick_side.notna().to_numpy()
                    & games[[f"{s}_pick{i}" for s in ("blue", "red") for i in range(1, 6)]].notna().all(axis=1).to_numpy())[0]
    return np.random.default_rng(seed).choice(rows, n, replace=False)


def calibrate(n=20, settings=((1, 6), (2, 6), (3, 6))):
    """At phase-2 first bans, where the exact answer exists: how good is the shallow search's choice
    (regret under exact values, in win-probability points) and its value of the state, per (depth, width)."""
    from draft_analysis.model.champions import fearless_locks
    from draft_analysis.paths import PROCESSED_DIR
    from draft_analysis.engine.strength_table import load_table

    games = pd.read_parquet(PROCESSED_DIR / "games.parquet")
    locks = fearless_locks(games)
    month = games.date.dt.strftime("%Y-%m-01").to_numpy()
    res = []
    for g in sample_games(games, n, seed=1):
        row = games.iloc[g]
        sc = Scorer(*load_table(month[g], row.patch, games))
        st = game_state(sc, row, locks[g], PHASE2_BANS)
        side = st.to_move()[0]
        moves, z = phase2_moves(sc, st)
        exact_p = dict(zip(moves.tolist(), win_prob(z, side)))
        best = max(exact_p.values())
        roll = win_prob(endgame_value(sc, rollout(sc, st)), side)
        res.append({"setting": "rollout only", "regret": np.nan, "top1": np.nan, "value_err": 100 * (roll - best), "s": 0.0})
        for depth, width in settings:
            t = time.time()
            m2, z2 = shallow_moves(sc, st, depth, width)
            p2 = win_prob(z2, side)
            c = int(m2[np.argmax(p2)])
            got = exact_p.get(c, exact_p[PASS])
            res.append({"setting": f"depth {depth}, width {width}", "regret": 100 * (best - got), "top1": got >= best - 1e-12,
                        "value_err": 100 * (p2.max() - best), "s": time.time() - t})
        print(f"{row.date:%Y-%m-%d} {row.league}: exact best {100 * best:.1f}%; "
              + "; ".join(f"{r['setting']} regret {r['regret']:.2f}" for r in res[-len(settings):]), flush=True)
    r = pd.DataFrame(res)
    print(r.groupby("setting").agg(regret_pts=("regret", "mean"), top1=("top1", "mean"), value_err_pts=("value_err", "mean"),
                                   value_abs_err_pts=("value_err", lambda x: x.abs().mean()), seconds=("s", "mean")).round(3).to_string())


def check(n=20, wide=False):
    """Exactness and speed on real 2026 phase-2 states: pruned candidates vs. twice as many."""
    from draft_analysis.model.champions import fearless_locks
    from draft_analysis.paths import PROCESSED_DIR
    from draft_analysis.engine.strength_table import load_table

    games = pd.read_parquet(PROCESSED_DIR / "games.parquet")
    locks = fearless_locks(games)
    month = games.date.dt.strftime("%Y-%m-01").to_numpy()
    times, worst = [], 0.0
    for g in sample_games(games, n):
        row = games.iloc[g]
        sc = Scorer(*load_table(month[g], row.patch, games))
        st = game_state(sc, row, locks[g], PHASE2_BANS)
        S = st.team("S")
        t = time.time()
        moves, z = phase2_moves(sc, st)
        times.append(time.time() - t)
        if wide:
            m2, z2 = phase2_moves(sc, st, extra=3)
            ref = dict(zip(moves.tolist(), z))
            gap = max(abs(v - ref.get(c, ref[PASS])) for c, v in zip(m2.tolist(), z2))
            worst = max(worst, gap)
            print(f"  wider candidates ({len(m2)}): max gap {gap:.2e}", flush=True)
        print(f"{row.date:%Y-%m-%d} {row.league} {row.blue_team} vs {row.red_team}: {len(moves)} ban candidates, "
              f"best {sc.names[moves[np.argmax(win_prob(z, S))]] if moves[np.argmax(win_prob(z, S))] != PASS else 'PASS'} "
              f"{100 * win_prob(z, S).max():.1f}% for {S}, {times[-1]:.1f}s", flush=True)
    print(f"median {np.median(times):.1f}s, max {np.max(times):.1f}s per phase-2 first ban"
          + (f"; pruned vs wider candidates, max gap {worst:.2e} logits" if wide else ""))


_POOL = {}


def _validate_game(g):
    from threadpoolctl import threadpool_limits

    games, locks, month = _POOL["games"], _POOL["locks"], _POOL["month"]
    row = games.iloc[g]
    sc = _POOL["scorers"][(month[g], row.patch)]
    out = []
    with threadpool_limits(1):
        for step in range(ENDGAME_START):
            st = game_state(sc, row, locks[g], step)
            side, kind = st.to_move()
            nxt = game_state(sc, row, locks[g], step + 1)
            actual = (nxt.bans if kind == "ban" else nxt.picks[side])[-1]
            moves, z = move_values(sc, st)
            p = win_prob(z, side)
            if actual in moves:
                pa = p[list(moves).index(actual)]
            elif step >= PHASE2_BANS:  # outside the exact candidates: same as no ban
                pa = p[list(moves).index(PASS)]
            else:
                pa = win_prob(shallow(sc, st.after(actual), DEPTH - 1, WIDTH), side)
            out.append((g, step, side, kind, int((p > pa + 1e-12).sum()) + 1, p.max() - pa, actual == PASS))
    return out


def validate(n=240, procs=8):
    """Pros' bans and picks before the endgame (sampled 2026 games): rank among the searched moves and the
    win-probability points they give up vs the search's best, by draft phase."""
    from multiprocessing import get_context

    from draft_analysis.model.champions import fearless_locks
    from draft_analysis.paths import PROCESSED_DIR
    from draft_analysis.engine.strength_table import load_table

    games = pd.read_parquet(PROCESSED_DIR / "games.parquet")
    month = games.date.dt.strftime("%Y-%m-01").to_numpy()
    sample = sample_games(games, n, seed=3)
    scorers = {(month[g], games.patch.iat[g]): None for g in sample}
    for k in scorers:
        scorers[k] = Scorer(*load_table(*k, games=games))
    _POOL.update(games=games, locks=fearless_locks(games), month=month, scorers=scorers)
    t = time.time()
    with get_context("fork").Pool(procs) as pool:
        res = pd.DataFrame([r for rows in pool.map(_validate_game, sample, chunksize=4) for r in rows],
                           columns=["game", "step", "side", "kind", "rank", "regret", "pass"])
    res["phase"] = np.select([res.step < 6, res.step < PHASE2_BANS], ["phase-1 bans", "phase-1 picks"], "phase-2 bans")
    print(f"{n} sampled 2026 games, {time.time() - t:.0f}s. rank = among the searched moves "
          f"(phase 1: the {ROOT} best-looking plus the actual; phase 2: every distinct ban); regret in win-probability points")
    print(res.groupby("phase").agg(n=("rank", "size"), top1=("rank", lambda r: (r == 1).mean()), top5=("rank", lambda r: (r <= 5).mean()),
                                   median_rank=("rank", "median"), mean_regret=("regret", lambda x: 100 * x.mean()),
                                   median_regret=("regret", lambda x: 100 * x.median()), no_ban=("pass", "mean")).round(3).to_string())
    print("\nby draft position (1-16):")
    print(res.groupby("step").agg(kind=("kind", "first"), top5=("rank", lambda r: (r <= 5).mean()),
                                  mean_regret=("regret", lambda x: 100 * x.mean())).round(3).to_string())
    return res


def example(index=-1, top=3):
    """Walk one real game's draft (default: the last game in the data): at every decision, the search's top moves
    next to what was played. The endgame decisions use the endgame solver."""
    from draft_analysis.model.champions import fearless_locks
    from draft_analysis.paths import PROCESSED_DIR
    from draft_analysis.engine.strength_table import load_table

    games = pd.read_parquet(PROCESSED_DIR / "games.parquet")
    g = index % len(games)
    row = games.iloc[g]
    sc = Scorer(*load_table(row.date.strftime("%Y-%m-01"), row.patch, games))
    locks = fearless_locks(games)[g]
    print(f"{row.date:%Y-%m-%d} {row.league} {row.blue_team} (blue) vs {row.red_team} (red), patch {row.patch}, "
          f"first pick {row.first_pick_side.lower()}; {'blue' if row.blue_win else 'red'} won. Fit before {row.date:%Y-%m-01}."
          + (f" Fearless locks: {', '.join(sorted(locks))}." if locks else ""))
    for step in range(len(ORDER)):
        st = game_state(sc, row, locks, step)
        side, kind = st.to_move()
        actual = (game_state(sc, row, locks, step + 1).bans if kind == "ban" else game_state(sc, row, locks, step + 1).picks[side])[-1]
        moves, z = move_values(sc, st)
        p = win_prob(z, side)
        name = lambda c: "no ban" if c == PASS else sc.names[c]
        if actual in moves:
            pa = p[list(moves).index(actual)]
        elif kind == "ban" and step >= PHASE2_BANS:
            pa = p[list(moves).index(PASS)]
        else:
            pa = win_prob(shallow(sc, st.after(actual), DEPTH - 1, WIDTH), side) if step < ENDGAME_START else np.nan
        order = np.argsort(-p, kind="stable")[:top]
        print(f"{step + 1:2d}. {side:4s} {kind:4s}  actual {name(actual):14s} {100 * pa:5.1f}%  |  best: "
              + ", ".join(f"{name(int(moves[i]))} {100 * p[i]:.1f}%" for i in order))


def live_state(scorer, first, picks, bans, locked):
    """Replay the draft order from each team's picks and bans so far (own order; PASS for a missed ban)."""
    st = State(first, {"blue": [], "red": []}, [], frozenset(locked))
    used = {(k, s): 0 for k in ("ban", "pick") for s in ("blue", "red")}
    src = {("pick", s): picks[s] for s in picks} | {("ban", s): bans[s] for s in bans}
    for letter, kind in ORDER:
        side = st.team(letter)
        if used[(kind, side)] == len(src[(kind, side)]):
            break
        st = st.after(src[(kind, side)][used[(kind, side)]])
        used[(kind, side)] += 1
    if any(used[k] != len(v) for k, v in src.items()):
        raise SystemExit("those picks and bans don't fit the draft order (check first pick and each team's counts)")
    return st


def main():
    from draft_analysis.engine.endgame import parse_names
    from draft_analysis.engine.strength_table import data_note, load_table

    parser = argparse.ArgumentParser(description="Draft search: recommendations from the first ban to the last pick.")
    sub = parser.add_subparsers(dest="mode", required=True)
    rec = sub.add_parser("recommend")
    rec.add_argument("--first-pick", choices=["blue", "red"], required=True)
    for s in ("blue", "red"):
        rec.add_argument(f"--{s}-bans", default="", help=f"{s}'s bans so far in order, comma-separated; 'none' = no ban")
        rec.add_argument(f"--{s}-picks", default="", help=f"{s}'s picks so far in order")
    rec.add_argument("--fearless", default="", help="champions locked out by fearless")
    rec.add_argument("--patch")
    rec.add_argument("--cut", help="use the fit on games before this date (default: all games)")
    rec.add_argument("--kappa", type=float, default=KAPPA)
    rec.add_argument("--top", type=int, default=8)
    for name in ("check", "calibrate", "validate", "example"):
        c = sub.add_parser(name)
        c.add_argument("-n", type=int, default=20 if name != "example" else -1, help="games (example: row index, -1 = last)")
        c.add_argument("--wide", action="store_true", help="check: also solve with 3 more candidates per team and role")
    args = parser.parse_args()
    if args.mode == "check":
        return check(args.n, args.wide)
    if args.mode == "calibrate":
        return calibrate(args.n)
    if args.mode == "validate":
        return validate(args.n)
    if args.mode == "example":
        return example(args.n)

    sc = Scorer(*load_table(args.cut, args.patch), kappa=args.kappa)
    print(data_note(args.cut, args.patch))
    names = lambda text: [PASS if x.strip().lower() == "none" else parse_names(sc, x)[0] for x in text.split(",") if x.strip()]
    st = live_state(sc, args.first_pick, {s: names(getattr(args, f"{s}_picks")) for s in ("blue", "red")},
                    {s: names(getattr(args, f"{s}_bans")) for s in ("blue", "red")}, parse_names(sc, args.fearless))
    if st.step == len(ORDER):
        z = sc.score(np.array([st.picks["blue"]]), np.array([st.picks["red"]]))[0]
        return print(f"Completed draft: blue wins {100 * win_prob(z, 'blue'):.1f}% (search values, kappa {args.kappa})")
    t = time.time()
    side, kind, table = recommend(sc, st, args.top)
    how = "exact" if st.step >= PHASE2_BANS else f"search {DEPTH} moves deep over the {ROOT} best-looking moves"
    print(f"{side} to {kind} (draft position {st.step + 1} of 20, {how}, {time.time() - t:.1f}s). win% = {side}'s win "
          "probability under best play by both teams (side + draft, equal teams, strength - kappa x sd). For a ban, "
          "role/strength/sd/coverage are the champion's for the opponent. sd = uncertainty of strength (0.04 is ~1 win% point); "
          f"coverage under {LOW_DATA:.0f} = low: maybe good, the data can't say.")
    print(table.round(3).to_string())


if __name__ == "__main__":
    main()
