"""Search before the endgame: bans and picks from the start of the draft, recommending for whoever is on the clock.

Full order relative to the first-pick team F and the other team S (rebuilt from first_pick_side, not side):
bans F S F S F S, picks F S S F F S, bans S F S F, picks S F F S. Values are minimax under the draft model,
blue win logit (side + draft, equal teams), as in endgame.py.

Lane counters, bot-sup duos and themes (what champions add next to each teammate and against each enemy) count in every
phase, so the two teams' values depend on each other.

Phase-2 bans (S F S F) are searched to the end of the draft over a pool of ~40 champions (pool()): those strong for a
team as it stands, counters to what the enemy may still pick, and strong bot-sup pairs. All endgames after these bans
share one table, and a ban is only tried if it hits the other team's winning plan (Phase2.holds), which loses nothing.
tests/test_search.py checks it against brute force. The pool is the only approximation: a much wider one changed 40
real states by 0.06 win% points on average, 0.6 at most (with themes, the value of 24 states: 0.13, 0.4 at most).

Phase 1 (bans and picks 1-6) is too deep for that, so it's searched like a chess engine: shallow() tries every
champion and the enemy's WIDTH most promising replies (one move more at LAST_BANS), and position_value() judges the result directly: the
picks so far, the best champions still there for the open roles, and who picks next. Until 2026-12-23 each move was
judged by one greedy play-out to the endgame instead. One bad pick somewhere in it moved the value by several points,
so the values jumped by 2.1 points per step along the search's own best moves, where they should stay flat.

Usage:
    python -m draft_analysis.engine.search recommend --first-pick red --blue-bans "A,B,C" --red-bans "D,E,F" \
        --blue-picks "G" --red-picks "H,I" [--fearless "..."] [--patch 16.20]   # team orders; "none" = no ban
    python -m draft_analysis.engine.search check [--wide]   # phase-2 bans: the pool vs a wider one
    python -m draft_analysis.engine.search calibrate        # position_value against the phase-2 search, ~1 min
    python -m draft_analysis.engine.search validate -n 60   # pros' bans and early picks vs the search, ~1.5 min
    python -m draft_analysis.engine.search example [-n ROW]  # one real draft, decision by decision
                                                              # (default: the last full draft before baseline.TEST_END)
"""
import argparse
import itertools
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.special import ndtr

from draft_analysis.engine.endgame import Draft, final_roles, lineups, open_roles, settled, solve, win_prob
from draft_analysis.engine.endgame import recommend as endgame_recommend
from draft_analysis.data.ingest import ROLES
from draft_analysis.engine.scorer import KAPPA, LOW_DATA, PENALTY, RARE_LATELY, Scorer, data_label

ORDER = ([("F", "ban"), ("S", "ban")] * 3 + [("F", "pick"), ("S", "pick"), ("S", "pick"), ("F", "pick"), ("F", "pick"), ("S", "pick")]
         + [("S", "ban"), ("F", "ban")] * 2 + [("S", "pick"), ("F", "pick"), ("F", "pick"), ("S", "pick")])
PHASE2_BANS, ENDGAME_START = 12, 16  # positions in ORDER
PASS = -1  # a ban that removes nothing that matters (or a missed ban)
# Phase-1 search: moves looked ahead, replies tried (see calibrate). With the pairs from the final stats, 3 moves aren't
# better: 6 of 10 drafts played by the tool have a step over 2 points either way, and it takes about five times as long
DEPTH, WIDTH = 2, 12
# The last two bans look one move further, so they see the enemy answer the first pick. Without it the value dropped by ~1.3 points at
# these bans once matchups and themes counted in full, and 26% of drafts had a step over 2 points (7% with it, 22% since the ratings
# changed on 2026-12-25, spread over all steps). Judged one move
# deeper still, choices gain +0.23 ± 0.12 points at ban 5 and -0.09 ± 0.12 at ban 6 (80 real 2026 drafts). At most ~0.7 s.
LAST_BANS = (4, 5)
PAR = 4  # position_value: an open role is worth the mean of this many best champions left
POOL, COUNTERS, REPLIES, DUOS = 6, 14, 2, 10  # champions considered from the phase-2 bans on (see pool and check)
WIDE_POOL = dict(n=12, counters=16, replies=3, duos=25)
GRID = 0.002  # phase-2 values are found to this many logits (0.05 win% points)
KEEP = 10  # Phase2: speed only
# pick_confidence: picks the best one beats with less than this probability count as tied with it. Judgment (2 to 1 odds:
# about 2 win% points between two well-known champions). Labels only. Look again if the groups feel too wide or narrow.
TIED = 2 / 3
# clear_best: how sure the tool must be to call one early pick clearly better instead of a matter of style. Judgment (3 to 1
# odds): 1.5% of the first six picks in 240 real 2026 drafts. Only the tool's own numbers: what pros pick doesn't count (Arvind).
CLEAR = 0.75
# Early picks further than this behind the best one (win% points) aren't options. Played out by the tool, 10 first picks moved by about 2
# points, so closer ones can't be told apart. Leaves 4 to 7 well-known champions at a typical early pick (40 real 2026 drafts).
CLOSE = 2.0
# pick_confidence: extra sd (logits) because two different picks also lead to different later picks. From the solver's full
# lines in the last four picks of 185 real 2025 games: 0.17 fitted on half of them, and 0.15 left no bias on the other half
# (without it, probabilities were 3 points too sure on average, 6 at S's 4th pick). Assumed to hold for the first six picks.
LATER = 0.15
PERMS_K = {k: np.array(list(itertools.permutations(range(5), k)), int).reshape(-1 if k else 1, k) for k in range(6)}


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


def roles_so_far(scorer, picks):
    """The likeliest roles of two unfinished teams: {side: champion per role, -1 = open}. Red answers blue, but who
    settles first hardly matters (endgame.settled)."""
    ways = {}
    for side in ("blue", "red"):
        c = np.array(picks[side], int)
        P = PERMS_K[len(c)]
        v = scorer.search_value[c, P].sum(1)
        P, v = P[v > v.max() - PENALTY / 2], v[v > v.max() - PENALTY / 2]
        team = np.full((len(P), 5), -1)
        np.put_along_axis(team, P, np.broadcast_to(c, P.shape), 1)
        bot, sup = team[:, 3], team[:, 4]
        ways[side] = team, v + np.where((bot >= 0) & (sup >= 0), scorer.duo_net[bot, sup], 0)
    (B, vb), (R, vr) = ways["blue"], ways["red"]
    q = vb[:, None] - vr[None]
    for r in range(5):
        b, e = B[:, None, r], R[None, :, r]
        q = q + np.where((b >= 0) & (e >= 0), scorer.lane_net[r][b, e], 0)
    i = q.min(1).argmax()
    return {"blue": B[i], "red": R[q[i].argmin()]}


def likely_roles(scorer, champs):
    """The likeliest roles of one unfinished team on its own: champion per role, -1 = open. Unlike roles_so_far it
    ignores the enemy, so a pick can't make the other team's flex champions jump to another lane."""
    c = np.array(champs, int)
    P = PERMS_K[len(c)]
    team = np.full((len(P), 5), -1)
    np.put_along_axis(team, P, np.broadcast_to(c, P.shape), 1)
    bot, sup = team[:, 3], team[:, 4]
    return team[(scorer.search_value[c, P].sum(1) + np.where((bot >= 0) & (sup >= 0), scorer.duo_net[bot, sup], 0)).argmax()]


def role_gains(scorer, roles, side):
    """(champion, role): what each champion adds to `side` as its next pick, in the roles still open (else -inf):
    strength + edge over the enemy already in that lane + duo with a partner already picked + themes with every pick so far.
    Flex picks keep their likeliest role here; the endgame solver settles them."""
    own, enemy = roles[side], roles["red" if side == "blue" else "blue"]
    out = np.full((len(scorer.names), 5), -np.inf)
    themes = scorer.theme_edges(own[own >= 0], enemy[enemy >= 0])
    for r in np.flatnonzero(own < 0):
        v = scorer.search_value[:, r] + themes
        if enemy[r] >= 0:
            v += scorer.lane_net[r][:, enemy[r]]
        if r == 3 and own[4] >= 0:
            v += scorer.duo_net[:, own[4]]
        if r == 4 and own[3] >= 0:
            v += scorer.duo_net[own[3]]
        out[:, r] = v
    return out


def gains(scorer, roles, side):
    """Each champion's best role_gains."""
    return role_gains(scorer, roles, side).max(1)


def pool(scorer, d, n=POOL, counters=COUNTERS, replies=REPLIES, duos=DUOS):
    """The champions worth considering in the rest of a draft with 3 picks per team, for each team and open role:
    the n best against every enemy that may end up in that lane and next to every possible duo partner, the best
    `replies` counters to each of the `counters` strongest champions the enemy could still put there, and the best
    `duos` whole bot-sup pairs, all counting themes with the picks so far. Not a proof: check() measures what a wider
    pool changes."""
    avail = d.available(len(scorer.names))
    values = {s: scorer.search_value + scorer.theme_edges(d.picks[s], d.picks[o])[:, None] for s, o in (("blue", "red"), ("red", "blue"))}
    may = {s: [[c for c in d.picks[s] if scorer.eligible[c, r]] for r in range(5)] for s in d.picks}
    opens = {s: open_roles(scorer, d.picks[s]) for s in d.picks}
    top = lambda v, k: avail[np.argsort(-v[avail], kind="stable")[:k]]
    zero, out = np.zeros(len(scorer.names)), set()
    for s, o in (("blue", "red"), ("red", "blue")):
        edges, V, theirs = {}, values[s], values[o]
        for r in opens[s]:
            edges[r] = [scorer.lane_net[r][:, e] for e in may[o][r]] + ([zero] if r in opens[o] or not may[o][r] else [])
            mates = [scorer.duo_net[:, p] if r == 3 else scorer.duo_net[p] for p in may[s][7 - r]] if r >= 3 else []
            if not mates or 7 - r in opens[s]:
                mates.append(zero)
            for edge, mate in itertools.product(edges[r], mates):
                out |= set(top(V[:, r] + edge + mate, n))
            if r in opens[o]:
                for e in top(theirs[:, r], counters):
                    out |= set(top(V[:, r] + np.max(mates, 0) + scorer.lane_net[r][:, e], replies))
        if 3 in edges and 4 in edges:
            for bot, sup in itertools.product(edges[3], edges[4]):
                pair = (V[:, 3] + bot)[avail, None] + (V[:, 4] + sup)[avail] + scorer.duo_net[np.ix_(avail, avail)]
                np.fill_diagonal(pair, -np.inf)
                i, j = np.unravel_index(np.argsort(-pair, axis=None)[:duos], pair.shape)
                out |= set(avail[i]) | set(avail[j])
    return np.array(sorted(out))


class Phase2:
    """Everything after the first six picks: the phase-2 bans S F S F, then the endgame S F F S. Bans don't change
    the picks, so every endgame reads one table over the pool: S's pair of last picks against F's pair, both teams'
    roles settled together. A set of available champions is a bitmask over the pool. Values here are S's logit
    without the side term."""

    def __init__(self, scorer, st, pool_size={}):
        d = st.draft()
        self.st, self.U = st, pool(scorer, d, **pool_size)
        m = self.m = len(self.U)
        S, F = d.team("S"), d.team("F")
        self.sign, self.side = (1 if S == "blue" else -1), scorer.side
        self.fg = np.array(list(itertools.combinations(range(m), 2)))
        teams = [lineups(scorer, d.picks[s], self.U[self.fg]) for s in (S, F)]
        q = settled(scorer, *teams)
        f, g = self.fg.T
        T = self.T = np.full((m, m, len(self.fg)), -np.inf, np.float32)  # S's first pick x, its last pick y, F's pair
        T[f, g] = T[g, f] = q
        k = np.arange(len(self.fg))
        T[:, f, k] = T[:, g, k] = -np.inf
        keep = min(KEEP, m)
        top = np.argpartition(-T, keep - 1, axis=1)[:, :keep]  # S's best last picks per (x, F's pair), best first
        order = np.argsort(-np.take_along_axis(T, top, 1), axis=1, kind="stable")
        self.last = np.take_along_axis(top, order, 1)
        self.value_last = np.take_along_axis(T, self.last, 1)
        x = np.arange(m)[:, None]
        self.clash = (f == x) | (g == x)
        self.full = (1 << m) - 1
        self.ends, self.memo = {}, {}

    def end(self, mask):
        """The endgame with these champions available: S's value for each (x, F's pair), who is available, and each
        x's value once F answers it best."""
        if mask not in self.ends:
            A = np.unpackbits(np.frombuffer(mask.to_bytes(32, "little"), np.uint8), bitorder="little")[:self.m].astype(bool)
            ok = A[self.last]
            R = np.take_along_axis(self.value_last, ok.argmax(1)[:, None], 1)[:, 0]
            for x, j in zip(*np.where(~ok.any(1))):  # all KEEP best are gone
                R[x, j] = self.T[x, A, j].max()
            R[self.clash] = np.inf
            R[:, ~A[self.fg].all(1)] = np.inf
            self.ends[mask] = R, A, R.min(1)
        return self.ends[mask]

    def end_value(self, mask):
        _, A, low = self.end(mask)
        return low[A].max()

    def end_holds(self, mask, t):
        """holds() once the bans are done."""
        R, A, low = self.end(mask)
        plan = 0
        if low[A].max() >= t:  # S's plan: a 4th pick, and a last pick for every answer
            x = np.where(A, low, -np.inf).argmax()
            works = (self.T[x][:, np.isfinite(R[x])] >= t) & A[:, None]
            plan |= 1 << int(x)
            while works.shape[1]:
                y = works.sum(1).argmax()
                plan |= 1 << int(y)
                works = works[:, ~works[y]]
            return True, plan
        works = (R < t)[A]  # F's plan: a pair for every 4th pick
        while len(works):
            j = works.sum(0).argmax()
            plan |= 1 << int(self.fg[j, 0]) | 1 << int(self.fg[j, 1])
            works = works[~works[:, j]]
        return False, plan

    def holds(self, mask, step, t):
        """Can S get at least t * GRID from here? Also the champions the winner's plan needs. A ban of any other
        champion leaves that plan standing, so the loser only has to try banning those: nothing is lost by it."""
        if step == ENDGAME_START:
            return self.end_holds(mask, t * GRID)
        if (mask, step, t) not in self.memo:
            mine = ORDER[step][0] == "S"
            yes, plan = self.holds(mask, step + 1, t)  # no ban
            if yes != mine:
                for i in np.flatnonzero([plan >> i & 1 for i in range(self.m)]):
                    bit = 1 << int(i)
                    yes, reply = self.holds(mask & ~bit, step + 1, t)
                    if yes == mine:
                        plan = reply | bit
                        break
                    plan |= reply
            self.memo[mask, step, t] = yes, plan
        return self.memo[mask, step, t]

    def value(self, mask, step, guess):
        """S's value under best play (rounded down to GRID), searching outward from a guess, then halving."""
        lo, width = int(np.floor(guess / GRID)), 4
        while not self.holds(mask, step, lo)[0]:
            lo, width = lo - width, 2 * width
        hi = lo + 4
        while self.holds(mask, step, hi)[0]:
            lo, hi = hi, hi + 2 * (hi - lo)
        while hi - lo > 1:
            t = (lo + hi) // 2
            lo, hi = (t, hi) if self.holds(mask, step, t)[0] else (lo, t)
        return lo * GRID

    def logit(self, v):
        return self.side + self.sign * v


def phase2_moves(scorer, st, pool_size={}):
    """Value of every ban worth considering at a phase-2 ban decision, and of no ban (a ban outside the pool counts
    as that). Returns (champion ids, PASS = -1; blue logits)."""
    p = Phase2(scorer, st, pool_size)
    v = [p.value(p.full, st.step + 1, p.end_value(p.full))]
    v += [p.value(p.full & ~(1 << i), st.step + 1, v[0]) for i in range(p.m)]
    return np.r_[PASS, p.U], p.logit(np.array(v))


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
    roles = roles_so_far(scorer, picks)
    gT, gO = (np.where(avail, gains(scorer, roles, s), -np.inf) for s in (side, "red" if side == "blue" else "blue"))
    if kind == "pick":
        score = gT + denial(gO)
    else:  # ties (e.g. both teams empty, so both want the same champion) go to the opponent's most valuable
        score = denial(gO) - denial(gT) + 1e-3 * np.where(np.isfinite(gO), gO, 0)
    return np.where(avail, score, -np.inf)


def position_value(scorer, st):
    """Blue win logit of a phase-1 state, judged directly instead of played out. For each team: its picks' ratings, lanes,
    duo and themes, plus for every open role the mean of the PAR best champions left, counting the lane, duo and themes already known.
    Then the coming phase-1 picks in draft order, each worth what it gains over that mean, which is what makes first
    pick and the bans matter. The enemy's open roles know your picks, so an easily countered pick costs you."""
    avail = np.zeros(len(scorer.names), bool)
    avail[st.draft().available(len(scorer.names))] = True
    roles = {s: likely_roles(scorer, st.picks[s]) for s in ("blue", "red")}
    z, gain = scorer.side, {}
    for side, sign in (("blue", 1), ("red", -1)):
        own = roles[side]
        filled, opened = np.flatnonzero(own >= 0), np.flatnonzero(own < 0)
        z += sign * scorer.search_value[own[filled], filled].sum()
        if own[3] >= 0 and own[4] >= 0:
            z += sign * scorer.duo_net[own[3], own[4]]
        z += sign * float(scorer.team_themes(own[None, filled])[0])
        g = gain[side] = role_gains(scorer, roles, side)
        g[~avail] = -np.inf
        par = -np.partition(-g[:, opened], PAR - 1, axis=0)[:PAR].mean(0)
        z += sign * par.sum()
        g[:, opened] -= par
    for r in range(5):
        if roles["blue"][r] >= 0 and roles["red"][r] >= 0:
            z += scorer.lane_net[r][roles["blue"][r], roles["red"][r]]
    z += scorer.against[np.ix_(*(roles[s][roles[s] >= 0] for s in ("blue", "red")))].sum()
    for letter, kind in ORDER[st.step:PHASE2_BANS]:
        if kind == "pick":
            side = st.team(letter)
            c, r = np.unravel_index(gain[side].argmax(), gain[side].shape)
            z += gain[side][c, r] * (1 if side == "blue" else -1)
            gain[side][:, r] = -np.inf
            gain["blue"][c] = gain["red"][c] = -np.inf
    return float(z)


def shallow(scorer, st, depth, width, alpha=-np.inf, beta=np.inf):
    """Alpha-beta `depth` moves deep within phase 1, over the `width` best greedy candidates per move (plus PASS at
    bans), then position_value. Blue win logit."""
    if depth == 0 or st.step >= PHASE2_BANS:
        return position_value(scorer, st)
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
        score = gains(scorer, roles_so_far(scorer, st.picks), "red" if side == "blue" else "blue")
        score[~avail] = -np.inf
    else:
        score = greedy_move(scorer, st.picks, side, kind, avail)
    top = [int(c) for c in np.argsort(-score, kind="stable")[:width] if np.isfinite(score[c])]
    return top + ([PASS] if kind == "ban" else [])


def value_after(scorer, st, champ):
    """Blue win logit of a phase-1 state after this move (PASS = no ban), searched as deep as the suggestions are."""
    return shallow(scorer, st.after(champ), DEPTH - 1 + (st.step in LAST_BANS), WIDTH)


def shallow_moves(scorer, st):
    """Values of every champion left at the current decision (and of no ban). Not a shortlist by strength: that skipped safe picks for
    stronger ones that are easy to counter, and missed the best pick by over 0.5 points in 13% of 200 early picks from real drafts."""
    moves = [int(c) for c in st.draft().available(len(scorer.names))] + ([PASS] if st.to_move()[1] == "ban" else [])
    return np.array(moves), np.array([value_after(scorer, st, c) for c in moves])


def move_values(scorer, st):
    """Blue win logit under best play after each candidate move at the current decision: exact in the endgame
    (every legal pick) and phase-2 bans (every distinct ban), shallow search in phase 1 (every
    champion). Returns (champion ids, PASS = no ban; logits)."""
    if st.step >= ENDGAME_START:
        root, z, _ = solve(scorer, st.draft())
        return root, z
    if st.step >= PHASE2_BANS:
        return phase2_moves(scorer, st)
    return shallow_moves(scorer, st)


def pick_confidence(scorer, st, moves, z):
    """How sure is the order of these picks? moves, z: champion ids and blue logits, as from move_values (any part of
    them that includes the best). Returns, in the same order, the probability that the best pick is really better than
    this one (0.5 = a coin flip), and a group number: 1 = tied with the best, 2 = tied with the best of the rest, ...

    The error of the difference: both champions' ratings, the lanes and duos already known, and LATER for the picks that
    follow. At the last pick, two champions for the same role differ in nothing else. The ratings' sd is about right on
    later pro games (tests/test_uncertainty.py); the lanes' and duos' comes from the SoloQ fit, unchecked, because pro games
    repeat too few pairs. The themes' own error isn't in it, and nor is what the model leaves out."""
    side, kind = st.to_move()
    assert kind == "pick", "bans aren't covered: a ban is worth the gap to the enemy's next choice, not one rating"
    roles = roles_so_far(scorer, st.picks)
    own, enemy = roles[side], roles["red" if side == "blue" else "blue"]
    moves = np.asarray(moves, int)
    r = role_gains(scorer, roles, side)[moves].argmax(1)
    var = scorer.sd[moves, r] ** 2
    if scorer.lane is not None:
        var = var + np.where(enemy[r] >= 0, scorer.lane_sd[r, moves, enemy[r]], 0) ** 2
        var += np.where((r == 3) & (own[4] >= 0), scorer.duo_sd[moves, own[4]], 0) ** 2
        var += np.where((r == 4) & (own[3] >= 0), scorer.duo_sd[own[3], moves], 0) ** 2
    value = np.asarray(z) * (1 if side == "blue" else -1)
    settled = (lambda i: r == r[i]) if st.step == len(ORDER) - 1 else (lambda i: np.arange(len(r)) == i)
    beats = lambda i: ndtr((value[i] - value) / np.sqrt(var[i] + var + np.where(settled(i), 0, LATER ** 2)))
    p, group = beats(value.argmax()), np.zeros(len(moves), int)
    while (group == 0).any():
        best = np.where(group == 0, value, -np.inf).argmax()
        group[(group == 0) & (beats(best) < TIED)] = group.max() + 1
    return p, group


def clear_best(p):
    """Is one pick clearly better than all the others? p: the probabilities from pick_confidence."""
    return len(p) > 1 and bool(np.sort(p)[1] >= CLEAR)  # the lowest is the best pick against itself, 0.5


def recommend(scorer, st, top=5):
    side, kind = st.to_move()
    if st.step >= ENDGAME_START:
        t = endgame_recommend(scorer, st.draft(), top)[1]
        z = np.log(t["win%"] / (100 - t["win%"])).to_numpy() * (1 if side == "blue" else -1)
        p, group = pick_confidence(scorer, st, scorer.ids(t["pick"]), z)
        return side, kind, t.assign(**{"best beats it": p, "group": group})
    moves, z = move_values(scorer, st)
    p = win_prob(z, side)
    order = np.argsort(-p, kind="stable")
    avail = np.zeros(len(scorer.names), bool)
    avail[st.draft().available(len(scorer.names))] = True
    fills = role_gains(scorer, roles_so_far(scorer, st.picks), side if kind == "pick" else "red" if side == "blue" else "blue")
    sure = pick_confidence(scorer, st, moves, z) if kind == "pick" else None
    rows = []
    for rank, i in enumerate(order[:top]):
        c = int(moves[i])
        row = {"move": "no ban" if c == PASS else scorer.names[c], "win%": 100 * p[i],
               "drop": 100 * (p[i] - p[order[rank + 1]]) if rank + 1 < len(order) else np.nan}
        if sure:
            row |= {"best beats it": sure[0][i], "group": sure[1][i]}
        if c != PASS:  # the role it would fill: for picks our own, for bans the opponent's
            r = int(np.argmax(fills[c]))
            row |= {"role": ROLES[r], "strength": scorer.strength[c, r], "sd": scorer.sd[c, r], "coverage": scorer.coverage[c, r],
                    "data": data_label(scorer.coverage[c, r], scorer.recent[c, r])}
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


def full_draft(games):
    """Which games can be replayed: first-pick side and all ten picks known."""
    picks = games[[f"{s}_pick{i}" for s in ("blue", "red") for i in range(1, 6)]]
    return games.first_pick_side.notna().to_numpy() & picks.notna().all(axis=1).to_numpy()


def sample_games(games, n, seed=0):
    from draft_analysis.ratings.baseline import in_test

    rows = np.where(in_test(games) & full_draft(games))[0]
    return np.random.default_rng(seed).choice(rows, n, replace=False)


def calibrate(n=40):
    """At the first phase-2 ban of real drafts, where the near-exact answer exists: how far off is position_value?"""
    from draft_analysis.model.champions import fearless_locks
    from draft_analysis.paths import PROCESSED_DIR
    from draft_analysis.engine.strength_table import load_table

    games = pd.read_parquet(PROCESSED_DIR / "games.parquet")
    locks = fearless_locks(games)
    month = games.date.dt.strftime("%Y-%m-01").to_numpy()
    p = []
    for g in sample_games(games, n, seed=1):
        sc = Scorer(*load_table(month[g], games.patch.iat[g], games, pairs=True))
        st = game_state(sc, games.iloc[g], locks[g], PHASE2_BANS)
        p2 = Phase2(sc, st)
        z = p2.logit(p2.value(p2.full, st.step, p2.end_value(p2.full)))
        p.append((100 * win_prob(position_value(sc, st), "blue"), 100 * win_prob(z, "blue")))
    guess, near_exact = np.array(p).T
    print(f"{n} real drafts at the first phase-2 ban, blue win%: position_value is off by "
          f"{np.abs(guess - near_exact).mean():.1f} points on average (bias {(guess - near_exact).mean():+.1f})")


def check(n=20, wide=False):
    """Speed on real 2026 phase-2 states, and with wide: what a much wider pool changes."""
    from draft_analysis.model.champions import fearless_locks
    from draft_analysis.paths import PROCESSED_DIR
    from draft_analysis.engine.strength_table import load_table

    games = pd.read_parquet(PROCESSED_DIR / "games.parquet")
    locks = fearless_locks(games)
    month = games.date.dt.strftime("%Y-%m-01").to_numpy()
    times, worst = [], 0.0
    for g in sample_games(games, n):
        row = games.iloc[g]
        sc = Scorer(*load_table(month[g], row.patch, games, pairs=True))
        st = game_state(sc, row, locks[g], PHASE2_BANS)
        S = st.team("S")
        t = time.time()
        moves, z = phase2_moves(sc, st)
        times.append(time.time() - t)
        if wide:
            m2, z2 = phase2_moves(sc, st, WIDE_POOL)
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
                pa = win_prob(value_after(sc, st, actual), side)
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
        scorers[k] = Scorer(*load_table(*k, games=games, pairs=True))
    _POOL.update(games=games, locks=fearless_locks(games), month=month, scorers=scorers)
    t = time.time()
    with get_context("fork").Pool(procs) as pool:
        res = pd.DataFrame([r for rows in pool.map(_validate_game, sample, chunksize=4) for r in rows],
                           columns=["game", "step", "side", "kind", "rank", "regret", "pass"])
    res["phase"] = np.select([res.step < 6, res.step < PHASE2_BANS], ["phase-1 bans", "phase-1 picks"], "phase-2 bans")
    print(f"{n} sampled 2026 games, {time.time() - t:.0f}s. rank = among the searched moves "
          f"(phase 1: every champion; phase 2: every distinct ban); regret in win-probability points")
    print(res.groupby("phase").agg(n=("rank", "size"), top1=("rank", lambda r: (r == 1).mean()), top5=("rank", lambda r: (r <= 5).mean()),
                                   median_rank=("rank", "median"), mean_regret=("regret", lambda x: 100 * x.mean()),
                                   median_regret=("regret", lambda x: 100 * x.median()), no_ban=("pass", "mean")).round(3).to_string())
    print("\nby draft position (1-16):")
    print(res.groupby("step").agg(kind=("kind", "first"), top5=("rank", lambda r: (r <= 5).mean()),
                                  mean_regret=("regret", lambda x: 100 * x.mean())).round(3).to_string())
    return res


def example_row(games, index=None):
    """The row to replay: `index`, or the last full draft before TEST_END. Games from TEST_END on are the next test
    set, so they're refused even when asked for."""
    from draft_analysis.ratings.baseline import TEST_END

    rows = np.where((games.date < TEST_END).to_numpy() & full_draft(games))[0]
    if index is None:
        return int(rows[-1])
    if index not in rows:
        raise SystemExit(f"row {index} can't be replayed: it needs a full pick order and a date before {TEST_END} (later games are reserved)")
    return index


def example(index=None, top=3):
    """Walk one real game's draft (default: see example_row): at every decision, the search's top moves next to what
    was played. The endgame decisions use the endgame solver."""
    from draft_analysis.model.champions import fearless_locks
    from draft_analysis.paths import PROCESSED_DIR
    from draft_analysis.engine.strength_table import load_table

    games = pd.read_parquet(PROCESSED_DIR / "games.parquet")
    g = example_row(games, index)
    row = games.iloc[g]
    sc = Scorer(*load_table(row.date.strftime("%Y-%m-01"), row.patch, games, pairs=True))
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
            pa = win_prob(value_after(sc, st, actual), side) if step < ENDGAME_START else np.nan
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
        c.add_argument("-n", type=int, default=20 if name != "example" else None,
                       help="row of games.parquet (default: the last full draft before the reserved test games)" if name == "example" else "games")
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

    sc = Scorer(*load_table(args.cut, args.patch, pairs=True), kappa=args.kappa)
    print(data_note(args.cut, args.patch, pairs=True))
    names = lambda text: [PASS if x.strip().lower() == "none" else parse_names(sc, x)[0] for x in text.split(",") if x.strip()]
    st = live_state(sc, args.first_pick, {s: names(getattr(args, f"{s}_picks")) for s in ("blue", "red")},
                    {s: names(getattr(args, f"{s}_bans")) for s in ("blue", "red")}, parse_names(sc, args.fearless))
    if st.step == len(ORDER):
        z = final_roles(sc, st.draft())[1]
        return print(f"Completed draft: blue wins {100 * win_prob(z, 'blue'):.1f}% (search values, kappa {args.kappa})")
    t = time.time()
    side, kind, table = recommend(sc, st, args.top)
    how = ("exact" if st.step >= ENDGAME_START else "searched to the end over the champions that matter" if st.step >= PHASE2_BANS
           else "rough: every champion, judged after the enemy's best reply")
    print(f"{side} to {kind} (draft position {st.step + 1} of 20, {how}, {time.time() - t:.1f}s). win% = {side}'s win "
          "probability under best play by both teams (side + draft, equal teams, strength - kappa x sd). For a ban, "
          "role/strength/sd/coverage are the champion's for the opponent. sd = uncertainty of strength (0.04 is ~1 win% point); "
          f"coverage under {LOW_DATA:.0f} = little data: maybe good, the data can't say; rare lately = "
          f"picked in that role or banned in under {RARE_LATELY:.0%} of the last 90 days' pro games."
          + (" best beats it = probability that the top pick is really better than this one; same group = too close to call." if kind == "pick" else ""))
    print(table.round(3).to_string())


if __name__ == "__main__":
    main()
