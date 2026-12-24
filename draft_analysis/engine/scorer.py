"""Batched scorer for completed drafts: champion ids in, blue win logit out (side + draft, equal teams).

Search calls this on millions of drafts, so everything is numpy gathers over an (n, 5) array per team.
- With roles (champions in top..sup order): side + sum of strength[champion, role], blue minus red. With kappa = 0
  and a table on the game's patch, its chain part is joint_ratings.Model.predict_draft + side exactly; the off-role
  part uses role shares as of the table's cut (strength_table.py).
- Without roles: each team takes its best assignment over the 120 role permutations (flex picks). Only
  champion-roles with at least min_coverage recency-weighted pro games count. "Played at all" was too loose:
  Lulu's one-off jungle game sits at the prior (0), which beats her known-weak support, so search put Lulu in
  the jungle and recommended supports to her team. The role must also be MIN_SHARE of the champion's (weighted) pro
  games: with coverage alone, weak champions escaped to roles they're rarely seen in (Ambessa mid), and 22% of
  real teams got other roles than they played (7-10% with the share). A champion with no role that clears the bar
  keeps its most played role; one never played in pro may take any role (at the prior). An assignment that needs
  an ineligible champion-role pays PENALTY logits per slot, so it only happens when nothing else fits.
- Search values are the plain posterior means (kappa = 0). kappa > 0 makes them strength - kappa x sd, which marks
  uncertain champion-roles down. That was the default (1) until real 2024-25 picks showed the opposite: uncertain
  ones did better than the table says (see KAPPA). The CLIs print the sd instead.
- Strengths are recalibrated by sign before that (SCALE): in games after each monthly fit, positive table
  strengths deliver only ~3/4 of their value and negative ones slightly more than theirs (next_patch.py; learned
  on 2024-25: x1.13 below 0, x0.75 above; 2026 alone gives x1.16 / x0.55). scale=(1, 1) is the raw model, which
  the consistency checks against Model.predict_draft use.
- pairs (strength_table.load_pairs): lane counters and bot-sup duos learned from SoloQ, already times the weight pro
  games gave them. score_roles() adds them. Without roles, the two teams' assignments then depend on each other, so
  team_value() and score() refuse, and endgame.solve() / final_roles() settle both teams' roles together.
"""
import itertools

import numpy as np

from draft_analysis.data.ingest import ROLES

PERMS = np.array(list(itertools.permutations(range(5))))  # PERMS[p, r] = which of the 5 champions plays role r
PENALTY = 10.0

# Working choices, not findings. Each says where it comes from (tests on 2024-25) and when to look at it again.
# KAPPA was 1, set by judgment. Contradicted: the effect of sd is +1.33 [+0.44, +2.21] where kappa 1 needs about -1.
# Not made negative: pros probably pick rare champions when they've prepared them.
KAPPA = 0.0
# MIN_COVERAGE has no support: the 1,277 real picks it forbids did +0.157 [+0.032, +0.300] logits better than the table
# says. Kept as a guard, since pros chose those on purpose and the solver would invent them.
MIN_COVERAGE = 5.0
# MIN_SHARE: 2025 / 2026 teams given the roles they really played: 78 / 77% without it, 90 / 93% at 5%, 92 / 93% at
# 10%, which forbids more real roles (9 / 8% of teams, against 6 / 4%). Look again if a real flex pick is missing.
MIN_SHARE = 0.05
# SCALE: (below 0, above 0) multipliers on table strength (next_patch.py --period tune). A stopgap: the difference is
# borderline on 2024-25 (-0.39 [-0.82, +0.05]), but 2026 shows the same shortfall, and top_causes.py found no cause to
# fix instead. An asymmetric prior is untried. Look again when the prior or the model changes.
SCALE = (1.13, 0.75)
# Labels only, no effect on values or ranking; both numbers are judgment. Look again if they show up on real meta picks.
LOW_DATA = 100.0  # below this coverage a win rate is uncertain by 5+ points: "low: maybe" (27% of top endgame picks)
RARE_LATELY = 0.03  # picked in fewer of the last 90 days' pro games: "rare lately" (strength_table.recent_share)


def data_label(coverage, recent):
    """The sd barely separates rare champion-roles from common ones (0.12 vs 0.08), so say it in words. Coverage
    counts older pro games too, so champions pros have dropped since get their own label."""
    return ", ".join(text for text, on in (("low: maybe", coverage < LOW_DATA), ("rare lately", recent < RARE_LATELY)) if on)


def norm(name):
    return "".join(ch for ch in name.lower() if ch.isalnum())


class Scorer:
    def __init__(self, table, side, pairs=None, kappa=KAPPA, min_coverage=MIN_COVERAGE, scale=SCALE):
        t = table.pivot(index="champion", columns="role")
        self.names = list(t.index)
        self.ix = {norm(c): i for i, c in enumerate(self.names)}
        get = lambda col: t[col][ROLES].to_numpy(float)
        self.strength, self.sd, self.coverage, self.games = get("strength"), get("sd"), get("coverage"), get("games")
        self.recent = get("recent") if "recent" in table else np.ones_like(self.coverage)  # only labels use it
        self.side = side
        self.kappa = kappa
        self.value = np.where(self.strength > 0, scale[1], scale[0]) * self.strength - kappa * self.sd
        share = self.coverage / np.maximum(self.coverage.sum(1, keepdims=True), 1e-9)
        eligible = (self.coverage >= min_coverage) & (share >= MIN_SHARE)
        none = ~eligible.any(1)
        eligible[none] = self.games[none] == self.games[none].max(1, keepdims=True)  # main role; never played: all
        self.eligible = eligible
        self.search_value = np.where(eligible, self.value, self.value - PENALTY)  # what search maximizes per slot
        self.lane = self.duo = None
        if pairs is not None:
            n = len(self.names)
            self.lane, self.duo = np.zeros((5, n, n)), np.zeros((n, n))  # lane[role, a, b]: a's edge over b
            for kind, p in pairs[pairs.a.isin(self.names) & pairs.b.isin(self.names)].groupby("kind"):
                a, b, v = self.ids(p.a), self.ids(p.b), p.value.to_numpy()
                if kind == "duo":
                    self.duo[a, b] = v
                else:
                    self.lane[ROLES.index(kind), a, b], self.lane[ROLES.index(kind), b, a] = v, -v
            self.lane32 = self.lane.astype(np.float32)  # for the endgame solver's big matrices

    def ids(self, names):
        return [self.ix[norm(n)] for n in names]

    def score_roles(self, blue, red):
        """blue, red: (n, 5) champion ids in role order. Blue win logit."""
        r = np.arange(5)
        z = self.side + self.value[blue, r].sum(1) - self.value[red, r].sum(1)
        if self.lane is not None:
            z += self.duo[blue[:, 3], blue[:, 4]] - self.duo[red[:, 3], red[:, 4]] + self.lane[r, blue, red].sum(1)
        return z

    def team_value(self, champs, return_perm=False):
        """champs: (n, 5) champion ids in any order. Best-assignment value over the 120 role permutations.

        Value only: dynamic program over sets of filled roles (champion by champion, 80 vector max/adds instead
        of 600 gathers, ~5x faster). With return_perm, also the best assignment (PERMS row) by brute force.
        Only without matchups: with them a team's best roles depend on the enemy's (endgame.solve, final_roles)."""
        assert self.lane is None, "additive shortcut on a scorer with matchups"
        champs = np.asarray(champs)
        if return_perm:
            r = np.arange(5)
            tot = self.search_value[champs[:, :, None], r][:, PERMS, r].sum(2)  # (n, 120)
            best = tot.argmax(1)
            return tot[np.arange(len(tot)), best], PERMS[best]
        dp = {0: np.zeros(len(champs))}
        for i in range(5):
            Vi = self.search_value[champs[:, i]]  # (n, role)
            new = {}
            for mask, v in dp.items():
                for r in range(5):
                    if not mask >> r & 1:
                        cand = v + Vi[:, r]
                        m = mask | 1 << r
                        new[m] = cand if m not in new else np.maximum(new[m], cand)
            dp = new
        return dp[31]

    def score(self, blue, red):
        """blue, red: (n, 5) champion ids, roles unknown. Blue win logit with each team's best assignment."""
        return self.side + self.team_value(blue) - self.team_value(red)
