"""Batched scorer for completed drafts: champion ids in, blue win logit out (side + draft, equal teams).

Search calls this on millions of drafts, so everything is numpy gathers over an (n, 5) array per team.
- With roles (champions in top..sup order): side + sum of strength[champion, role], blue minus red. With kappa = 0
  and a table on the game's patch, its chain part is joint_ratings.Model.predict_draft + side exactly; the off-role
  part uses role shares as of the table's cut (strength_table.py).
- Without roles: each team takes its best assignment over the 120 role permutations (flex picks). Only
  champion-roles with at least min_coverage recency-weighted pro games count. "Played at all" was too loose:
  Lulu's one-off jungle game sits at the prior (0), which beats her known-weak support, so search put Lulu in
  the jungle and recommended supports to her team. A champion with no role that clears the bar keeps its most
  played role; one never played in pro may take any role (at the prior). An assignment that needs an
  ineligible champion-role pays PENALTY logits per slot, so it only happens when nothing else fits.
- Search values are the plain posterior means (kappa = 0). kappa > 0 makes them strength - kappa x sd, which marks
  uncertain champion-roles down. That was the default (1) until real 2024-25 picks showed the opposite: uncertain
  ones did better than the table says (design_notes.md, "Rules and defaults"). The CLIs print the sd instead.
- Strengths are recalibrated by sign before that (SCALE): in games after each monthly fit, positive table
  strengths deliver only ~3/4 of their value and negative ones slightly more than theirs (next_patch.py; learned
  on 2024-25: x1.13 below 0, x0.75 above; 2026 alone gives x1.16 / x0.55). scale=(1, 1) is the raw model, which
  the consistency checks against Model.predict_draft use.

The solver only uses score() (and the per-champion-role values for pruning), so later pairwise or SoloQ
terms can replace this class without changes to the solver.
"""
import itertools

import numpy as np

from draft_analysis.data.ingest import ROLES

PERMS = np.array(list(itertools.permutations(range(5))))  # PERMS[p, r] = which of the 5 champions plays role r
PENALTY = 10.0
KAPPA, MIN_COVERAGE = 0.0, 5.0
SCALE = (1.13, 0.75)  # (below 0, above 0) multipliers on table strength, learned on 2024-25 (next_patch.py --period tune)


def norm(name):
    return "".join(ch for ch in name.lower() if ch.isalnum())


class Scorer:
    def __init__(self, table, side, kappa=KAPPA, min_coverage=MIN_COVERAGE, scale=SCALE):
        t = table.pivot(index="champion", columns="role")
        self.names = list(t.index)
        self.ix = {norm(c): i for i, c in enumerate(self.names)}
        get = lambda col: t[col][ROLES].to_numpy(float)
        self.strength, self.sd, self.coverage, self.games = get("strength"), get("sd"), get("coverage"), get("games")
        self.side = side
        self.kappa = kappa
        self.value = np.where(self.strength > 0, scale[1], scale[0]) * self.strength - kappa * self.sd
        eligible = self.coverage >= min_coverage
        none = ~eligible.any(1)
        eligible[none] = self.games[none] == self.games[none].max(1, keepdims=True)  # main role; never played: all
        self.eligible = eligible
        self.search_value = np.where(eligible, self.value, self.value - PENALTY)  # what search maximizes per slot

    def ids(self, names):
        return [self.ix[norm(n)] for n in names]

    def score_roles(self, blue, red):
        """blue, red: (n, 5) champion ids in role order. Blue win logit."""
        r = np.arange(5)
        return self.side + self.value[blue, r].sum(1) - self.value[red, r].sum(1)

    def team_value(self, champs, return_perm=False):
        """champs: (n, 5) champion ids in any order. Best-assignment value over the 120 role permutations.

        Value only: dynamic program over sets of filled roles (champion by champion, 80 vector max/adds instead
        of 600 gathers, ~5x faster). With return_perm, also the best assignment (PERMS row) by brute force."""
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
