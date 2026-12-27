"""Batched scorer for completed drafts: champion ids in, blue win logit out (side + draft, equal teams).

Search calls this on millions of drafts, so everything is numpy gathers over an (n, 5) array per team.
- With roles (champions in top..sup order): side + sum of strength[champion, role], blue minus red. With kappa = 0
  and a table on the game's patch, its chain part is joint_ratings.Model.predict_draft + side exactly; the off-role
  part uses role shares as of the table's cut (strength_table.py).
- Without roles: each team takes its best assignment over the 120 role permutations (flex picks). Only
  champion-roles with at least min_coverage recency-weighted pro games count. "Played at all" was too loose:
  Lulu's one-off jungle game sits at the prior (0), which beats her known-weak support, so search put Lulu in
  the jungle and recommended supports to her team. The role must also be MIN_SHARE of the champion's (weighted) pro
  games (or SOLOQ_SHARE of its SoloQ games): with coverage alone, weak champions escaped to roles they're rarely seen in (Ambessa mid), and 22% of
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
  games gave them, and pulled towards the pair's theme value when it has few games (soloq_themes.lane_pull). score_roles() adds them. Without roles, the two teams' assignments then depend on each other, so
  team_value() and score() refuse, and endgame.solve() / final_roles() settle both teams' roles together.
- themes (soloq_themes.py, part of the same table): against[a, b] for enemies in different lanes, beside[a, b] for
  teammates other than bot-sup. Search counts them for every pair, whatever the roles, and takes them out of the lane and
  bot-sup tables again (lane_net, duo_net). So roles matter only where they did before, and the solvers stay exact.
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
# SOLOQ_SHARE: a role also counts if it's this much of the champion's SoloQ games (Pantheon support, Zyra support), whatever pros
# do. From 5, 8, 12, 20 and 30%, the lowest that costs at most 1 point of real teams given their real roles, in 2025 and in 2026
# (89.7 -> 89.8% and 91.3 -> 90.7%); it frees 13 / 11% of the real picks the rules above forbid. At 8% (Annie support) 2026 falls
# to 84.8%: weak champions escape to roles where they sit at the average. Look again if the tool can tell an unproven role from an average one.
SOLOQ_SHARE = 0.30
# SCALE: (below 0, above 0) multipliers on table strength (next_patch.py --period tune). A stopgap: the difference is
# borderline on 2024-25 (-0.39 [-0.82, +0.05]), but 2026 shows the same shortfall, and top_causes.py found no cause to
# fix instead. An asymmetric prior is untried. The ratings of 2026-12-25 need the same (x1.10, x0.56 on April 2024 to
# June 2025, x1.13, x0.57 before). Look again when the prior or the model changes.
SCALE = (1.13, 0.75)
# Labels only, no effect on values or ranking; both numbers are judgment. Look again if they show up on real meta picks.
LOW_DATA = 100.0  # below this coverage a win rate is uncertain by 5+ points: "little data" (27% of top endgame picks)
# Scorer.swing in logits (0.04 ~ 1 point): up to the first is "safe to blind", from the second on "easy to counter". Thirds of the 100
# champion-roles pros used in late 2026, before any pick (2.0 and 2.6 points). Look again when the pair tables change.
SAFE, RISKY = 0.080, 0.104
RARE_LATELY = 0.03  # picked or banned in fewer of the last 90 days' pro games: "rare lately" (strength_table.recent_share)


def data_label(coverage, recent):
    """The sd barely separates rare champion-roles from common ones (0.12 vs 0.08), so say it in words. Coverage
    counts older pro games too, so champions pros have dropped since get their own label."""
    return ", ".join(text for text, on in (("little data", coverage < LOW_DATA), ("rare lately", recent < RARE_LATELY)) if on)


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
        if "soloq" in table:
            eligible |= get("soloq") >= SOLOQ_SHARE
        none = ~eligible.any(1)
        eligible[none] = self.games[none] == self.games[none].max(1, keepdims=True)  # main role; never played: all
        self.eligible = eligible
        self.search_value = np.where(eligible, self.value, self.value - PENALTY)  # what search maximizes per slot
        self.lane = self.duo = self.against = self.beside = None
        if pairs is not None:
            n = len(self.names)
            self.lane, self.duo = np.zeros((5, n, n)), np.zeros((n, n))  # lane[role, a, b]: a's edge over b
            self.lane_sd, self.duo_sd = np.zeros((5, n, n)), np.zeros((n, n))  # only search.pick_confidence uses them
            self.against, self.beside = np.zeros((n, n)), np.zeros((n, n))  # against[a, b]: a's edge over b
            pairs = pairs if "sd" in pairs else pairs.assign(sd=0.0)
            for kind, p in pairs[pairs.a.isin(self.names) & pairs.b.isin(self.names)].groupby("kind"):
                a, b, v, sd = self.ids(p.a), self.ids(p.b), p.value.to_numpy(), p.sd.to_numpy()
                if kind in ("against", "beside"):
                    m = getattr(self, kind)
                    m[a, b], m[b, a] = v, -v if kind == "against" else v
                elif kind == "duo":
                    self.duo_sd[:] = sd.max()  # a pair never seen is as uncertain as the least-played one
                    self.duo[a, b], self.duo_sd[a, b] = v, sd
                else:
                    r = ROLES.index(kind)
                    self.lane_sd[r] = sd.max()
                    self.lane[r, a, b], self.lane[r, b, a] = v, -v
                    self.lane_sd[r, a, b] = self.lane_sd[r, b, a] = sd
            self.lane_net, self.duo_net = self.lane - self.against, self.duo - self.beside
            self.lane32, self.against32 = self.lane_net.astype(np.float32), self.against.astype(np.float32)  # for the solver's big matrices

    def ids(self, names):
        return [self.ix[norm(n)] for n in names]

    def team_themes(self, champs):
        """champs: (n, k) champion ids. What each team's champions add next to each other, over every pair."""
        return self.beside[champs[:, :, None], champs[:, None, :]].sum((1, 2)) / 2

    def theme_edges(self, own, enemy):
        """What each champion would add next to the picks `own` and against the picks `enemy`."""
        return self.beside[:, own].sum(1) + self.against[:, enemy].sum(1)

    def themes(self, c, r, own, enemy):
        """Why a pick fits: its theme value with each teammate and against each enemy in another lane, in logits. own, enemy:
        champion per role, -1 = open. [("with" or "into", champion id, value)], largest first. With lane, duo and rating this adds up."""
        out = [("with", int(a), float(self.beside[c, a])) for q, a in enumerate(own) if a >= 0 and q != r and {q, r} != {3, 4}]
        out += [("into", int(e), float(self.against[c, e])) for q, e in enumerate(enemy) if e >= 0 and q != r]
        return sorted(out, key=lambda x: -abs(x[2]))

    def outlook(self, c, r, open_to, k=3):
        """Where picking champion c for role r leads: its k best partners, best targets and worst enemies among the champions
        `open_to` (mask) that pros use lately, each in its best role. {"with" | "good into" | "bad into": [(champion id, role, logits)]},
        only pairs that help (or hurt). For early picks, which are more a choice of direction than of strength."""
        role = self.search_value.argmax(1)
        j = np.flatnonzero(open_to & (self.recent[np.arange(len(role)), role] >= RARE_LATELY) & (np.arange(len(role)) != c))
        q = role[j]
        duo = self.duo[c, j] if r == 3 else self.duo[j, c]
        mates = np.where(q == r, 0, np.where((q == 7 - r) & (r >= 3), duo, self.beside[c, j]))
        enemies = np.where(q == r, self.lane[r, c, j], self.against[c, j])
        best = lambda v: [(int(j[i]), int(q[i]), float(v[i])) for i in np.argsort(-v, kind="stable")[:k] if v[i] > 0]
        return {"with": best(mates), "good into": best(enemies), "bad into": [(i, s, -v) for i, s, v in best(-enemies)]}

    def swing(self, open_to, enemy_open):
        """How much a pick still depends on what the enemy takes: champions x 5 roles, in logits. The spread (sd) of its matchup values
        over the champions pros use lately in each role the enemy hasn't filled, all roles together. Low = safe to blind, high = easy to
        counter, but also the best counter itself. It isn't a cost: the search already lets the enemy answer. open_to: mask of the
        champions still there. enemy_open: 5 booleans. (Idea: MachineLoLing's videos on "blindability".)"""
        out = np.zeros(self.value.shape)
        for q in np.flatnonzero(enemy_open):
            w = np.where(open_to, self.recent[:, q], 0)
            w = w / max(w.sum(), 1e-9)
            for r in range(5):
                v = self.lane[r] if r == q else self.against
                out[:, r] += v ** 2 @ w - (v @ w) ** 2
        return np.sqrt(np.maximum(out, 0))

    def score_roles(self, blue, red):
        """blue, red: (n, 5) champion ids in role order. Blue win logit."""
        r = np.arange(5)
        z = self.side + self.value[blue, r].sum(1) - self.value[red, r].sum(1)
        if self.lane is not None:
            z += self.duo_net[blue[:, 3], blue[:, 4]] - self.duo_net[red[:, 3], red[:, 4]] + self.lane_net[r, blue, red].sum(1)
            z += self.team_themes(blue) - self.team_themes(red) + self.against[blue[:, :, None], red[:, None, :]].sum((1, 2))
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
