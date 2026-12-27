"""Champion strength from how games were won, not only from who won: a second look at every champion after the joint fit.

Why: a champion's games are few and their results mostly luck. Final gold, towers and kills carry the same effect with a little less
luck. But they carry style too: some champions farm or fight more without winning more, and counting a win's size as strength made
the ratings worse (ratings/margins.py). So the model knows how the two go together. A champion has an effect on each of the four
numbers (result, gold, towers, kills), and from many champions we know how much an effect on, say, towers says about the effect on
winning (LASTING and FADING below), and how much of one game's numbers is shared luck (GAME). The best guess then uses all four.

Each effect has three parts: a lasting one for the champion in any role, a small lasting one for the role, and one per role that
fades over FADES patches. The joint fit's ratings have one part that fades over 40 patches and see results only. The two are wrong
in different ways, so everything uses their average (draft_hunt/log.md rows 99 to 101).

What a game is compared with: the strength of its teams as the joint fit sees them, the side, and the value of its SoloQ pairs. All
of it is Gaussian, so a fit is one linear system: a few seconds, on the games before a cut only.
"""
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.linalg import solve_banded
from scipy.sparse.linalg import LinearOperator, cg

from draft_analysis.data.ingest import ROLES
from draft_analysis.ratings.margins import team_stats

STATS = ["win", "gold_ratio", "towers", "kills"]
# Sizes of the three parts, sds in logits, and the patches after which 1/e of the third is left. Chosen for results alone on 2019-23
# (draft_hunt/log.md rows 3 to 5), where larger, smaller, slower and faster all did worse.
CHAMPION_SD, ROLE_SD, FADING_SD, FADES = 0.07, 0.03, 0.09, 8.0
# How the four numbers go together, STATS in rows and columns: covariances in units of the effect on the result, from products of two
# different games with the same champion-role and no team in common, 2018-23 (draft_hunt/lags.py, multi.lag_model). A lasting effect on gold says
# little about winning (correlation 0.60), a fading one a lot (0.94). Measure again when there are two more years of games.
def _covariance(sds, correlations):
    c = np.eye(4)
    c[np.triu_indices(4, 1)] = correlations
    return np.outer(sds, sds) * (c + np.triu(c, 1).T)


LASTING = _covariance((1, 1.447, 1.336, 1.471), (0.605, 0.653, 0.732, 0.915, 0.537, 0.490))
FADING = _covariance((1, 1.075, 1.015, 0.927), (0.937, 0.955, 0.908, 0.954, 0.843, 0.848))
GAME = _covariance((1, 1, 1, 1), (0.873, 0.901, 0.838, 0.940, 0.915, 0.852))  # one game's leftovers, in sds of a game
LOGIT = 0.46  # sds of a game's result per logit of strength


class HowWon:
    """cs: champions.ChampionStates(games, reworks=False), the patches of each champion-role."""

    def __init__(self, games, cs):
        self.stats = team_stats(games)[STATS].to_numpy(float)
        self.y = games.blue_win.to_numpy(float)
        self.full = np.isfinite(self.stats).all(1)  # the others (a few without gold) count with their result alone
        champ_role = cs.states.champ_role
        self.roles, role_of = np.unique(champ_role, return_inverse=True)
        self.champions, champion_of = np.unique(champ_role.str.rsplit("|", n=1).str[0], return_inverse=True)
        lift = lambda of, size: cs.W @ sp.csr_matrix((np.ones(cs.S), (np.arange(cs.S), of)), shape=(cs.S, size))
        self.W = [lift(champion_of, len(self.champions)).tocsr(), lift(role_of, len(self.roles)).tocsr(), cs.W]
        self.cs, self.role_of = cs, role_of
        to_stats = lambda sd, links: np.linalg.cholesky(links * (sd * LOGIT) ** 2)
        self.B = [to_stats(CHAMPION_SD, LASTING), to_stats(ROLE_SD, LASTING), to_stats(FADING_SD, FADING)]
        # In these units every unknown has prior sd 1. The third part is a chain over patches with memory exp(-gap / FADES).
        phi = np.exp(-cs.tr_patches / FADES)
        w = 1 / (1 - phi ** 2)
        band = np.zeros((3, cs.S))
        band[1, cs.first] = 1
        np.add.at(band[1], cs.tr_to, w)
        np.add.at(band[1], cs.tr_from, w * phi ** 2)
        band[0, cs.tr_to] = band[2, cs.tr_from] = -w * phi
        self.band = band
        self.chain = sp.diags([band[2, :-1], band[1], band[0, 1:]], [-1, 0, 1]).tocsr()
        self.sizes = np.cumsum([0] + [M.shape[1] for M in self.W])
        self.v = np.zeros((self.sizes[-1], 4))
        self.effects = [np.zeros(M.shape[1]) for M in self.W]

    def _leftovers(self, n, offset):
        """n x 4: what the teams don't explain of each game's numbers, in sds of a game."""
        p = 1 / (1 + np.exp(-offset))
        out = np.zeros((n, 4))
        out[:, 0] = (self.y[:n] - p) / np.sqrt(p * (1 - p))
        full = self.full[:n]
        expected = np.c_[2 * p - 1, np.ones(n)][full]
        for k in range(1, 4):
            x = self.stats[:n, k][full]
            left = x - expected @ np.linalg.lstsq(expected, x, rcond=None)[0]
            out[full, k] = left / left.std()
        return out

    def fit(self, n, offset):
        """On the first n games. offset: what else the model expects of each of them (teams, side, pairs), in logits."""
        full = self.full[:n, None]
        weigh = lambda x: np.where(full, x @ np.linalg.inv(GAME), x * [1 / GAME[0, 0], 0, 0, 0])
        W = [M[:n] for M in self.W]
        WT = [M.T.tocsr() for M in W]
        parts = [slice(a, b) for a, b in zip(self.sizes[:-1], self.sizes[1:])]

        def to_unknowns(x):  # games x 4 -> unknowns
            return np.concatenate([MT @ (x @ B) for MT, B in zip(WT, self.B)])

        def curvature(v):
            v = v.reshape(self.v.shape)
            out = to_unknowns(weigh(sum(M @ (v[s] @ B.T) for M, B, s in zip(W, self.B, parts))))
            out += np.concatenate([v[parts[0]], v[parts[1]], self.chain @ v[parts[2]]])
            return out.ravel()

        diagonal = [np.outer(MT.multiply(MT) @ np.ones(n), np.diag(B.T @ np.linalg.inv(GAME) @ B)) for MT, B in zip(WT, self.B)]

        def roughly_solve(r):  # each champion on its own, the chains exactly
            r = r.reshape(self.v.shape)
            out = np.empty_like(r)
            for d, s in zip(diagonal[:2], parts[:2]):
                out[s] = r[s] / (d + 1)
            for k in range(4):
                band = self.band.copy()
                band[1] += diagonal[2][:, k]
                out[parts[2], k] = solve_banded((1, 1), band, r[parts[2], k], check_finite=False)
            return out.ravel()

        size = 2 * (self.v.size,)
        right = to_unknowns(weigh(self._leftovers(n, offset))).ravel()
        v = cg(LinearOperator(size, matvec=curvature), right, x0=self.v.ravel(), M=LinearOperator(size, matvec=roughly_solve), rtol=1e-7, maxiter=500)[0]
        self.v = v.reshape(self.v.shape)
        self.effects = [self.v[s] @ B[0] / LOGIT for s, B in zip(parts, self.B)]  # on the result, in logits
        return self

    def predict(self, rows):
        """Blue's edge from its champions, in logits."""
        return sum(M[rows] @ e for M, e in zip(self.W, self.effects))

    def state(self):
        """The strengths, to save next to a fit."""
        return dict(zip(("won_champion", "won_role", "won_fading"), self.effects))


def strength_at(cs, rank, champions, saved):
    """champions x 5 roles: strength on the patch with this rank (champions.patch_ranks), from what HowWon.state() saved. A role the champion
    was never played in still has the champion's own lasting part."""
    roles, role_of = np.unique(cs.states.champ_role, return_inverse=True)
    names = np.unique(cs.states.champ_role.str.rsplit("|", n=1).str[0])
    out = np.repeat(pd.Series(saved["won_champion"], names).reindex(champions).fillna(0).to_numpy()[:, None], 5, 1)
    patch = cs.states.patch.to_numpy()
    seen = np.flatnonzero(patch <= rank)
    last = seen[np.flatnonzero(np.r_[role_of[seen][1:] != role_of[seen][:-1], True])]  # states are sorted by champion-role, then patch
    of_role = pd.Series(saved["won_role"], roles).add(pd.Series(saved["won_fading"][last] * np.exp(-(rank - patch[last]) / FADES), roles[role_of[last]]), fill_value=0)
    return out + np.stack([of_role.reindex([f"{c}|{r}" for c in champions]).fillna(0).to_numpy() for r in ROLES], 1)
