"""Joint ("whole-history") player ratings: every player's skill over time, fit to all games at once.

Why not Elo: Elo updates one game at a time, so leagues that rarely meet drift apart as separate rating
pools (Galions was "expected" to beat T1 Academy 70-79%), and a veteran farms points while their team's
rookies are still underrated (Thayger, Cuzz). Here every game is fit together, so cross-league games,
transfers and a rookie's later results all inform every rating at once, on one scale.

Model, fit by MAP (the most likely ratings given the games and the priors):
- skill[player, month]. Team strength = mean of its players. P(blue wins) = sigmoid(side + blue - red).
- Each player's skill minus their debut league's average is an Ornstein-Uhlenbeck process: a random walk
  pulled back toward that average (time constant REVERT_MONTHS, spread SIGMA_SKILL). With a plain random
  walk a long career's prior range grows without bound, so whoever stayed longest on a strong team (Faker)
  absorbed all of its success.
- Rookies start at their debut league's average (learned) with spread SIGMA_DEBUT. Changing league adds drift.
- Lane stats (optional): lane score = a_role * ((skill + style) - (opponent skill + style)) + noise. Gold/XP/CS
  diff at 15 vs the direct opponent is the only individual evidence, so it's what splits credit between
  teammates. `style` is a per-player offset for lane stats that don't win games (passive or bully laners), and
  a per-champion, per-role, per-year term takes the lane advantage that comes from the champion (lane bullies),
  so a player's rating doesn't absorb their champion pool.

What the data can and can't determine: team strength and league levels are well determined.
An individual's rating has a posterior sd of ~300 points from wins alone and ~160 with lane stats, and role
levels aren't identified at all (every team fields one player per role), so players are only ranked within role.

Usage:
    python -m draft_analysis.ratings.joint_ratings [--no-lanes]
Run time: ~8 min (~3 min with --no-lanes), 8 processes.
"""
import argparse
import time
from multiprocessing import get_context

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.linalg import solve_banded
from scipy.sparse.linalg import LinearOperator, cg
from threadpoolctl import threadpool_limits

from draft_analysis.ratings.baseline import TEST_START, WARMUP_END, features, in_test, scores, walk_forward
from draft_analysis.data.ingest import ROLES
from draft_analysis.data.leagues import LEAGUE_LINEAGE, home_leagues, tier1_leagues
from draft_analysis.paths import PROCESSED_DIR
from draft_analysis.ratings.elo import player_key, pregame_ratings, rosters
from draft_analysis.ratings.stat_ratings import STATS, player_games

ELO = 400 / np.log(10)  # 1 logit unit in Elo points
# Chosen by 2024-25 walk-forward log loss (weekly refits). Skill units are logits per player.
REVERT_MONTHS, SIGMA_SKILL, SIGMA_DEBUT, SIGMA_MOVE, SIGMA_LEAGUE = 120, 2.5, 1.8, 0.3, 1.0
LANE_WEIGHT, SIGMA_STYLE, SIGMA_CHAMP = 1.0, 1.0, 0.3
SIGMA_STYLE_MARGIN = 0.1  # champions' own effect on the margin. 0.2 predicts the same on January 2024 to June 2025
LANE_FIT_END = WARMUP_END  # lane coefficients come from games before the tuning period


class Games:
    """Index structures over all games (sorted by date): player-months, transitions, debuts."""

    def __init__(self, games):
        self.games = games
        homes = home_leagues(games)
        teams = rosters(games)
        rows, players, weights, home = [], [], [], []
        for side, sign in (("blue", 1.0), ("red", -1.0)):
            side_home = homes[f"{side}_home"].to_numpy()
            for g, plist in enumerate(teams[side]):
                known = [p for p in plist if p is not None]
                for p in known:
                    rows.append(g)
                    players.append(p)
                    weights.append(sign / len(known))
                    home.append(side_home[g])
        slots = pd.DataFrame({"game": rows, "player": players, "w": weights, "home": home})
        slots["month"] = (games.date.dt.year * 12 + games.date.dt.month - 1).to_numpy()[slots.game]
        pp = slots.groupby(["player", "month"]).agg(last_game=("game", "max")).reset_index()  # sorted by player, month
        slots["col"] = pd.MultiIndex.from_frame(pp[["player", "month"]]).get_indexer(pd.MultiIndex.from_frame(slots[["player", "month"]]))
        by_game = slots.sort_values("game")
        pp["home_first"] = by_game.drop_duplicates("col").set_index("col").home.sort_index().to_numpy()
        pp["home_last"] = by_game.drop_duplicates("col", keep="last").set_index("col").home.sort_index().to_numpy()
        self.slots, self.pp, self.P = slots, pp, len(pp)
        self.A = sp.csr_matrix((slots.w, (slots.game, slots.col)), shape=(len(games), self.P))

        i = np.where(pp.player.to_numpy()[1:] == pp.player.to_numpy()[:-1])[0]  # consecutive months of one player
        self.tr_from, self.tr_to = i, i + 1
        self.tr_months = (pp.month.to_numpy()[i + 1] - pp.month.to_numpy()[i]).astype(float)
        self.tr_move = pp.home_last.to_numpy()[i] != pp.home_first.to_numpy()[i + 1]
        is_debut = np.ones(self.P, bool)
        is_debut[i + 1] = False
        self.debut = np.where(is_debut)[0]
        self.player_of_col = np.repeat(np.arange(len(self.debut)), np.diff(np.r_[self.debut, self.P]))
        self.leagues = sorted(set(pp.home_first.to_numpy()[self.debut]))
        self.debut_league = pd.Index(self.leagues).get_indexer(pp.home_first.to_numpy()[self.debut])
        self.y = games.blue_win.to_numpy().astype(float)
        self.date = games.date.to_numpy()


def lane_matchups(idx):
    """One row per game and role from the blue player's view: lane score z and both players' columns.

    z = average of gold/XP/CS diff at 15, each scaled by its standard deviation within role. The diffs are
    exactly antisymmetric (red's = -blue's), so the blue row carries all the information.
    """
    pg = player_games(idx.games)
    for s in STATS:
        pg[s] = pg[s] / pg.groupby("position")[s].transform("std")
    pg["z"] = pg[STATS].mean(axis=1)
    pg["game"] = pd.Series(np.arange(len(idx.games)), index=idx.games.game_id).reindex(pg.gameid).to_numpy()
    blue = pg[pg.side == "Blue"].set_index(["game", "position"])[["player", "z"]]
    red = pg[pg.side == "Red"].set_index(["game", "position"])[["player"]].rename(columns={"player": "opp"})
    lanes = blue.join(red, how="inner").reset_index().sort_values("game", ignore_index=True)
    g = idx.games
    for col, side in (("champ", "blue"), ("opp_champ", "red")):
        champ = np.select([lanes.position == r for r in ROLES], [g[f"{side}_{r}_champion"].to_numpy()[lanes.game] for r in ROLES])
        lanes[col] = champ + "|" + lanes.position + "|" + g.date.dt.year.to_numpy()[lanes.game].astype(str)  # patches change lane strength
    month = (idx.games.date.dt.year * 12 + idx.games.date.dt.month - 1).to_numpy()[lanes.game]
    key = pd.MultiIndex.from_frame(idx.pp[["player", "month"]])
    lanes["col"] = key.get_indexer(pd.MultiIndex.from_arrays([lanes.player, month]))
    lanes["opp_col"] = key.get_indexer(pd.MultiIndex.from_arrays([lanes.opp, month]))
    return lanes[(lanes.col >= 0) & (lanes.opp_col >= 0)].reset_index(drop=True)


def lane_coefficients(idx, lanes):
    """Per role, how lane score relates to skill: z = a * (skill - opponent's skill) + noise(sd).

    Regressed on games before LANE_FIT_END against a wins-only fit on those games. Regressing on posterior
    means doesn't attenuate the slope the way regressing on a noisy measurement would.
    """
    n = int(np.searchsorted(idx.date, np.datetime64(LANE_FIT_END)))
    model = Model(idx)
    model.fit(n)
    early = lanes[lanes.game < n]
    ds = model.theta[early.col] - model.theta[early.opp_col]
    coef = {}
    for role in ROLES:
        m = (early.position == role).to_numpy()
        a = np.sum(early.z.to_numpy()[m] * ds[m]) / np.sum(ds[m] ** 2)
        coef[role] = (a, float(np.std(early.z.to_numpy()[m] - a * ds[m])))
    return coef


class Model:
    """Parameters: [skill per player-month (P), debut-league averages (L), lane style per player (NP),
    champion lane strength per champion and role (NC), team terms (NT), champion styles in the margin (NM), side].

    team_terms: games x NT matrix, blue - red, one learned weight per column (prior sd 1), counted with the ratings
    (experience.py). margins: how each game was won, a second observation of rating difference + team terms + side
    (margins.py), with margin_styles (games x NM) as its own champion terms. Both are off by default."""

    def __init__(self, idx, lanes=None, coef=None, lane_weight=LANE_WEIGHT, sigma_style=SIGMA_STYLE, sigma_champ=SIGMA_CHAMP,
                 cs=None, sigma_draft=None, draft_revert=None, draft_jump=0.0, extra=(), team_terms=None, margins=(), margin_styles=None):
        self.idx = idx
        P, L = idx.P, len(idx.leagues)
        NP = len(idx.debut) if lanes is not None else 0
        champs = pd.Index(sorted(set(lanes.champ) | set(lanes.opp_champ))) if lanes is not None and sigma_champ else pd.Index([])
        NC = len(champs)
        self.champs = champs
        S = cs.S if cs is not None else 0  # champion-role strength per patch in the win equation (champions.py)
        # extra: more draft terms as (games x K matrix, prior sd), blue - red, one learned weight per column
        # (presence features, matchup pairs; draft_model.py)
        self.X = sp.hstack([sp.csr_matrix(X) for X, _ in extra]).tocsr() if extra else None
        K = self.X.shape[1] if extra else 0
        self.team = sp.csr_matrix(team_terms) if team_terms is not None else None
        NT = self.team.shape[1] if self.team is not None else 0
        NM = margin_styles.shape[1] if margins else 0
        self.team0 = P + L + NP + NC
        self.cs, self.draft0 = cs, self.team0 + NT + NM
        N = self.draft0 + S + K + 1
        T = len(idx.tr_from)
        league_of_col = np.repeat(idx.debut_league, np.diff(np.r_[idx.debut, P]))

        # Ornstein-Uhlenbeck transitions: skill[t+dt] - mu = phi * (skill[t] - mu) + noise
        phi = np.exp(-idx.tr_months / REVERT_MONTHS)
        r = np.arange(T)
        D = sp.csr_matrix((np.r_[np.ones(T), -phi, phi - 1], (np.r_[r, r, r], np.r_[idx.tr_to, idx.tr_from, P + league_of_col[idx.tr_from]])),
                          shape=(T, N))
        wD = 1 / (SIGMA_SKILL ** 2 * (1 - phi ** 2) + SIGMA_MOVE ** 2 * idx.tr_move)
        nd = len(idx.debut)
        B = sp.csr_matrix((np.r_[np.ones(nd), -np.ones(nd)], (np.r_[np.arange(nd), np.arange(nd)], np.r_[idx.debut, P + idx.debut_league])),
                          shape=(nd, N))
        self.quad = [(D, wD), (B, np.full(nd, 1 / SIGMA_DEBUT ** 2))]  # prior terms 0.5 * w * (M @ theta)^2
        self.ridge = np.r_[np.zeros(P), np.full(L, 1 / SIGMA_LEAGUE ** 2), np.full(NP, 1 / sigma_style ** 2), np.full(NC, 1 / (sigma_champ or 1) ** 2),
                           np.ones(NT), np.full(NM, 1 / SIGMA_STYLE_MARGIN ** 2), np.zeros(S), *[np.full(sp.csr_matrix(X).shape[1], 1 / sd ** 2) for X, sd in extra], 0.0]
        self.band = np.zeros((3, N))  # each player's month chain is tridiagonal: used as the CG preconditioner
        self.band[0, idx.tr_to] = -wD * phi
        self.band[2, idx.tr_from] = -wD * phi
        n_games = idx.A.shape[0]
        blocks = [idx.A, sp.csr_matrix((n_games, L + NP + NC)), *([self.team] if NT else []), sp.csr_matrix((n_games, NM))]
        if S:
            # Each champion-role's strength over patches is an Ornstein-Uhlenbeck chain around 0 (stationary sd
            # sigma_draft, time constant draft_revert patches), so few games on one patch borrow from its neighbours.
            # The whole chain shifts by its long-run average when that is what the games say.
            c0, n_tr = self.draft0, len(cs.tr_from)
            phi_c = np.exp(-cs.tr_patches / draft_revert)
            w_c = 1 / (sigma_draft ** 2 * (1 - phi_c ** 2) + draft_jump ** 2 * cs.tr_changed)  # reworks can jump
            r = np.arange(n_tr)
            Dc = sp.csr_matrix((np.r_[np.ones(n_tr), -phi_c], (np.r_[r, r], np.r_[c0 + cs.tr_to, c0 + cs.tr_from])), shape=(n_tr, N))
            self.quad.append((Dc, w_c))
            self.ridge[c0 + cs.first] = 1 / sigma_draft ** 2
            self.band[0, c0 + cs.tr_to] = -w_c * phi_c  # the chains are tridiagonal too
            self.band[2, c0 + cs.tr_from] = -w_c * phi_c
            blocks.append(cs.W)
        if K:
            blocks.append(self.X)
        self.A = sp.hstack(blocks + [np.ones((n_games, 1))]).tocsr()

        self.margins = []
        for value, a, sd in margins:
            rows = np.flatnonzero(np.isfinite(value))
            strength = self.A[:, :self.team0 + NT]  # not the draft: champions have their own terms here
            M = sp.hstack([a * strength[rows], margin_styles[rows], sp.csr_matrix((len(rows), S + K)), np.full((len(rows), 1), a)]).tocsr()
            self.margins.append((rows, M, np.full(len(rows), 1 / sd ** 2), value[rows]))

        self.lane_game = np.zeros(0, int)
        if lanes is not None:
            a = lanes.position.map({k: v[0] for k, v in coef.items()}).to_numpy()
            sd = lanes.position.map({k: v[1] for k, v in coef.items()}).to_numpy()
            style = P + L + idx.player_of_col
            n = np.arange(len(lanes))
            vals, rows, cols = [a, -a, a, -a], [n] * 4, [lanes.col, lanes.opp_col, style[lanes.col], style[lanes.opp_col]]
            if NC:  # lane bullies win lane whoever plays them: that part of the lane score belongs to the champion
                vals += [np.ones(len(n)), -np.ones(len(n))]
                rows += [n, n]
                cols += [P + L + NP + champs.get_indexer(lanes.champ), P + L + NP + champs.get_indexer(lanes.opp_champ)]
            self.Z = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(len(lanes), N))
            self.z, self.wZ, self.lane_game = lanes.z.to_numpy(), lane_weight / sd ** 2, lanes.game.to_numpy()
        self.theta = np.zeros(N)

    def _terms(self, n_train):
        """Everything a fit on the first n_train games needs: the game matrix and the quadratic terms
        0.5 * w * (M @ theta - target)^2 (priors, plus lane stats of those games), with transposes cached."""
        nl = int(np.searchsorted(self.lane_game, n_train))
        quad = [(M, w, 0.0) for M, w in self.quad]
        if nl:
            quad.append((self.Z[:nl], self.wZ[:nl], self.z[:nl]))
        for rows, M, w, value in self.margins:
            k = int(np.searchsorted(rows, n_train))
            quad.append((M[:k], w[:k], value[:k]))
        A = self.A[:n_train]
        quad = [(M, M.T.tocsr(), M.multiply(M).T.tocsr(), w, t) for M, w, t in quad]
        return A, A.T.tocsr(), A.multiply(A).T.tocsr(), quad

    def _hessian(self, terms, theta):
        A, AT, A2T, quad = terms
        p = 1 / (1 + np.exp(-(A @ theta)))
        w = p * (1 - p)

        def hv(v):
            return AT @ (w * (A @ v)) + sum(MT @ (wq * (M @ v)) for M, MT, _, wq, _ in quad) + self.ridge * v

        diag = A2T @ w + sum(M2T @ wq for _, _, M2T, wq, _ in quad) + self.ridge + 1e-9
        N = len(theta)
        ab = self.band.copy()
        ab[1] = diag
        H = LinearOperator((N, N), matvec=hv)
        M = LinearOperator((N, N), matvec=lambda v: solve_banded((1, 1), ab, v, check_finite=False))
        return p, H, M

    def fit(self, n_train, tol=1e-3, max_newton=30):
        """MAP fit on the first n_train games by Newton's method, each step solved by preconditioned CG.
        Warm-starts from the previous fit, so refitting after one more day takes a few steps."""
        terms = self._terms(n_train)
        A, AT, _, quad = terms
        y = self.idx.y[:n_train]

        def objective(theta):
            z = A @ theta
            return (np.sum(np.logaddexp(0, z) - y * z) + 0.5 * np.sum(self.ridge * theta ** 2)
                    + 0.5 * sum(np.sum(wq * (M @ theta - t) ** 2) for M, _, _, wq, t in quad))

        theta, f = self.theta.copy(), objective(self.theta)
        for _ in range(max_newton):
            p, H, M = self._hessian(terms, theta)
            grad = AT @ (p - y) + self.ridge * theta + sum(MT @ (wq * (Mq @ theta - t)) for Mq, MT, _, wq, t in quad)
            gmax = np.abs(grad).max()
            if gmax < tol:
                break
            step = cg(H, -grad, M=M, rtol=min(0.1, gmax), maxiter=500)[0]
            slope, a = grad @ step, 1.0
            while a > 1e-8:  # backtracking line search
                new = theta + a * step
                f_new = objective(new)
                if np.isfinite(f_new) and f_new <= f + 1e-4 * a * slope:
                    break
                a /= 2
            else:
                break
            theta, f = new, f_new
        self.theta = theta

    def predict(self, rows):
        """Rating difference (blue - red, logits, team terms included, without the side term) for games `rows`."""
        out = self.idx.A[rows] @ self.theta[:self.idx.P]
        if self.team is not None:
            out += self.team[rows] @ self.theta[self.team0:self.team0 + self.team.shape[1]]
        return out

    def predict_draft(self, rows):
        """The draft's contribution (blue - red champion-role strengths, logits) for games `rows`."""
        S = self.cs.S if self.cs is not None else 0
        out = np.zeros(len(rows))
        if S:
            out += self.cs.W[rows] @ self.theta[self.draft0:self.draft0 + S]
        if self.X is not None:
            out += self.X[rows] @ self.theta[self.draft0 + S:-1]
        return out

    @property
    def side(self):
        return self.theta[-1]

    def posterior_sd(self, directions):
        """Laplace approximation (curvature of the fit around its best value): sd of u @ theta for each vector u,
        i.e. sqrt(u' H^-1 u). Includes the uncertainty of the player's whole league, not just their own games."""
        _, H, M = self._hessian(self._terms(len(self.idx.y)), self.theta)
        return np.array([np.sqrt(max(u @ cg(H, u, M=M, rtol=1e-4, maxiter=3000)[0], 0.0)) for u in directions])


_POOL = {}


def _walk_chunk(cuts):
    with threadpool_limits(1):  # 8 processes x many BLAS threads made it 10x slower
        model = Model(_POOL["idx"], _POOL["lanes"], _POOL["coef"], **_POOL["kwargs"])
        after = _POOL["after"]() if _POOL["after"] else None
        out = []
        for a, b in zip(cuts[:-1], cuts[1:]):
            model.fit(a)
            rows = np.arange(a, b)
            out.append((rows, model.predict(rows), model.predict_draft(rows), np.full(b - a, model.side), *([after(model, a, rows)] if after else [])))
        return out


def walk_forward_diffs(idx, lanes=None, coef=None, start=WARMUP_END, end=None, freq="D", procs=8, after=None, **kwargs):
    """For every game from `start` (to `end`) on, from a fit on all games of earlier days (or weeks, freq="W"):
    rating difference, draft difference (0 without champion terms) and the fitted side term. after() makes a function
    (model, number of games it was fit on, rows to forecast) that adds a fourth value, from a second look after each fit (how_won.py)."""
    assert (np.diff(idx.date) >= np.timedelta64(0)).all(), "games must be sorted by date: fit(n) trains on the first n games"
    dates = pd.Series(idx.date)
    period = dates[(dates >= start) & (dates < (end or "2100"))].dt.to_period(freq)
    cuts = list(period.index[(period != period.shift()).to_numpy()]) + [period.index[-1] + 1]
    bounds = np.linspace(0, len(cuts) - 1, procs + 1).round().astype(int)
    _POOL.update(idx=idx, lanes=lanes, coef=coef, kwargs=kwargs, after=after)
    with get_context("fork").Pool(procs) as pool:
        chunks = pool.map(_walk_chunk, [cuts[bounds[i]:bounds[i + 1] + 1] for i in range(procs)])
    out = np.full((4 if after else 3, len(dates)), np.nan)
    for rows, *vals in (x for chunk in chunks for x in chunk):
        out[:, rows] = vals
    return out


def rankings(model, top=10):
    """League levels (vs LCK) and, per role, the top active players relative to that role's 2026 LCK average.

    Rankings are within role only: every team fields one player per role, so role levels aren't identified
    (shifting all supports up and everyone else down changes no prediction). League levels don't depend on
    that, since every league has one player per role per game. Each player's sd is for their rating minus
    the role's LCK average, so uncertainty shared by the whole role cancels (it turns out to be small: the
    uncertainty is in splitting credit between teammates).
    """
    idx, g = model.idx, model.idx.games
    league = g.league.replace(LEAGUE_LINEAGE).to_numpy()
    slots = idx.slots
    role = role_of_slots(idx)
    rating = model.theta[slots.col.to_numpy()] * ELO
    tier1 = tier1_leagues(g, home_leagues(g))
    dom = (slots.home.to_numpy() == league[slots.game]) & (idx.date[slots.game] >= np.datetime64(TEST_START))
    lck = rating[dom & (slots.home.to_numpy() == "LCK")].mean()
    level = pd.Series(rating[dom] - lck).groupby(slots.home.to_numpy()[dom]).agg(["mean", "size"])
    level = level[level["size"] >= 500]["mean"].sort_values(ascending=False)

    last = idx.pp.groupby("player").tail(1)
    players = pd.DataFrame({"col": last.index, "home": last.home_last.to_numpy(),
                            "last": idx.date[last.last_game.to_numpy()]}, index=last.player).join(latest_names(g))
    players["games"] = slots.groupby("player").size()
    players = players[(players.games >= 50) & (players["last"] >= np.datetime64("2026-07-01"))].dropna(subset=["role"])
    players["tier1"] = players.home.isin(tier1)
    tables = {}
    for r in ROLES:
        ref = dom & (slots.home.to_numpy() == "LCK") & (role == r)  # the role's 2026 LCK player-games
        u_ref = np.bincount(slots.col.to_numpy()[ref], minlength=len(model.theta)) / ref.sum()
        x = players[players.role == r].copy()
        x["rating"] = (model.theta[x.col] - u_ref @ model.theta) * ELO
        x = x.sort_values("rating", ascending=False, ignore_index=True).head(top)
        dirs = []
        for c in x.col:
            u = -u_ref.copy()
            u[c] += 1
            dirs.append(u)
        x["sd"] = model.posterior_sd(dirs) * ELO
        x.index += 1
        tables[r] = x
    return level, tables


def latest_names(games):
    slots = [(s, r) for s in ("blue", "red") for r in ROLES]
    seen = pd.DataFrame([(player_key(i, n), n, r) for s, r in slots for i, n in zip(games[f"{s}_{r}_player_id"], games[f"{s}_{r}_player"])],
                        columns=["player", "name", "role"])
    seen["order"] = np.tile(np.arange(len(games)), len(slots))
    return seen.dropna(subset=["player"]).sort_values("order").drop_duplicates("player", keep="last").set_index("player")[["name", "role"]]


def role_of_slots(idx):
    """Role of each slot (player in a game)."""
    g = idx.games
    parts = [pd.DataFrame({"game": np.arange(len(g)), "player": [player_key(i, n) for i, n in zip(g[f"{s}_{r}_player_id"], g[f"{s}_{r}_player"])],
                           "role": r, "blue": s == "blue"}) for s in ("blue", "red") for r in ROLES]
    roles = pd.concat(parts).dropna(subset=["player"]).drop_duplicates(["game", "player", "blue"])
    key = idx.slots.assign(blue=idx.slots.w > 0)[["game", "player", "blue"]]
    return key.merge(roles, on=["game", "player", "blue"], how="left").role.to_numpy()


def main():
    parser = argparse.ArgumentParser(description="Joint player ratings: walk-forward test and global rankings.")
    parser.add_argument("--no-lanes", action="store_true", help="wins and losses only")
    use_lanes = not parser.parse_args().no_lanes

    t = time.time()
    games = pd.read_parquet(PROCESSED_DIR / "games.parquet")
    idx = Games(games)
    lanes = coef = None
    if use_lanes:
        lanes = lane_matchups(idx)
        coef = lane_coefficients(idx, lanes)
        print("lane coefficients (a, noise sd):", {k: tuple(round(x, 3) for x in v) for k, v in coef.items()})
    diff = walk_forward_diffs(idx, lanes, coef)[0]
    print(f"walk-forward done ({time.time() - t:.0f}s)")

    X = features(games, {"elo": pregame_ratings(games, 48)})
    X["joint_diff"] = np.nan_to_num(diff)
    test = in_test(games)
    homes = home_leagues(games)
    cross = (homes.blue_home != homes.red_home).to_numpy()
    y = games.blue_win.to_numpy()
    rows = {}
    for name, cols in {"Elo K=48 + side + first pick": ["elo_diff", "blue_first_pick"],
                       "joint ratings + side + first pick": ["joint_diff", "blue_first_pick"]}.items():
        p = walk_forward(games, X, cols)[0].to_numpy()
        rows[name] = scores(y[test], p[test])
        rows[f"{name}, games between teams from different leagues"] = scores(y[test & cross], p[test & cross])
    print(f"\n2026 test ({'with' if use_lanes else 'without'} lane stats), {test.sum()} games, {(test & cross).sum()} cross-league:")
    print(pd.DataFrame(rows).T.round(4).to_string())

    model = Model(idx, lanes, coef)
    model.fit(len(games))
    level, tables = rankings(model)
    print("\nLeague levels 2026 (rating points vs LCK, leagues with 500+ domestic player-games):")
    print(", ".join(f"{k} {v:.0f}" for k, v in level.head(16).items()))
    print("\nTop 10 per role, active players (50+ games, played since 2026-07-01). rating = points above the role's")
    print("2026 LCK average; sd = its posterior uncertainty.")
    for role, x in tables.items():
        print(f"\n{role}:")
        print(x[["name", "home", "tier1", "rating", "sd", "games"]].round(0).to_string())


if __name__ == "__main__":
    main()
