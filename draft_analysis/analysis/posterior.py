"""Posterior draws of the draft model: strength tables sampled from the full Laplace posterior, not just MAP + sd.

The strength table's sd (strength_table.py) is the Laplace approximation restricted to each champion-role's
own chain: it ignores the coupling with player ratings, side and the other champions. Here the whole model is
sampled at once. The Laplace posterior is N(MAP, H^-1), with H the Hessian of the fit (game curvature
A' diag(p(1-p)) A + every prior and lane-stat term M' diag(w) M + ridge). A draw needs no factorization of H:
  b = A' (sqrt(p(1-p)) e0) + sum M' (sqrt(w) e_M) + sqrt(ridge) e_r,  e ~ N(0, I)  =>  Cov(b) = H,
so H^-1 b ~ N(0, H^-1) exactly ("perturbation" sampling). Each draw is one linear solve, done by the fit's own
preconditioned conjugate gradient (CG: an iterative solver that only needs Hessian-vector products), run on
all draws at once. ~1.5 s per draw over all 182k parameters.

A table draw on a target patch forecasts each champion-role's last state the way strength_table does, adding
the forecast noise sigma^2 (1 - phi^2k) for k patches ahead, plus the off-role weights' own draws.

Draws are saved as deviations from the fit (draws_<cut>.npz, next to the fits); the mean is the cached MAP fit.

Usage:
    python -m draft_analysis.analysis.posterior sample --cuts 2026-01-01 2026-02-01   # ~2 min per cut at 64 draws
    python -m draft_analysis.analysis.posterior check --cut 2026-10-01 --patch 16.20  # draws vs the table's sd
    python -m draft_analysis.analysis.posterior ppc                                   # regret-vs-outcome slope, simulated
"""
import argparse
import time

import numpy as np
import pandas as pd
from scipy.linalg import solve_banded

from draft_analysis.model.champions import ChampionStates, fearless_locks, patch_order
from draft_analysis.engine.endgame import MONTHS, endgame_rows, regrets, without_penalties
from draft_analysis.data.ingest import ROLES
from draft_analysis.paths import PROCESSED_DIR, versioned
from draft_analysis.engine.scorer import KAPPA, Scorer
from draft_analysis.engine.strength_table import OFFROLE, REVERT, SIGMA, STRENGTH_DIR, load_fit, load_table, offrole_adjustment, patch_rank

DRAWS = 64


def draws_path(cut):
    return STRENGTH_DIR / f"draws_{cut}.npz"


def pcg(H, Minv, B, rtol=1e-5, maxiter=2000):
    """Preconditioned conjugate gradient on every column of B at once (one sparse product per iteration for
    all of them, instead of one per column)."""
    X, R = np.zeros_like(B), B.copy()
    Z = Minv(R)
    P, rz, norm = Z.copy(), (R * Z).sum(0), np.linalg.norm(B, axis=0)
    for _ in range(maxiter):
        HP = H(P)
        a = rz / (P * HP).sum(0)
        X += a * P
        R -= a * HP
        if (np.linalg.norm(R, axis=0) / norm).max() < rtol:
            break
        Z = Minv(R)
        rz_new = (R * Z).sum(0)
        P = Z + rz_new / rz * P
        rz = rz_new
    return X


def laplace_draws(model, n_train, k, rng):
    """k draws from N(0, H^-1) at the model's current fit on the first n_train games: (parameters, k)."""
    A, AT, A2T, quad = model._terms(n_train)
    p = 1 / (1 + np.exp(-(A @ model.theta)))
    w = p * (1 - p)
    ab = model.band.copy()
    ab[1] = A2T @ w + sum(M2T @ wq for _, _, M2T, wq, _ in quad) + model.ridge + 1e-9

    def H(V):
        return AT @ (w[:, None] * (A @ V)) + sum(MT @ (wq[:, None] * (M @ V)) for M, MT, _, wq, _ in quad) + model.ridge[:, None] * V

    B = AT @ (np.sqrt(w)[:, None] * rng.standard_normal((len(w), k)))
    for M, MT, _, wq, _ in quad:
        B += MT @ (np.sqrt(wq)[:, None] * rng.standard_normal((M.shape[0], k)))
    B += np.sqrt(model.ridge)[:, None] * rng.standard_normal((len(model.theta), k))
    return pcg(H, lambda R: solve_banded((1, 1), ab, R, check_finite=False), B)


def sample(cuts, k=DRAWS, seed=0):
    """Fit v1 before each cut (warm-started, as strength_table.fit) and save k posterior draws of the draft part."""
    from draft_analysis.model.draft_model import model_kwargs, setup
    from draft_analysis.ratings.joint_ratings import Model

    ctx = setup()
    games = ctx[0]
    model = Model(*ctx[1:4], **model_kwargs(ctx, SIGMA, REVERT, offrole=OFFROLE))
    S, d0 = model.cs.S, model.draft0
    for i, cut in enumerate(sorted(cuts)):
        t = time.time()
        n = int(np.searchsorted(games.date.to_numpy(), np.datetime64(cut)))
        model.fit(n)
        dev = laplace_draws(model, n, k, np.random.default_rng([seed, i]))
        np.savez(draws_path(cut), strength=dev[d0:d0 + S].astype(np.float32), offrole_w=dev[d0 + S:-1], side=dev[-1])
        print(f"{cut}: {k} draws in {time.time() - t:.0f}s (side sd {dev[-1].std():.4f})", flush=True)


def table_draws(games, cs, cut, patch, rng):
    """Strength draws (rows of load_table(cut, patch), k) and side draws (k,): the cached fit + saved deviations,
    forecast to `patch` as in strength_table.build_table, plus forecast noise."""
    t, side = load_table(cut, patch, games)
    strength, _, _, _, w = load_fit(cut)
    d = np.load(draws_path(cut))
    k = d["side"].shape[0]
    target, pr = patch_rank(games, patch), cs.states.patch.to_numpy()
    last = cs.states[pr <= target].groupby("champ_role").tail(1)
    s = last.index.to_numpy()
    decay = np.exp(-(target - pr[s]) / REVERT)[:, None]
    chain = decay * (strength[s, None] + d["strength"][s]) + np.sqrt(SIGMA ** 2 * (1 - decay ** 2)) * rng.standard_normal((len(s), k))
    pos = pd.Index(last.champ_role).get_indexer(t.champion + "|" + t.role)
    out = np.where(pos[:, None] >= 0, chain[pos], SIGMA * rng.standard_normal((len(t), k)))  # never played: the prior
    # Off-role: which bin each champion-role sits in (0 = main role, no term), then that bin's weight per draw.
    names = pd.Index(t.champion.unique())
    assert (t.champion.to_numpy() == np.repeat(names, 5)).all() and (t.role.to_numpy() == np.tile(ROLES, len(names))).all()
    bins = offrole_adjustment(games, names, np.arange(1, len(w) + 1), pd.Timestamp(cut)).astype(int).ravel()
    w_draws = np.vstack([np.zeros(k), w[:, None] + d["offrole_w"]])
    return out + w_draws[bins], side + d["side"]


def check(cut, patch):
    """Draws vs the table: mean vs MAP strength, sd vs the chain-only Laplace sd."""
    games = pd.read_parquet(PROCESSED_DIR / "games.parquet")
    t, _ = load_table(cut, patch, games)
    X, side = table_draws(games, ChampionStates(games, reworks=False), cut, patch, np.random.default_rng(0))
    t = t.assign(mean=X.mean(1), sd_draws=X.std(1, ddof=1))
    k = X.shape[1]
    print(f"{cut} fit, patch {patch}, {k} draws; side {side.mean():+.4f} sd {side.std(ddof=1):.4f}")
    print(f"  |mean - MAP| / (sd / sqrt(k)): median {np.median(np.abs(t['mean'] - t.strength) / (t.sd / np.sqrt(k))):.2f} (≈0.67 if unbiased)")
    for label, sel in (("never played", t.games == 0), ("coverage < 50", (t.games > 0) & (t.coverage < 50)),
                       ("coverage 50-300", (t.coverage >= 50) & (t.coverage < 300)), ("coverage 300+", t.coverage >= 300)):
        r = t[sel]
        print(f"  {label:16s} n={len(r):5d}  table sd {r.sd.median():.4f}  draws sd {r.sd_draws.median():.4f}  "
              f"ratio median {np.median(r.sd_draws / r.sd):.3f}")
    # Coupling: how correlated are the strengths of champion-roles on this patch? (the table treats them as independent)
    top = t[t.coverage >= 300].index.to_numpy()
    C = np.corrcoef(X[top])
    off = C[~np.eye(len(top), dtype=bool)]
    print(f"  correlation between well-covered champion-roles ({len(top)}): mean {off.mean():+.3f}, "
          f"|r| 95th pct {np.percentile(np.abs(off), 95):.3f} (sampling noise alone ~{1.96 / np.sqrt(k):.2f})")


def endgame_regrets(games, kappa=KAPPA):
    """endgame.regrets on every 2026 endgame decision with raw strengths (ppc simulates from the raw model), cached."""
    path = STRENGTH_DIR / f"endgame_regrets_k{kappa}.parquet"
    if not path.exists():
        names = Scorer(load_table(MONTHS[0], patch_order(games)[-1], games)[0], 0).names
        rows = endgame_rows(games, fearless_locks(games), {c: i for i, c in enumerate(names)})
        regrets(games, rows, kappa, scale=(1, 1))[0].to_parquet(path)
    return pd.read_parquet(path)


def slope(x, y, rating=None):
    from sklearn.linear_model import LogisticRegression
    X = x[:, None] if rating is None else np.c_[x, rating]
    return LogisticRegression(C=1e6).fit(X, y).coef_[0][0]


def ppc(kappa=KAPPA):
    """Posterior predictive check of endgame.outcome_check. Its regression of the result on the regret difference
    gives ~3.4 / 4.0 (with ratings), once games with a penalized pick are left out. Here outcomes are simulated from the
    model itself (rating diff + side + the actual draft's strength, each draw of the posterior taken as the
    truth) and the same regression is rerun on the same regrets: the slope the model really predicts, with its
    sampling spread. Also with the draft's true effect scaled by c (c = 0: draft doesn't matter)."""
    games = pd.read_parquet(PROCESSED_DIR / "games.parquet")
    res = without_penalties(endgame_regrets(games, kappa))
    tot = res.pivot_table(index="game", columns="side", values="regret", aggfunc="sum").dropna()
    g = tot.index.to_numpy()
    x = (tot["red"] - tot["blue"]).to_numpy()
    y = games.blue_win.to_numpy()[g].astype(int)
    rating = np.nan_to_num(np.load(versioned("walk_forward") / "D_all_s0.12_r40.0.npz")["out"][0][g])

    # Draft logit of each game's actual final draft (roles as played): MAP and per draw.
    cs = ChampionStates(games, reworks=False)
    month = games.date.dt.strftime("%Y-%m-01").to_numpy()[g]
    patch = games.patch.to_numpy()[g]
    cols = {s: [f"{s}_{r}_champion" for r in ROLES] for s in ("blue", "red")}
    rng = np.random.default_rng(1)
    side_map, draft_map = np.zeros(len(g)), np.zeros(len(g))
    side_draw, draft_draw = np.zeros((len(g), DRAWS)), np.zeros((len(g), DRAWS))
    r5 = np.arange(5)
    for (m, p), i in pd.Series(np.arange(len(g))).groupby([month, patch]):
        i = i.to_numpy()
        t, side = load_table(m, p, games)
        sc = Scorer(t, side, kappa=0, scale=(1, 1))
        X, sides = table_draws(games, cs, m, p, rng)
        X = X.reshape(len(sc.names), 5, -1)
        ids = {s: np.array([sc.ids(c) for c in games[cols[s]].to_numpy()[g[i]]]) for s in cols}
        side_map[i], draft_map[i] = side, sc.score_roles(ids["blue"], ids["red"]) - side
        side_draw[i], draft_draw[i] = sides, X[ids["blue"], r5].sum(1) - X[ids["red"], r5].sum(1)

    def simulate(z):
        s1, s2 = [], []
        for j in range(DRAWS):
            sim = (rng.random(len(g)) < 1 / (1 + np.exp(-(rating + z(j))))).astype(int)
            s1.append(slope(x, sim))
            s2.append(slope(x, sim, rating))
        return " ".join(f"{np.mean(s):5.2f} [{np.percentile(s, 2.5):5.2f}, {np.percentile(s, 97.5):5.2f}]" for s in (s1, s2))

    print(f"{len(g)} games of 2026, regrets with kappa {kappa}. Slope of the result on the regret difference "
          f"(logits per unit of win probability), alone / with rating diff:")
    print(f"  observed                               {slope(x, y):5.2f}                {slope(x, y, rating):5.2f}")
    print("  simulated (truth = rating diff + side + c x draft), mean [2.5%, 97.5%] over 64 simulated seasons:")
    for c in (1.0, 0.5, 0.25, 0.0):
        print(f"  MAP draft x {c:<4}                       {simulate(lambda j: side_map + c * draft_map)}")
    print(f"  each posterior draw is the truth       {simulate(lambda j: side_draw[:, j] + draft_draw[:, j])}")


def main():
    parser = argparse.ArgumentParser(description="Posterior draws of the draft model's strength tables.")
    sub = parser.add_subparsers(dest="mode", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--cuts", nargs="+", required=True)
    s.add_argument("-k", type=int, default=DRAWS)
    c = sub.add_parser("check")
    c.add_argument("--cut", default="2026-10-01")
    c.add_argument("--patch", default="16.20")
    sub.add_parser("ppc")
    args = parser.parse_args()
    if args.mode == "sample":
        sample(args.cuts, args.k)
    elif args.mode == "check":
        check(args.cut, args.patch)
    elif args.mode == "ppc":
        ppc()


if __name__ == "__main__":
    main()
