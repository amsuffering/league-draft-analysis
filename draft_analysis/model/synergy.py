"""Team synergy of any size (2-5 champions) from learned champion-role embeddings, on top of draft model v1.

Why embeddings: one term per pair already failed (design_notes "Same-team synergy pairs": median 4 pro games per
pair), and almost every 3-5 champion set is unique. Instead each champion-role gets a small learned vector, and
a team's synergy is a learned function of its five vectors, so a rare combination borrows from what its
champions' traits did in other games.

    synergy(team) = g(sum of the 5 vectors) - sum of g(each vector alone),   g = small neural net

Subtracting the single-champion terms makes it pure interaction (a lone champion has none), so champion strength
stays in v1. A tanh net of the sum isn't limited to pairs: it can represent effects of any subset size.

Residual model: v1's walk-forward logit (side + ratings + champion strengths, from fits on earlier games only)
is a fixed offset, and win logit = offset + synergy(blue) - synergy(red). Fit by MAP with one normal prior (sd
tuned) on every weight, vectors and net alike: with a prior on the vectors only, the net's weights scaled small
vectors back up and the fit swung ~1 logit per game in-sample. Weights start at draws from the prior, because
all-zero vectors are a flat point of a pure-interaction model (a tiny vector only has a second-order effect).
Nonconvex, so the seed is fixed. Champion-roles with no training game get a zero vector (no synergy).

Low-rank bilinear variants (overview "Alternatives" 3), no net, same residual setup and prior:
- enemy: counter = sum over blue i, red j of u_i . v_j, minus the same with sides swapped, i.e.
  (sum u_blue) . (sum v_red) - (sum u_red) . (sum v_blue). How a champion-role matches into all 5 enemies,
  with each pair borrowing from its champions' vectors (one term per pair already failed: too few games each).
- pair: same-team sum over i < j of (u_i . v_j + u_j . v_i) / 2, a rank-`dim` symmetric pair matrix.

Usage:
    python -m draft_analysis.model.synergy tune --dim 4 8 --sd 0.05 0.1 0.3   # 2024-25, quarterly refits
    python -m draft_analysis.model.synergy tune --kind enemy --dim 1 2 4 --sd 0.02 0.05 0.1
    python -m draft_analysis.model.synergy test --dim 8 --sd 0.1               # 2026, monthly refits
"""
import argparse
import time

import numpy as np
import pandas as pd
import torch

from draft_analysis.ratings.baseline import TEST_START, WARMUP_END, log_loss
from draft_analysis.model.draft_model import CACHE, cached_walk, model_kwargs, paired_bootstrap, setup, sigmoid
from draft_analysis.data.ingest import ROLES
from draft_analysis.ratings.joint_ratings import walk_forward_diffs

TRAIN_START = "2018-01-01"  # earliest game used for training (v1 offsets start here)
SIGMA, REVERT = 0.12, 40.0
HIDDEN = 32


def offsets(ctx):
    """v1 logit per game from fits on earlier games only: weekly 2018-23 (training), the cached weekly 2024-25
    run (tuning) and daily 2026 run (test). NaN before TRAIN_START."""
    games = ctx[0]
    path = CACHE / f"W_{TRAIN_START}_{WARMUP_END}_s{SIGMA}_r{REVERT}.npz"
    if not path.exists():
        t = time.time()
        np.savez(path, out=walk_forward_diffs(*ctx[1:4], start=TRAIN_START, end=WARMUP_END, freq="W",
                                              **model_kwargs(ctx, SIGMA, REVERT)))
        print(f"  walk-forward {path.stem}: {time.time() - t:.0f}s")
    d = games.date
    z = np.full(len(games), np.nan)
    for out, m in ((np.load(path)["out"], d < WARMUP_END),
                   (cached_walk(ctx, SIGMA, REVERT, 0, "W", end=TEST_START), (d >= WARMUP_END) & (d < TEST_START)),
                   (cached_walk(ctx, SIGMA, REVERT, 0, "D"), d >= TEST_START)):
        m = m.to_numpy()
        z[m] = out[:, m].sum(0)
    return z


def team_ids(games):
    """Champion-role vocabulary and (games x 5) index arrays per side, roles in ROLES order."""
    keys = {s: np.stack([games[f"{s}_{r}_champion"].to_numpy() + "|" + r for r in ROLES], 1) for s in ("blue", "red")}
    vocab, inv = np.unique(np.concatenate([keys["blue"].ravel(), keys["red"].ravel()]), return_inverse=True)
    n = len(games) * 5
    return vocab, inv[:n].reshape(-1, 5), inv[n:].reshape(-1, 5)


class Synergy(torch.nn.Module):
    def __init__(self, n, dim, sd, seed=0):
        super().__init__()
        torch.manual_seed(seed)
        self.emb = torch.nn.Embedding(n, dim)
        self.g = torch.nn.Sequential(torch.nn.Linear(dim, HIDDEN), torch.nn.Tanh(), torch.nn.Linear(HIDDEN, 1))
        for w in self.weights():
            torch.nn.init.normal_(w, std=sd)

    def weights(self):
        """Everything under the prior (biases aren't: they cancel between g of the sum and g of each alone)."""
        return [self.emb.weight, self.g[0].weight, self.g[2].weight]

    def team(self, ids):
        alone = self.g(self.emb.weight).squeeze(-1)  # g of each champion-role alone, once per vocabulary entry
        summed = torch.nn.functional.embedding_bag(ids, self.emb.weight, mode="sum")  # (n, dim)
        return self.g(summed).squeeze(-1) - alone[ids].sum(1)

    def forward(self, blue, red):
        both = self.team(torch.cat([blue, red]))
        return both[:len(blue)] - both[len(blue):]

    def embeddings(self):
        return [self.emb.weight]


class Bilinear(torch.nn.Module):
    """Low-rank pair terms from two champion-role vectors u, v (kind "enemy" or "pair", see module docstring)."""

    def __init__(self, n, dim, sd, kind, seed=0):
        super().__init__()
        torch.manual_seed(seed)
        self.kind = kind
        self.u, self.v = torch.nn.Embedding(n, dim), torch.nn.Embedding(n, dim)
        for w in self.weights():
            torch.nn.init.normal_(w, std=sd)

    def weights(self):
        return [self.u.weight, self.v.weight]

    embeddings = weights

    def forward(self, blue, red):
        bag = lambda ids, e: torch.nn.functional.embedding_bag(ids, e.weight, mode="sum")
        ub, vb, ur, vr = bag(blue, self.u), bag(blue, self.v), bag(red, self.u), bag(red, self.v)
        if self.kind == "enemy":
            return (ub * vr).sum(1) - (ur * vb).sum(1)
        own = lambda ids: (self.u(ids) * self.v(ids)).sum((1, 2))  # i = j terms, removed
        return ((ub * vb).sum(1) - own(blue) - (ur * vr).sum(1) + own(red)) / 2


def fit(model, blue, red, z, y, sd, steps):
    """MAP: summed log loss + a normal prior with sd `sd` on every weight, full-batch Adam."""
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    for _ in range(steps):
        opt.zero_grad()
        logit = z + model(blue, red)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logit, y, reduction="sum")
        loss = loss + 0.5 * sum(w.pow(2).sum() for w in model.weights()) / sd ** 2
        loss.backward()
        opt.step()
    return float(loss.detach())


def walk(ctx, z, dim, sd, start, end, freq, steps=(800, 250), kind="net"):
    """Synergy logit (blue - red) for games in [start, end), each period predicted from a fit on all earlier
    games since TRAIN_START (warm-started from the previous period's fit)."""
    games = ctx[0]
    vocab, blue, red = team_ids(games)
    B, R = torch.as_tensor(blue), torch.as_tensor(red)
    Z, Y = torch.as_tensor(z, dtype=torch.float32), torch.as_tensor(games.blue_win.to_numpy().astype(np.float32))
    dates = games.date
    model = Synergy(len(vocab), dim, sd) if kind == "net" else Bilinear(len(vocab), dim, sd, kind)
    out = np.full(len(games), np.nan)
    cuts = pd.date_range(start, end, freq=freq).append(pd.DatetimeIndex([end])).unique()
    for k, (a, b) in enumerate(zip(cuts[:-1], cuts[1:])):
        tr = np.where(((dates >= TRAIN_START) & (dates < a)).to_numpy())[0]
        te = np.where(((dates >= a) & (dates < b)).to_numpy())[0]
        fit(model, B[tr], R[tr], Z[tr], Y[tr], sd, steps[0] if k == 0 else steps[1])
        with torch.no_grad():
            seen = np.zeros(len(vocab), bool)
            seen[np.r_[blue[tr].ravel(), red[tr].ravel()]] = True
            ws = [e.clone() for e in model.embeddings()]
            for e in model.embeddings():
                e[~torch.as_tensor(seen)] = 0  # no training games: no synergy
            out[te] = model(B[te], R[te]).numpy()
            for e, w in zip(model.embeddings(), ws):
                e.copy_(w)
    return out


def tune(ctx, z, dims, sds, kind="net"):
    games = ctx[0]
    m = ((games.date >= WARMUP_END) & (games.date < TEST_START)).to_numpy()
    y = games.blue_win.to_numpy()[m]
    print(f"v1 offset only (bar): {log_loss(y, sigmoid(z[m])):.4f}")
    for dim in dims:
        for sd in sds:
            t = time.time()
            s = walk(ctx, z, dim, sd, WARMUP_END, TEST_START, "QS", kind=kind)
            print(f"kind={kind} dim={dim} sd={sd}: log loss {log_loss(y, sigmoid(z[m] + s[m])):.4f}, synergy sd {s[m].std():.3f} ({time.time() - t:.0f}s)")


def test(ctx, z, dim, sd, kind="net"):
    games = ctx[0]
    t = (games.date >= TEST_START).to_numpy()
    s = walk(ctx, z, dim, sd, TEST_START, games.date.max().normalize() + pd.Timedelta(days=1), "MS", kind=kind)
    y = games.blue_win.to_numpy()[t]
    p0, p1 = sigmoid(z[t]), sigmoid(z[t] + s[t])
    print(f"2026 ({t.sum()} games), raw log loss: v1 {log_loss(y, p0):.4f}, v1 + synergy {log_loss(y, p1):.4f}; "
          f"synergy sd {s[t].std():.3f}")
    a, b = games.blue_team_id.fillna("").to_numpy()[t], games.red_team_id.fillna("").to_numpy()[t]
    series = games.date.dt.date.astype(str).to_numpy()[t] + np.where(a < b, a + b, b + a)
    mean, ci, p = paired_bootstrap(y, p0, p1, series)
    print(f"paired bootstrap by series, gain {mean:+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}], share <= 0: {p:.3f}")


def main():
    parser = argparse.ArgumentParser(description="Embedding synergy (2-5 champions) on top of draft model v1.")
    parser.add_argument("mode", choices=["tune", "test"])
    parser.add_argument("--kind", choices=["net", "enemy", "pair"], default="net", help="net: embedding synergy; enemy / pair: low-rank bilinear")
    parser.add_argument("--dim", type=int, nargs="+", default=[8], help="embedding size (rank for enemy / pair)")
    parser.add_argument("--sd", type=float, nargs="+", default=[0.1], help="prior sd of embedding entries")
    args = parser.parse_args()
    torch.set_num_threads(8)
    ctx = setup()
    z = offsets(ctx)
    if args.mode == "tune":
        tune(ctx, z, args.dim, args.sd, args.kind)
    else:
        test(ctx, z, args.dim[0], args.sd[0], args.kind)


if __name__ == "__main__":
    main()
