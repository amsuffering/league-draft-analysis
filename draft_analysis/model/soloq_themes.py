"""Themes: what champions add next to each teammate and against each enemy, beyond lanes and bot-sup duos.

Arvind's idea: a champion stands for themes that follow from its kit (Vayne: good against tanks, weak into dive and
artillery), and grouping champions by who they win with and lose against should find them. Any single pair has too few
games to trust, but champions with the same theme do well and badly against the same others. So:
- take the SoloQ results that soloq_pairs.py's model leaves unexplained, and add them up per pair of champions: once for
  enemies in different lanes ("against"), once for teammates other than bot-sup ("beside"), whatever their roles;
- fit PATTERNS patterns across all pairs. Each champion has some of every pattern, known only roughly, so a weak pattern
  is shrunk instead of dropped, and a champion with few games stays near 0;
- add a small value of the pair's own, for what the patterns miss (pooled).
This predicts later SoloQ games better than separate groups of champions, hand-made kit themes, or every pair on its own.

Lane pull: soloq_pairs shrinks a lane matchup or bot-sup duo with few games towards 0. The themes know better where it should
land, so the tables also hold what to add to it: towards a multiple of the pair's theme value (1.2-1.8 in lanes, 0.3-0.4 for
duos, learned per role), less the more games the pair has. Its gain on 2025 pro games is small and not proof (design_notes.md).

Pro games decide how much it all counts: one weight, fitted together with the champion ratings (strength_table.fit).
learn_weight fits it on top of finished ratings instead, as in the 2026 test.

The first version (soft=True) dropped every pattern that random results could make. It is the one tested on 2026
(tests/test_results.py), and its tables are still made, to compare the two on the games after baseline.TEST_END. The
new one must not be scored on 2026 pro games. Experiments: design_notes.md.

As-of: like soloq_pairs, a month uses SoloQ games before its first day. Tables: data/soloq_themes/pooled_<settings and SoloQ
games>/<cut>.parquet with kind, a, b (each pair once, a before b), value in logits: a's edge over b, or what a and b add
together. Kinds: against, beside, and the lane pull under soloq_pairs' kinds (a role, or "duo"). soft=True: without pooled_, and
only the first two.

Usage:
    python -m draft_analysis.model.soloq_themes    # fit the missing monthly tables (~3 min and 8 GB for all)
"""
import itertools
from multiprocessing import get_context

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from draft_analysis.data.ingest import ROLES
from draft_analysis.model.soloq_pairs import CHAMPS, FIRST_MONTH, SDS, SOLOQ, design, fit, pair_table, pair_values, table_path
from draft_analysis.paths import DATA_DIR, PROCESSED_DIR

ENEMIES = [(i, j) for i in range(5) for j in range(5) if i != j]  # role pairs; the lane itself is in soloq_pairs
MATES = [(i, j) for i, j in itertools.combinations(range(5), 2) if (i, j) != (3, 4)]  # bot-sup is too
PATTERNS = 24  # more than stand out from noise, the fit shrinks the rest
OWN_SD = dict(against=0.015, beside=0.01)  # prior sd of a pair's own value, in logits. Both chosen on SoloQ games (design_notes.md)
MIN_INFO = 200  # soft only: pairs with less (~800 games) get 0: scaling a pattern back to a rare pair multiplies its noise. Judgment


def themes_path(cut, soft=False):
    pairs = table_path(cut)
    return DATA_DIR / "soloq_themes" / (("" if soft else "pooled_") + pairs.parent.name) / pairs.name


def leftovers(ids, res, info, C):
    """Per pair of champions, the summed leftover and its information (its variance if results were random): enemies, then teammates."""
    add = lambda a, b, x: np.bincount(ids[:, a] * C + ids[:, b], x, C * C).reshape(C, C)
    g = sum(add(i, 5 + j, res) for i, j in ENEMIES)
    h = sum(add(i, 5 + j, info) for i, j in ENEMIES)
    q = sum(add(i, j, res) - add(5 + i, 5 + j, res) for i, j in MATES)
    r = sum(add(i, j, info) + add(5 + i, 5 + j, info) for i, j in MATES)
    return (g - g.T, h + h.T), (q + q.T, r + r.T)


def patterns(g, h, edge):
    """Pair values from the patterns stronger than `edge`, each shrunk by the noise it must contain."""
    scale = np.sqrt(h + 1e-9)
    U, s, V = np.linalg.svd(np.where(h > 0, g / scale, 0))
    return np.where(h > MIN_INFO, (U * np.sqrt(np.maximum(s ** 2 - edge ** 2, 0))) @ V / scale, 0)


def soft_tables(ids, res, info, C):
    """(against, beside) of the first version, champions x champions."""
    flip = np.random.default_rng(1).choice([-1, 1], len(res))
    noise = [np.linalg.svd(g / np.sqrt(h + 1e-9), compute_uv=False)[0] for g, h in leftovers(ids, res * flip, info, C)]
    return [patterns(g, h, edge) for (g, h), edge in zip(leftovers(ids, res, info, C), noise)]


def pooled(g, h, kind, steps=1000, rate=0.02):
    """Pair values from the summed leftovers g and information h: value = m A m', with a row of m per champion and A
    antisymmetric (against) or symmetric (beside). Variational fit: every entry of m has a mean and an sd under a standard
    normal prior, and the likelihood counts both, so what the games can't pin down goes to 0. Starts at the strongest patterns."""
    import torch

    sign = -1 if kind == "against" else 1
    C, K = len(g), min(PATTERNS, len(g))
    G, H = (torch.tensor(x / 2, dtype=torch.float32) for x in (g, h))  # halves: every pair is in there twice
    start = G / (H + 400)
    m = torch.linalg.svd(start)[0][:, :K] * C ** 0.5
    A = m.T @ start @ m / C ** 2 / 2
    log_sd = torch.full((C, K), -1.5)
    params = [x.requires_grad_() for x in (m.contiguous(), A, log_sd)]
    m, A, log_sd = params
    opt = torch.optim.Adam(params, lr=rate, betas=(0.9, 0.98))
    schedule = torch.optim.lr_scheduler.OneCycleLR(opt, rate, total_steps=steps, pct_start=0.1)
    for _ in range(steps):
        B, var = A + sign * A.T, (2 * log_sd).exp()
        left = m @ B
        v = left @ m.T
        spread = var @ ((m @ B.T) ** 2).T + left ** 2 @ var.T + var @ B ** 2 @ var.T  # the variance of v
        prior = ((m ** 2 + var - 1) / 2 - log_sd).sum() + (A ** 2).sum() / 2 / 0.3 ** 2
        loss = prior - (G * v - H * (v ** 2 + spread) / 2).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
        schedule.step()
    with torch.no_grad():
        v = (m @ (A + sign * A.T) @ m.T).numpy().astype(float)
    return v + (g - h * v) / (h + 1 / OWN_SD[kind] ** 2)


def lane_pull(pairs, names, against, beside):
    """What to add to each row of a soloq_pairs table: its prior mean becomes size x theme value instead of 0. The size, one per
    kind, is the least-squares fit of the unshrunk pair values on the theme values."""
    out = []
    for kind, t in pairs.groupby("kind"):
        prior = SDS["duo" if kind == "duo" else "lane"] ** 2
        theme = (beside if kind == "duo" else against)[names.get_indexer(t.a), names.get_indexer(t.b)]
        info = 0.245 * t.games.to_numpy()  # p(1 - p) of a typical game
        raw, w = t.value.to_numpy() * (1 + 1 / (info * prior)), 1 / (1 / info + prior)
        size = (w * theme * raw).sum() / (w * theme ** 2).sum()
        out.append(t[["kind", "a", "b"]].assign(value=size * theme / (1 + info * prior)))
    return pd.concat(out, ignore_index=True)


_POOL = {}


def _fit_chunk(cuts):
    import torch

    torch.set_num_threads(2)
    X, names, y, date, ids = (_POOL[k] for k in ("X", "names", "y", "date", "ids"))
    theta, C, index = None, len(names), pd.Index(names)
    i, j = np.triu_indices(C, 1)
    rows = lambda tables: pd.concat([pd.DataFrame({"kind": kind, "a": index[i], "b": index[j], "value": t[i, j]})
                                     for kind, t in zip(("against", "beside"), tables)], ignore_index=True)
    with threadpool_limits(1):
        for cut in cuts:
            n = len(y) if cut is None else int(np.searchsorted(date, np.datetime64(cut)))
            theta = fit(X, y, n, SDS, theta)
            p = 1 / (1 + np.exp(-sum(X[k][0][:n] @ theta[k] for k in theta)))
            res, info = y[:n] - p, p * (1 - p)
            if not themes_path(cut, soft=True).exists():
                rows(soft_tables(ids[:n], res, info, C)).to_parquet(themes_path(cut, soft=True))
            tables = [pooled(g, h, kind) for kind, (g, h) in zip(("against", "beside"), leftovers(ids[:n], res, info, C))]
            pull = lane_pull(pair_table(X, names, theta, n), index, *tables)
            pd.concat([rows(tables), pull], ignore_index=True).to_parquet(themes_path(cut))


def fit_tables(cuts, procs=4):
    """Fit and save the tables for these cuts (None = all SoloQ games)."""
    soloq = pd.read_parquet(SOLOQ, columns=["date", "patch", "blue_win", "grp"] + CHAMPS)
    X, names = design(soloq)
    ids = np.stack([pd.Index(names).get_indexer(soloq[c]) for c in CHAMPS], 1)
    _POOL.update(X=X, names=names, y=soloq.blue_win.to_numpy(float), date=soloq.date.to_numpy(), ids=ids)
    for soft in (False, True):
        themes_path(None, soft).parent.mkdir(parents=True, exist_ok=True)
    cuts = sorted(cuts, key=lambda c: c or "9999")
    with get_context("fork").Pool(min(procs, len(cuts))) as pool:
        pool.map(_fit_chunk, [cuts[i::procs] for i in range(min(procs, len(cuts)))], chunksize=1)
    _POOL.clear()


def load_themes(cut=None):
    """Tables from SoloQ games before `cut` (None = all), without the weight. Empty before the first SoloQ month."""
    if cut and cut < FIRST_MONTH:
        return pd.DataFrame({"kind": [], "a": [], "b": [], "value": []}).astype({"kind": str, "a": str, "b": str})
    if not themes_path(cut).exists():
        fit_tables([cut])
    return pd.read_parquet(themes_path(cut))


def theme_values(games, table):
    """Per pro game, blue minus red: all enemies in different lanes, all teammates but bot-sup, and the lane pull. Unknown champions count 0."""
    names = pd.Index(sorted(set(table.a) | set(table.b)))
    C = len(names)
    m = {k: np.zeros((C + 1, C + 1)) for k in ("against", "beside")}
    for kind, t in table[table.kind.isin(m)].groupby("kind"):
        a, b = names.get_indexer(t.a), names.get_indexer(t.b)
        m[kind][a, b], m[kind][b, a] = t.value, t.value * (-1 if kind == "against" else 1)
    blue, red = (np.stack([names.get_indexer(games[f"{s}_{r}_champion"]) for r in ROLES], 1) for s in ("blue", "red"))  # -1 = the zero row
    return (sum(m["against"][blue[:, i], red[:, j]] for i, j in ENEMIES)
            + sum(m["beside"][blue[:, i], blue[:, j]] - m["beside"][red[:, i], red[:, j]] for i, j in MATES)
            + pair_values(games, table).sum(1))


def learn_weight(x, y, diff, rest):
    """How much pro games say the theme values x count, on top of a prediction made before each game (rating difference,
    draft + side): logistic, prior sd 1 on the weight, the rating difference and side refit next to it."""
    X, prec, b = np.c_[x, diff, np.ones(len(x))], np.array([1.0, 0, 0]), np.zeros(3)
    for _ in range(15):
        p = 1 / (1 + np.exp(-(rest + X @ b)))
        b += np.linalg.solve((X * (p * (1 - p))[:, None]).T @ X + np.diag(prec), X.T @ (y - p) - prec * b)
    return float(b[0])


def main():
    games = pd.read_parquet(PROCESSED_DIR / "games.parquet", columns=["date"])
    months = sorted(set(games.date.dt.strftime("%Y-%m-01")[games.date >= FIRST_MONTH]))
    missing = [c for c in [*months, None] if not themes_path(c).exists()]
    if missing:
        fit_tables(missing)
    t = load_themes()
    for kind, g in t.groupby("kind"):
        print(f"\n{kind}: strongest pairs ({'edge of a over b' if kind == 'against' else 'what a and b add together'}, logits, 0.04 ~ 1 win% point)")
        print(g.reindex(g.value.abs().sort_values(ascending=False).index).head(10).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
