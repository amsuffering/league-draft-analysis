"""Themes: what champions add next to each teammate and against each enemy, beyond lanes and bot-sup duos.

Arvind's idea: a champion stands for themes that follow from its kit (Vayne: good against tanks, weak into dive and
artillery), and grouping champions by who they win with and lose against should find them. Any single pair has too few
games to trust, but champions with the same theme do well and badly against the same others. So:
- take the SoloQ results that soloq_pairs.py's model leaves unexplained, and add them up per pair of champions: once for
  enemies in different lanes ("against"), once for teammates other than bot-sup ("beside"), whatever their roles;
- keep only the patterns across all pairs that are stronger than random results can make (singular value decomposition,
  cut at the strongest pattern left after flipping each game's leftover at random). Each champion has some of every pattern.
This predicts later SoloQ games better than separate groups of champions, hand-made kit themes, or every pair on its own.

Pro games decide how much it counts: one weight on top of the current model (learn_weight), ~1 in 2026, so pro games show
the full SoloQ size. 2026 result: tests/test_results.py. Experiments: design_notes.md.

As-of: like soloq_pairs, a month uses SoloQ games before its first day. Few patterns stand out from little data (2 by
April 2025, 14 by October 2026). Tables: data/soloq_themes/<settings and SoloQ games>/<cut>.parquet with kind, a, b (each
pair once, a before b), value in logits: a's edge over b, or what a and b add together.

Usage:
    python -m draft_analysis.model.soloq_themes    # fit the missing monthly tables (~5 min and 8 GB for all)
"""
import itertools
from multiprocessing import get_context

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from draft_analysis.data.ingest import ROLES
from draft_analysis.model.soloq_pairs import CHAMPS, FIRST_MONTH, SDS, SOLOQ, design, fit, table_path
from draft_analysis.paths import DATA_DIR, PROCESSED_DIR

ENEMIES = [(i, j) for i in range(5) for j in range(5) if i != j]  # role pairs; the lane itself is in soloq_pairs
MATES = [(i, j) for i, j in itertools.combinations(range(5), 2) if (i, j) != (3, 4)]  # bot-sup is too
MIN_INFO = 200  # pairs with less (~800 games) get 0: scaling a pattern back to a rare pair multiplies its noise. Judgment


def themes_path(cut):
    pairs = table_path(cut)
    return DATA_DIR / "soloq_themes" / pairs.parent.name / pairs.name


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


def theme_tables(ids, y, z, C):
    """(against, beside), champions x champions, from game results y and the logits z of the model without themes."""
    p = 1 / (1 + np.exp(-z))
    res, info = y - p, p * (1 - p)
    flip = np.random.default_rng(1).choice([-1, 1], len(y))
    noise = [np.linalg.svd(g / np.sqrt(h + 1e-9), compute_uv=False)[0] for g, h in leftovers(ids, res * flip, info, C)]
    return [patterns(g, h, edge) for (g, h), edge in zip(leftovers(ids, res, info, C), noise)]


_POOL = {}


def _fit_chunk(cuts):
    X, names, y, date, ids = (_POOL[k] for k in ("X", "names", "y", "date", "ids"))
    theta, C = None, len(names)
    i, j = np.triu_indices(C, 1)
    with threadpool_limits(1):
        for cut in cuts:
            n = len(y) if cut is None else int(np.searchsorted(date, np.datetime64(cut)))
            theta = fit(X, y, n, SDS, theta)
            z = sum(X[k][0][:n] @ theta[k] for k in theta)
            tables = theme_tables(ids[:n], y[:n], z, C)
            pd.concat([pd.DataFrame({"kind": kind, "a": np.array(names)[i], "b": np.array(names)[j], "value": t[i, j]})
                       for kind, t in zip(("against", "beside"), tables)], ignore_index=True).to_parquet(themes_path(cut))


def fit_tables(cuts, procs=4):
    """Fit and save the tables for these cuts (None = all SoloQ games)."""
    soloq = pd.read_parquet(SOLOQ, columns=["date", "patch", "blue_win", "grp"] + CHAMPS)
    X, names = design(soloq)
    ids = np.stack([pd.Index(names).get_indexer(soloq[c]) for c in CHAMPS], 1)
    _POOL.update(X=X, names=names, y=soloq.blue_win.to_numpy(float), date=soloq.date.to_numpy(), ids=ids)
    themes_path(None).parent.mkdir(parents=True, exist_ok=True)
    cuts = sorted(cuts, key=lambda c: c or "9999")
    with get_context("fork").Pool(min(procs, len(cuts))) as pool:
        pool.map(_fit_chunk, [cuts[i::procs] for i in range(min(procs, len(cuts)))], chunksize=1)
    _POOL.clear()


def load_themes(cut=None):
    """Tables from SoloQ games before `cut` (None = all), without the weight. Empty before the first SoloQ month."""
    if cut and cut < FIRST_MONTH:
        return pd.DataFrame({"kind": [], "a": [], "b": [], "value": []})
    if not themes_path(cut).exists():
        fit_tables([cut])
    return pd.read_parquet(themes_path(cut))


def theme_values(games, table):
    """Per pro game, blue minus red: all enemies in different lanes plus all teammates but bot-sup. Unknown champions count 0."""
    names = pd.Index(sorted(set(table.a) | set(table.b)))
    C = len(names)
    m = {k: np.zeros((C + 1, C + 1)) for k in ("against", "beside")}
    for kind, t in table.groupby("kind"):
        a, b = names.get_indexer(t.a), names.get_indexer(t.b)
        m[kind][a, b], m[kind][b, a] = t.value, t.value * (-1 if kind == "against" else 1)
    blue, red = (np.stack([names.get_indexer(games[f"{s}_{r}_champion"]) for r in ROLES], 1) for s in ("blue", "red"))  # -1 = the zero row
    return (sum(m["against"][blue[:, i], red[:, j]] for i, j in ENEMIES)
            + sum(m["beside"][blue[:, i], blue[:, j]] - m["beside"][red[:, i], red[:, j]] for i, j in MATES))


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
