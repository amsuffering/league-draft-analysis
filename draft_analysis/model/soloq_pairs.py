"""Lane counters and bot-sup duos learned from SoloQ, as one feature for the draft model.

Why SoloQ: pro data has a median of 4 games per pair, so pair terms fit on pro games never helped. The SoloQ
matchup behind a typical game has been played 1,000+ times, and pairs learned there carry over to pro games
(tests/test_results.py has the 2026 gain, design_notes.md the experiments).

SoloQ model: ridge logistic (MAP, one normal prior sd per block) of the result on blue minus red
- champion-role strength plus its deviations per quarter, patch and tier group, so that a pair can't get credit
  for a champion simply being strong (lately, or in that tier);
- one term per lane matchup and one per bot-sup duo: what the pair adds beyond its two champions' strengths.
Pair terms are one value over all patches: matched to the patch or quarter they lose most of what they predict, since
each pair then has too few games. Only the pair terms are used. The draft model learns from pro
games how much they count (one weight, prior sd 1).

As-of: a pro game's value comes from the fit on SoloQ games before the first day of its month, so games before
2025 get 0 (SoloQ data starts 2024-12-07). Tables are saved to data/soloq_pairs/<settings and SoloQ games>/<cut>.parquet:
kind (a role, or "duo"), a, b, value (logits: a's edge over b in the lane, or what a + b add as a duo), games.

Usage:
    python -m draft_analysis.model.soloq_pairs    # fit the missing monthly tables (~3 min and 8 GB for all), print the strongest pairs
"""
from multiprocessing import get_context

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import scipy.sparse as sp
from threadpoolctl import threadpool_limits

from draft_analysis.data.ingest import ROLES
from draft_analysis.paths import DATA_DIR, PROCESSED_DIR

SOLOQ = PROCESSED_DIR / "soloq_games.parquet"
CHAMPS = [f"{s}_{r}_champion" for s in ("blue", "red") for r in ROLES]
SIDE_SD = 5.0
SDS = dict(champ=0.08, quarter=0.015, patch=0.03, tier=0.03, lane=0.08, duo=0.05)  # prior sds in logits, chosen on SoloQ Oct-Dec 2025
FIRST_MONTH = "2025-01-01"


def design(soloq):
    """{block: (games x K matrix, blue minus red; K keys)} and the champion names the keys refer to."""
    cat = pd.CategoricalDtype(sorted(set().union(*(soloq[c].unique() for c in CHAMPS))))
    ids = np.stack([soloq[c].astype(cat).cat.codes.to_numpy(np.int64) for c in CHAMPS], 1)
    teams, C, n = ((ids[:, :5], 1.0), (ids[:, 5:], -1.0)), len(cat.categories), len(soloq)

    def block(cols):  # cols: (key per game, sign) pairs, one matrix entry each
        keys, col = np.unique(np.stack([k for k, _ in cols], 1), return_inverse=True)
        signs = np.stack([np.broadcast_to(s, n) for _, s in cols], 1).astype(float)
        return sp.csr_matrix((signs.ravel(), col.ravel().astype(np.int32), np.arange(0, signs.size + 1, len(cols))), shape=(n, len(keys))), keys

    def strength(group):  # champion-role x group
        return block([((r * C + t[:, r]) * (group.max() + 1) + group, s) for t, s in teams for r in range(5)])

    quarter, patch = (pd.factorize(x)[0].astype(np.int64) for x in (soloq.date.dt.to_period("Q"), soloq.patch))
    lane = [(r * C * C + np.minimum(b, d) * C + np.maximum(b, d), np.sign(d - b)) for r in range(5) for b, d in [(ids[:, r], ids[:, r + 5])]]
    return {"side": (sp.csr_matrix(np.ones((n, 1))), np.zeros(1)), "champ": strength(np.zeros(n, np.int64)), "quarter": strength(quarter),
            "patch": strength(patch), "tier": strength(soloq.grp.to_numpy(np.int64)), "lane": block(lane),
            "duo": block([(t[:, 3] * C + t[:, 4], s) for t, s in teams])}, list(cat.categories)


def fit(X, y, n, sds, theta=None):
    """MAP fit on the first n games: Newton steps, each solved by conjugate gradient. {block: weights}."""
    ks = ["side"] + [k for k in X if sds.get(k)]
    head = lambda m: sp.csr_matrix((m.data[:m.indptr[n]], m.indices[:m.indptr[n]], m.indptr[:n + 1]), shape=(n, m.shape[1]), copy=False)
    A = {k: head(X[k][0]) for k in ks}  # views, so parallel fits share one matrix
    AT = {k: A[k].T for k in ks}
    prec = {k: 1 / (SIDE_SD if k == "side" else sds[k]) ** 2 for k in ks}
    theta = {k: np.zeros(A[k].shape[1]) if theta is None else theta[k].copy() for k in ks}
    diag = {k: 0.25 * np.bincount(A[k].indices, minlength=A[k].shape[1]) + prec[k] for k in ks}
    dot = lambda u, v: sum(u[k] @ v[k] for k in ks)
    for _ in range(10):
        p = 1 / (1 + np.exp(-sum(A[k] @ theta[k] for k in ks)))
        w = p * (1 - p)
        r = {k: AT[k] @ (y[:n] - p) - prec[k] * theta[k] for k in ks}
        u = {k: r[k] / diag[k] for k in ks}
        d, rz = dict(u), dot(r, u)
        gain = rz
        if gain < 1e-3:  # what another step could still gain, in log likelihood over all games
            break
        for _ in range(200):
            Ad = w * sum(A[k] @ d[k] for k in ks)
            Hd = {k: AT[k] @ Ad + prec[k] * d[k] for k in ks}
            a = rz / dot(d, Hd)
            theta = {k: theta[k] + a * d[k] for k in ks}
            r = {k: r[k] - a * Hd[k] for k in ks}
            u = {k: r[k] / diag[k] for k in ks}
            rz, old = dot(r, u), rz
            if rz < 1e-5 * gain:
                break
            d = {k: u[k] + rz / old * d[k] for k in ks}
    return theta


def pair_table(X, names, theta, n):
    """One row per pair seen in the first n games."""
    C, names, out = len(names), np.array(names), []
    for k in ("lane", "duo"):
        m, keys = X[k]
        games = np.bincount(m.indices[:m.indptr[n]], minlength=len(keys))
        kind = np.array(ROLES)[keys // C ** 2] if k == "lane" else "duo"
        out.append(pd.DataFrame({"kind": kind, "a": names[keys // C % C], "b": names[keys % C], "value": theta[k], "games": games})[games > 0])
    return pd.concat(out, ignore_index=True)


def table_path(cut):
    tag = "_".join(f"{k}{v}" for k, v in SDS.items())
    return DATA_DIR / "soloq_pairs" / f"{tag}_n{pq.ParquetFile(SOLOQ).metadata.num_rows}" / f"{cut or 'all'}.parquet"


_POOL = {}


def _fit_chunk(cuts):
    X, names, y, date = (_POOL[k] for k in ("X", "names", "y", "date"))
    theta = None
    with threadpool_limits(1):
        for cut in cuts:
            n = len(y) if cut is None else int(np.searchsorted(date, np.datetime64(cut)))
            theta = fit(X, y, n, SDS, theta)
            pair_table(X, names, theta, n).to_parquet(table_path(cut))


def fit_tables(cuts, procs=8):
    """Fit and save the tables for these cuts (None = all SoloQ games)."""
    soloq = pd.read_parquet(SOLOQ, columns=["date", "patch", "blue_win", "grp"] + CHAMPS)
    X, names = design(soloq)
    _POOL.update(X=X, names=names, y=soloq.blue_win.to_numpy(float), date=soloq.date.to_numpy())
    table_path(None).parent.mkdir(parents=True, exist_ok=True)
    cuts = sorted(cuts, key=lambda c: c or "9999")
    with get_context("fork").Pool(min(procs, len(cuts))) as pool:
        pool.map(_fit_chunk, [cuts[i::procs] for i in range(min(procs, len(cuts)))], chunksize=1)
    _POOL.clear()


def pair_values(games, table):
    """games x 2, blue minus red: summed lane counters, bot-sup duo. Pairs not in the table count 0."""
    value = pd.Series(table.value.to_numpy(), index=table.kind + "|" + table.a + "|" + table.b)
    look = lambda kind, a, b: value.reindex(kind + "|" + a + "|" + b).fillna(0).to_numpy()
    blue, red = ({r: games[f"{s}_{r}_champion"] for r in ROLES} for s in ("blue", "red"))
    lane = sum(look(r, blue[r], red[r]) - look(r, red[r], blue[r]) for r in ROLES)  # stored one way round, so one is 0
    return np.stack([lane, look("duo", blue["bot"], blue["sup"]) - look("duo", red["bot"], red["sup"])], 1)


def soloq_pairs(games):
    """games x 2 (lane counters, bot-sup duo): each game from the SoloQ games before its month."""
    month = games.date.dt.strftime("%Y-%m-01")
    cuts = sorted(set(month[month >= FIRST_MONTH]))
    missing = [c for c in cuts if not table_path(c).exists()]
    if missing:
        fit_tables(missing)
    out = np.zeros((len(games), 2))
    for cut in cuts:
        m = (month == cut).to_numpy()
        out[m] = pair_values(games[m], pd.read_parquet(table_path(cut)))
    return out


def main():
    games = pd.read_parquet(PROCESSED_DIR / "games.parquet")
    x = soloq_pairs(games)
    recent = (games.date >= FIRST_MONTH).to_numpy()
    print(f"{recent.sum()} pro games since {FIRST_MONTH}: sd of the lane part {x[recent, 0].std():.3f}, duo part {x[recent, 1].std():.3f} logits")
    if not table_path(None).exists():
        fit_tables([None])
    t = pd.read_parquet(table_path(None))
    t = t[t.games >= 3000]
    for kind, g in t.groupby("kind"):
        print(f"\n{kind}: strongest pairs with 3,000+ games ({'value = what the duo adds' if kind == 'duo' else 'value = edge of a over b'}, logits, 0.04 ~ 1 win% point)")
        print(g.reindex(g.value.abs().sort_values(ascending=False).index).head(8).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
