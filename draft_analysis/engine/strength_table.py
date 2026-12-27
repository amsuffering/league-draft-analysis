"""Champion x role strength table for one patch, from a draft-model fit on games before a cut date.

The draft tool needs every champion-role's strength on the patch being drafted, how sure the model is, and
how much pro data is behind it, so search can't exploit a champion-role that won three games on noise.

- Strength: the v1 model's state on the target patch (champions.ChampionStates). If the champion-role has no
  state there, its last earlier state forecast with the Ornstein-Uhlenbeck decay: phi^gap x value, phi =
  exp(-1 / tau) per patch. Never played in that role (or only on later patches): 0, the prior mean.
- Uncertainty (sd): Laplace approximation (curvature of the fit around its best value) restricted to the
  champion chains. Precision = game curvature sum p(1-p) of each state's training games + the chain prior,
  which is tridiagonal per champion-role, so its exact inverse diagonal is cheap. Ignoring the coupling with
  player ratings and other champions makes it ~2% too small (posterior.py check). It separates seen from unseen
  champion-roles only weakly: ~0.07 with thousands of games, 0.12 with none, because strength may drift every
  patch. Forecasting k patches ahead adds variance:
  phi^2k x var + sigma^2 (1 - phi^2k), so it grows toward the prior's sigma^2.
- Coverage: recency-weighted training games in that role, each weighted phi^(2 x patches away), the share of a
  game's information the chain carries to the target patch (half-life ~14 patches at tau = 40).
- Off-role: the fit includes the role-share term (champions.role_share, half-life OFFROLE days), so strength =
  chain + the learned off-role weight for the champion's role share as of the cut. A champion-role the champion
  has (nearly) never played in pro gets the "< 5%" weight (~-0.055) instead of sitting at the average. Its
  weights' own uncertainty (~0.02) isn't added to sd. The model's per-game term uses role shares as of each
  game's day, so for games after the cut the table's off-role part is an approximation.

pairs=True is what the tool uses: PAIRS says from which tables. "stats" are the pairs learned from SoloQ's final stats (soloq_stats.py);
DRAFT_PAIRS=themes in the environment goes back to the older ones, learned from results. With "stats", a strength is also the
average of the fit's own and what how_won.py says from how the champion's games were won, plus what the champion's latest shift in SoloQ's
top lobbies is worth (soloq_shift.py). Its sd stays the fit's own, so it's a bit too large.

Fits (draft strengths, side, training-game probabilities) are saved to
data/strength/<data version>/fit_<cut>.npz, tables to table_<cut>_<patch>.parquet next to them. A fit takes ~15 s including setup.

Usage:
    python -m draft_analysis.engine.strength_table [--cut 2026-06-01] [--patch 16.10]
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy.linalg import solve_banded

from draft_analysis.model import soloq_shift
from draft_analysis.model.champions import NEW_CHAMPION, ROLE_SHARE_BINS, ChampionStates, patch_key, patch_order, role_picks_at
from draft_analysis.model.how_won import strength_at
from draft_analysis.data.ingest import ROLES
from draft_analysis.paths import PROCESSED_DIR, versioned

STRENGTH_DIR = versioned("strength")
SIGMA, REVERT = 0.12, 40.0  # draft model v1: best of sigma 0.08-0.25 x revert 5-1000 on 2024-25, flat near the top
OFFROLE = 90.0  # role-share half-life in days (90 and 365 tied in tuning)
PAIRS = os.environ.get("DRAFT_PAIRS", "stats")  # "themes" is the older version. "stats" beats it on 2024-25 and on 2026 (design_notes.md)
SUFFIX = {False: "", "themes": "_themes_margins", "stats": "_stats"}


def suffix(pairs):
    return SUFFIX[PAIRS if pairs is True else pairs]


def fit_path(cut, pairs=False):
    return STRENGTH_DIR / f"fit_{cut or 'all'}{suffix(pairs)}.npz"


def fit(cuts, pairs=False):
    """Fit the v1 draft model on games before each cut (None = all games), warm-starting each from the last.
    Saves each fit, with the model's own predict_draft and off-role part for every game (for the scorer
    consistency check). pairs: with the SoloQ lane counters and duos (soloq_pairs.py) and the themes (soloq_themes.py, every
    game valued with the cut's table), whose learned weights are saved too. They're fitted together with the strengths, so a
    champion that pros mostly pick into good spots doesn't get those in its rating as well. These fits also judge the teams by
    how games were won and how experienced the players are (margins.py, experience.py), so a champion picked by teams that are
    better than their results gets less of the credit. pairs="stats": all pairs from soloq_stats.py instead, with one weight
    for games since there is SoloQ data and one for older games, where champions weren't quite the same yet (they get about 0.7), and
    the champions once more from how games were won. Everything saved is then for the average, half of each, with the cut's shifts on top."""
    from draft_analysis.model.draft_model import around_teams, model_kwargs, setup
    from draft_analysis.model.how_won import HowWon
    from draft_analysis.model.soloq_pairs import FIRST_MONTH
    from draft_analysis.model.soloq_stats import load_tables
    from draft_analysis.model.soloq_themes import load_themes, theme_values
    from draft_analysis.ratings.joint_ratings import Model

    ctx = setup()
    games = ctx[0]
    pairs = PAIRS if pairs is True else pairs
    stats = pairs == "stats"
    kwargs = model_kwargs(ctx, SIGMA, REVERT, offrole=OFFROLE, pairs=int(pairs == "themes"), margins=int(bool(pairs)))
    model = None
    STRENGTH_DIR.mkdir(parents=True, exist_ok=True)
    for cut in sorted(cuts, key=lambda c: c or "9999"):
        n = len(games) if cut is None else int(np.searchsorted(games.date.to_numpy(), np.datetime64(cut)))
        if pairs or model is None:
            last = model
            themes = [(theme_values(games, (load_tables if stats else load_themes)(cut))[:, None], 1.0)] if pairs else []
            if stats:
                themes.append((themes[0][0] * (games.date < FIRST_MONTH).to_numpy()[:, None], 0.3))
            model = Model(*ctx[1:4], **kwargs | {"extra": kwargs["extra"] + themes})
            model.theta = last.theta if last else model.theta
        model.fit(n)
        cs = model.cs
        w = model.theta[model.draft0 + cs.S:-1]  # the role-share bins' weights, then the pairs' and the themes' one (stats: the pairs' one, and what older games add to it)
        w, more = np.split(w, [len(ROLE_SHARE_BINS) + 1])
        pair_w, theme_w = more if pairs else (0.0, 0.0)
        draft_pred, won = model.predict_draft(np.arange(len(games))), {}
        if stats:
            how_won = around_teams(model, HowWon(games, ctx[4]), n, pair_columns=2)
            draft_pred = (draft_pred + model.X[:, len(w):] @ more + how_won.predict(slice(None))) / 2 + soloq_shift.SIZE * soloq_shift.shift_values(games, soloq_shift.load_table(cut))
            w, won = w / 2, how_won.state()
        np.savez(fit_path(cut, pairs), pair_w=pair_w, theme_w=theme_w, strength=model.theta[model.draft0:model.draft0 + cs.S], side=model.side, offrole_w=w,
                 p_train=1 / (1 + np.exp(-(model.A[:n] @ model.theta))), n_train=n, draft_pred=draft_pred, offrole_pred=model.X[:, :len(w)] @ w, **won)
        print(f"fit before {cut or 'end'}: {n} games, side {model.side:+.3f}, off-role weights {np.round(w, 3)}" + (f", weight of pairs {pair_w:.2f}, {'older games' if stats else 'themes'} {theme_w:+.2f}" if pairs else ""))


def load_fit(cut, pairs=False):
    path = fit_path(cut, pairs)
    if not path.exists() or "offrole_w" not in np.load(path):
        fit([cut], pairs)
    f = np.load(path)
    return f["strength"], float(f["side"]), f["p_train"], int(f["n_train"]), f["offrole_w"]


def patch_rank(games, patch):
    """Rank of `patch` in the global patch order; a patch not in the data ranks where it would be inserted."""
    keys = [patch_key(p) for p in patch_order(games)]
    k = patch_key(patch)
    return keys.index(k) if k in keys else int(np.searchsorted(np.array(keys, dtype="i,i"), np.array([k], dtype="i,i"))[0])


def offrole_adjustment(games, names, w, end):
    """champions x 5: the learned off-role weight for each champion-role's role share as of `end` (0 for 50%+)."""
    known, picks = role_picks_at(games, OFFROLE, end)
    p = np.zeros((len(names), 5))
    ix = known.get_indexer(names)
    p[ix >= 0] = picks[ix[ix >= 0]]
    total = p.sum(1, keepdims=True)
    share = p / np.maximum(total, 1e-9)
    adj = np.zeros_like(share)
    for k, (lo, hi) in enumerate(zip((0.0,) + ROLE_SHARE_BINS[:-1], ROLE_SHARE_BINS)):
        adj[(share >= lo) & (share < hi)] = w[k]
    adj[(total < NEW_CHAMPION).ravel()] = w[-1]
    return adj


def build_table(games, cs, strength, p_train, n_train, patch, offrole_w, end, won=None):
    """One row per champion (any picked or banned) x role: strength (= chain + offrole), chain, offrole, sd,
    coverage, games (raw training count). won: the fit's strengths from how games were won, averaged into chain."""
    S = cs.S
    target = patch_rank(games, patch)
    states = cs.states
    pr = states.patch.to_numpy()

    # Tridiagonal precision of all chain states: game curvature + Ornstein-Uhlenbeck chain prior.
    W = cs.W[:n_train]
    diag = W.multiply(W).T @ (p_train * (1 - p_train))
    phi = np.exp(-cs.tr_patches / REVERT)
    w = 1 / (SIGMA ** 2 * (1 - phi ** 2))
    np.add.at(diag, cs.tr_to, w)
    np.add.at(diag, cs.tr_from, w * phi ** 2)
    diag[cs.first] += 1 / SIGMA ** 2
    ab = np.zeros((3, S))
    ab[1] = diag
    ab[0, cs.tr_to] = -w * phi
    ab[2, cs.tr_from] = -w * phi

    # Last state at or before the target patch, per champion-role.
    before = states[pr <= target]
    last = before.groupby("champ_role").tail(1)
    s_star = last.index.to_numpy()
    var = np.zeros(len(s_star))
    for a in range(0, len(s_star), 200):  # inverse-diagonal entries via unit right-hand sides
        e = np.zeros((S, min(200, len(s_star) - a)))
        e[s_star[a:a + 200], np.arange(e.shape[1])] = 1
        var[a:a + e.shape[1]] = solve_banded((1, 1), ab, e, check_finite=False)[s_star[a:a + 200], np.arange(e.shape[1])]
    gap = target - pr[s_star]
    decay = np.exp(-gap / REVERT)
    est = pd.DataFrame({"champ_role": last.champ_role.to_numpy(), "strength": decay * strength[s_star],
                        "sd": np.sqrt(decay ** 2 * var + SIGMA ** 2 * (1 - decay ** 2))})

    # Coverage from training games: each slot weighted by how much of its information reaches the target patch.
    slot_state, slot_game = W.T.tocsr().nonzero()
    cnt = pd.DataFrame({"champ_role": states.champ_role.to_numpy()[slot_state],
                        "w": np.exp(-2 * np.abs(target - cs.game_patch[slot_game]) / REVERT)})
    cov = cnt.groupby("champ_role").w.agg(coverage="sum", games="size")

    names = sorted(set(games[[f"{s}_{r}_champion" for s in ("blue", "red") for r in ROLES]].stack())
                   | set(games[[f"{s}_ban{i}" for s in ("blue", "red") for i in range(1, 6)]].stack().dropna()))
    t = pd.DataFrame([(c, r, f"{c}|{r}") for c in names for r in ROLES], columns=["champion", "role", "champ_role"])
    t = t.merge(est, on="champ_role", how="left").merge(cov, left_on="champ_role", right_index=True, how="left")
    t = t.fillna({"strength": 0.0, "sd": SIGMA, "coverage": 0.0, "games": 0}).rename(columns={"strength": "chain"})
    t["games"] = t.games.astype(int)
    if won:
        t["chain"] = (t.chain + strength_at(cs, target, names, won).ravel()) / 2
    adj = offrole_adjustment(games, pd.Index(names), offrole_w, end)
    t["offrole"] = adj[pd.Index(names).get_indexer(t.champion), pd.Index(ROLES).get_indexer(t.role)]
    t["strength"] = t.chain + t.offrole
    return t.drop(columns="champ_role")


def recent_share(games, names, end, days=90):
    """champions x 5: share of the pro games in the `days` before `end` where the champion was picked in that role or
    banned. Shows which strong ratings rest on games from before pros dropped the champion. A ban means pros still rate
    it. Bans name no role, so they're split like the champion's picks, or its older ones if it was never let through."""
    end = pd.Timestamp(end)
    g = games[(games.date < end) & (games.date >= end - pd.Timedelta(days=days))]
    count = lambda g, cols: g[cols].stack().value_counts().reindex(names, fill_value=0).to_numpy(float)
    by_role = lambda g: np.stack([count(g, [f"{s}_{r}_champion" for s in ("blue", "red")]) for r in ROLES], 1)
    bans = count(g, [f"{s}_ban{i}" for s in ("blue", "red") for i in range(1, 6)])
    picks = by_role(g)
    split = np.where(picks.any(1, keepdims=True), picks, by_role(games[games.date < end]))
    split /= np.maximum(split.sum(1, keepdims=True), 1)
    return (picks + bans[:, None] * split) / max(len(g), 1)


_CACHE = {}


def soloq_share(names, cut, days=90, least=200):
    """champions x 5: share of the champion's SoloQ games in the `days` before `cut` played in that role (0 under `least`
    games). Says which roles exist when pros rarely show them: Scorer allows the common ones (SOLOQ_SHARE)."""
    from draft_analysis.model.soloq_pairs import CHAMPS, SOLOQ

    if cut not in _CACHE:
        end = pd.Timestamp(cut or "2100")
        if not cut:
            end = pd.read_parquet(SOLOQ, columns=["date"]).date.max() + pd.Timedelta(days=1)
        s = pd.read_parquet(SOLOQ, columns=CHAMPS, filters=[("date", "<", end), ("date", ">=", end - pd.Timedelta(days=days))])
        _CACHE[cut] = [s[f"blue_{r}_champion"].value_counts().add(s[f"red_{r}_champion"].value_counts(), fill_value=0) for r in ROLES]
    n = np.stack([c.reindex(names, fill_value=0).to_numpy(float) for c in _CACHE[cut]], 1)
    total = n.sum(1, keepdims=True)
    return np.where(total >= least, n / np.maximum(total, 1), 0)


def load_pairs(cut=None, pairs=True):
    """SoloQ pair table (soloq_pairs.py) from SoloQ games before `cut`, times the weight pro games gave it, and the themes
    (soloq_themes.py: kinds "against" and "beside") times theirs. The lane pull from the same file is part of a lane's or
    duo's value. sd: the fit's uncertainty from the pair's number of games
    (each tells p(1 - p) ~ 1/4) and its prior, on the same scale; not known for themes. With the pairs from soloq_stats.py,
    all of it comes from there."""
    from draft_analysis.model import soloq_stats
    from draft_analysis.model.soloq_pairs import FIRST_MONTH, SDS, fit_tables, table_path
    from draft_analysis.model.soloq_themes import load_themes

    if cut and cut < FIRST_MONTH:  # no SoloQ games yet
        return pd.DataFrame({"kind": [], "a": [], "b": [], "value": [], "games": [], "sd": []})
    if suffix(pairs) == SUFFIX["stats"]:
        load_fit(cut, "stats")
        w = float(np.load(fit_path(cut, "stats"))["pair_w"])
        t = soloq_stats.load_tables(cut)
        return t.assign(value=t.value * w, sd=t.sd * w)
    if not table_path(cut).exists():
        fit_tables([cut])
    t = pd.read_parquet(table_path(cut))
    load_fit(cut, "themes")
    w, theme_w = (float(np.load(fit_path(cut, "themes"))[k]) for k in ("pair_w", "theme_w"))
    prior = np.where(t.kind == "duo", SDS["duo"], SDS["lane"])
    t = t.assign(value=t.value * w, sd=w / np.sqrt(t.games / 4 + 1 / prior ** 2))
    themes = load_themes(cut)
    themes["value"] *= theme_w
    t["value"] += t.merge(themes.rename(columns={"value": "pull"}), on=["kind", "a", "b"], how="left").pull
    return pd.concat([t, themes[themes.kind.isin(["against", "beside"])].assign(games=0, sd=0.0)], ignore_index=True)


def load_table(cut=None, patch=None, games=None, pairs=False):
    """Strength table for `patch` (default: the latest patch in the data) from the fit before `cut`, and the
    fit's side term. Cached in data/strength/. pairs: from the fit with the SoloQ pairs, and load_pairs(cut) as a
    third value: Scorer(*load_table(..., pairs=True)). The table then also has each role's SoloQ share (soloq_share)."""
    games = pd.read_parquet(PROCESSED_DIR / "games.parquet") if games is None else games
    patch = patch or patch_order(games)[-1]
    path = STRENGTH_DIR / f"table_{cut or 'all'}_{patch}{suffix(pairs)}.parquet"
    strength, side, p_train, n_train, offrole_w = load_fit(cut, pairs)
    extra = (load_pairs(cut, pairs),) if pairs else ()
    end = cut or games.date.max() + pd.Timedelta(days=1)
    if path.exists():
        t = pd.read_parquet(path)
    else:
        if "cs" not in _CACHE:
            _CACHE["cs"] = ChampionStates(games, reworks=False)
        won = np.load(fit_path(cut, pairs)) if pairs and suffix(pairs) == SUFFIX["stats"] else None
        t = build_table(games, _CACHE["cs"], strength, p_train, n_train, patch, offrole_w, end, won)
        if won is not None:
            shifts = soloq_shift.load_table(cut).set_index(["champion", "role"])["shift"]
            shifts = soloq_shift.SIZE * shifts.reindex(pd.MultiIndex.from_frame(t[["champion", "role"]])).fillna(0).to_numpy()
            t[["chain", "strength"]] += shifts[:, None]
        t.to_parquet(path)
    names = t.champion[::5]
    t = t.assign(recent=recent_share(games, names, end).ravel())
    if pairs:
        t["soloq"] = soloq_share(names, cut).ravel()
    return t, side, *extra


def data_note(cut=None, patch=None, pairs=False):
    """What the numbers rest on, for the CLIs: the fit's last game, and whether `patch` is newer than its data."""
    games = pd.read_parquet(PROCESSED_DIR / "games.parquet", columns=["date", "patch"])
    patch = patch or patch_order(games)[-1]
    trained = games[:load_fit(cut, pairs)[3]]
    newest = patch_order(trained)[-1]
    note = f"Fit on {len(trained):,} pro games through {trained.date.iloc[-1]:%Y-%m-%d}, latest patch {newest}."
    if patch_key(patch) > patch_key(newest):
        note += f" WARNING: no games on {patch} in the fit, so strengths are carried forward from earlier patches."
    return note


def main():
    parser = argparse.ArgumentParser(description="Champion x role strength table for a patch.")
    parser.add_argument("--cut", help="fit on games before this date (default: all games)")
    parser.add_argument("--patch", help="target patch (default: latest in the data)")
    parser.add_argument("--role", choices=ROLES)
    args = parser.parse_args()
    t, side = load_table(args.cut, args.patch)
    print(data_note(args.cut, args.patch))
    print(f"side (blue) {side:+.3f} logits")
    t = t[t.games > 0] if args.role is None else t[(t.games > 0) & (t.role == args.role)]
    print(t.sort_values("strength", ascending=False).head(25).round(3).to_string(index=False))
    print(t.describe().round(3).to_string())


if __name__ == "__main__":
    main()
