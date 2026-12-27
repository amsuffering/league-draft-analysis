"""Draft model v1: champion x role strength per patch plus presence, fit jointly with the player ratings.

Why jointly: past wins depend on past champions, so ratings fit without champion terms absorb champion strength
("good teams pick X", "players who spam strong picks look good"). Fitting both in one model splits each win
between the players and the champions directly. The champion terms live in joint_ratings.Model (win equation)
and champions.py (one strength per champion-role-patch, chained over patches; pick and ban rates from earlier
days, fearless-aware, with one learned weight each, of either sign: high presence may well mean weak, since
pros don't always draft well).

Usage:
    python -m draft_analysis.model.draft_model tune --sigma 0.1 0.2 --revert 20 80   # 2024-25, weekly refits
    python -m draft_analysis.model.draft_model test --sigma 0.2 --revert 40          # 2026, daily refits
    python -m draft_analysis.model.draft_model champions --sigma 0.2 --revert 40     # strongest/weakest per role now
    python -m draft_analysis.model.draft_model tune --sigma 0.12 --revert 40 --pairs 0 1   # with SoloQ lane counters and duos
    python -m draft_analysis.model.draft_model tune --sigma 0.12 --revert 40 --pairs 1 --margins 0 1   # with how games were won and player experience
    python -m draft_analysis.model.draft_model tune --sigma 0.12 --revert 40 --offrole 90 --pairs 1 2 --margins 1   # all pairs, from SoloQ's final stats
Walk-forward outputs are cached in data/walk_forward/<data version>/ (a full daily run takes ~8+ minutes).
Run time: ~1 min per tuning setting.
"""
import argparse
import itertools
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from draft_analysis.ratings.baseline import TEST_START, WARMUP_END, features, in_test, log_loss, scores, walk_forward
from draft_analysis.model.how_won import HowWon
from draft_analysis.model.champions import SOLOQ_GROUPS, ChampionStates, counterpick_order, matchup_pairs, pick_lateness, presence, role_share, soloq_strength, synergy_pairs
from draft_analysis.data.ingest import ROLES
from draft_analysis.model.soloq_pairs import SOLOQ, soloq_pairs
from draft_analysis.model.soloq_stats import stat_pairs
from draft_analysis.ratings.experience import experience_terms
from draft_analysis.ratings.joint_ratings import Games, Model, lane_coefficients, lane_matchups, walk_forward_diffs
from draft_analysis.ratings.margins import LEARN, champion_styles, margins as learn_margins
from draft_analysis.data.leagues import home_leagues
from draft_analysis.paths import PROCESSED_DIR, versioned

CACHE = versioned("walk_forward")


def setup(soloq=False):
    """soloq: also load the SoloQ games (1+ GB), which only the --soloq features use."""
    games = pd.read_parquet(PROCESSED_DIR / "games.parquet")
    idx = Games(games)
    lanes = lane_matchups(idx)
    coef = lane_coefficients(idx, lanes)
    soloq = pd.read_parquet(SOLOQ) if soloq else None
    return games, idx, lanes, coef, ChampionStates(games, reworks=False), ChampionStates(games), soloq


def presence_features(games, half_life):
    """Blue minus red: summed pick rate and summed ban rate of each team's five champions (champions.presence)."""
    pick, ban = presence(games, half_life)
    return np.stack([pick[:, :5].sum(1) - pick[:, 5:].sum(1), ban[:, :5].sum(1) - ban[:, 5:].sum(1)], 1)


def strength_forecast(ctx):
    """Blue minus red strength (ratings + draft) before each game of margins.LEARN, from monthly refits of draft model v1: what
    the margins learn their mix of stats from (~2 min, cached)."""
    path = CACHE / f"M_{LEARN[0]}_{LEARN[1]}_s0.12_r40.0.npz"
    if not path.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        np.savez(path, out=walk_forward_diffs(*ctx[1:4], start=LEARN[0], end=LEARN[1], freq="M", **model_kwargs(ctx, 0.12, 40.0)))
    return np.load(path)["out"][:2].sum(0)


def team_evidence(ctx):
    """Model arguments for how each game was won (margins.py) and how experienced its players were (experience.py)."""
    games = ctx[0]
    return dict(margins=learn_margins(games, strength_forecast(ctx)), margin_styles=champion_styles(games), team_terms=experience_terms(games))


def model_kwargs(ctx, sigma, revert, half_life=0, lane_sd=0, cross_sd=0, jump=None, soloq=0, syn_sd=0, syn_other_sd=0, offrole=0, order=0, late_sd=0, pairs=0, margins=0):
    """sigma=0: no champion-patch chains. half_life=0: no presence terms (1 = prior sd of their weights).
    lane_sd / cross_sd: prior sd of lane / cross-role matchup pairs, 0 = off.
    syn_sd / syn_other_sd: prior sd of same-team synergy pairs, bot-sup/jng-mid/jng-sup / the other role pairs, 0 = off.
    late_sd: prior sd of the per-champion-role pick-lateness weights (champions.pick_lateness), 0 = off.
    order: 1 = one learned weight per role for which team picked its laner later (champions.counterpick_order).
    offrole: 0 = off; else role-share bins (champions.role_share) with this half-life in days, one learned weight each (prior sd 1).
    jump: None = ignore reworks; else reworks cut chains ("new") or allow a jump of this sd ("changed").
    soloq: 0 = off; else SoloQ strength per tier group (champions.soloq_strength, shrunk with this many pseudo-games),
    one learned weight per group (prior sd 1). The champion-patch chains then hold the pro-specific part.
    pairs: 1 = lane counters + bot-sup duos learned from SoloQ (soloq_pairs.py), one learned weight (prior sd 1).
    2 = every pair of the draft, learned from SoloQ's final stats (soloq_stats.py), one learned weight.
    margins: 1 = also learn team strength from how games were won and how experienced the players are (team_evidence)."""
    games, cs = ctx[0], ctx[4 if jump is None else 5]
    kw = dict(cs=cs, sigma_draft=sigma, draft_revert=revert, draft_jump=jump or 0.0) if sigma else {}
    kw["extra"] = []
    if half_life:
        kw["extra"].append((presence_features(games, half_life), 1.0))
    for sd, cross in ((lane_sd, False), (cross_sd, True)):
        if sd:
            kw["extra"].append((matchup_pairs(games, cross)[0], sd))
    for sd, key in ((syn_sd, True), (syn_other_sd, False)):
        if sd:
            kw["extra"].append((synergy_pairs(games, key)[0], sd))
    if offrole:
        kw["extra"].append((role_share(games, offrole), 1.0))
    if order:
        kw["extra"].append((counterpick_order(games), 1.0))
    if late_sd:
        kw["extra"].append((pick_lateness(games)[0], late_sd))
    if soloq:
        kw["extra"].append((soloq_strength(games, ctx[6], soloq), 1.0))
    if pairs:
        kw["extra"].append((stat_pairs(games)[:, None] if pairs == 2 else soloq_pairs(games).sum(1, keepdims=True), 1.0))
    return kw | team_evidence(ctx) if margins else kw


def around_teams(model, how_won, n, pair_columns=1):
    """Fit the champions once more (how_won.py), around what a joint fit on the first n games says of teams, side and SoloQ pairs (its last draft columns)."""
    return how_won.fit(n, model.predict(np.arange(n)) + model.side + model.X[:n, -pair_columns:] @ model.theta[-1 - pair_columns:-1])


def cached_walk(ctx, sigma, revert, half_life, freq, end=None, lane_sd=0, cross_sd=0, jump=None, soloq=0, syn_sd=0, syn_other_sd=0, offrole=0, order=0, late_sd=0, pairs=0, margins=0, won=0, start=WARMUP_END):
    """(rating diff, draft diff, side) per game from a walk-forward run. won=1 (needs pairs): and the champions' part by how games were won."""
    tag = "".join(f"_{k}{v}" for k, v in (("h", half_life), ("l", lane_sd), ("x", cross_sd), ("y", syn_sd), ("yo", syn_other_sd), ("o", offrole), ("co", order), ("lt", late_sd)) if v) + (f"_rw{jump}" if jump is not None else "")
    tag += f"_sq{soloq}n{len(ctx[6])}" if soloq else ""  # SoloQ data keeps growing: key on its size
    tag += f"_pr{pairs}n{pq.ParquetFile(SOLOQ).metadata.num_rows}" if pairs else ""
    tag += ("_mg1" if margins else "") + ("_hw1" if won else "")
    path = CACHE / f"{freq}_{'' if start == WARMUP_END else start + '_'}{end or 'all'}_s{sigma}_r{revert}{tag}.npz"
    if path.exists():
        return np.load(path)["out"]
    idx, lanes, coef = ctx[1:4]
    t = time.time()
    second = lambda: (lambda how_won: lambda model, n, rows: around_teams(model, how_won, n).predict(rows))(HowWon(ctx[0], ctx[4]))
    out = walk_forward_diffs(idx, lanes, coef, start=start, end=end, freq=freq, after=second if won else None, **model_kwargs(ctx, sigma, revert, half_life, lane_sd, cross_sd, jump, soloq, syn_sd, syn_other_sd, offrole, order, late_sd, pairs, margins))
    print(f"  walk-forward {path.stem}: {time.time() - t:.0f}s")
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(path, out=out)
    return out


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def slopes(X, y, offset):
    """Logistic regression of y on X with a fixed offset, no penalty: coefficients and standard errors."""
    b = np.zeros(X.shape[1])
    for _ in range(20):
        p = sigmoid(offset + X @ b)
        H = (X * (p * (1 - p))[:, None]).T @ X
        b += np.linalg.solve(H, X.T @ (y - p))
    return b, np.sqrt(np.diag(np.linalg.inv(H)))


def rescale_ratings(diff, rest, y, month, warmup=3):
    """Win logits a * diff + rest + c, with a and c learned on earlier months only (nan in the first `warmup` months).

    Why: the raw rating difference is overconfident (best multiplier ~0.78 on 2024-25). Fixing that gains ~0.004, eight
    times what a draft term has to gain, so raw log loss mostly rewards whatever happens to offset it. The test
    recalibrates too. Only the ratings are rescaled: the tool uses the draft part at face value, so a draft part of the
    wrong size should still cost."""
    out, X = np.full(len(y), np.nan), np.c_[diff, np.ones(len(y))]
    for m in np.unique(month)[warmup:]:
        past, now = month < m, month == m
        out[now] = rest[now] + X[now] @ slopes(X[past], y[past], rest[past])[0]
    return out


def tune(ctx, sigmas, reverts, half_lives, lane_sds, cross_sds, jumps, soloqs=(0,), syn_sds=(0,), syn_other_sds=(0,), offroles=(0,), orders=(0,), late_sds=(0,), pairss=(0,), marginss=(0,)):
    """2024-25, weekly refits. Compare settings on the rescaled log loss (rescale_ratings, April 2024 on); raw is
    sigmoid(side + ratings + draft) over all of 2024-25, as in the older notes. Draft slope: how much of the predicted draft edge
    shows up in results, ratings rescaled (1 = the right size, below 1 = overstated)."""
    games = ctx[0]
    m = ((games.date >= WARMUP_END) & (games.date < TEST_START)).to_numpy()
    y, month = games.blue_win.to_numpy()[m].astype(float), games.date.dt.strftime("%Y-%m").to_numpy()[m]
    settings = [(0, 0, 0, 0, 0, None, 0, 0, 0, 0, 0, 0, 0, 0)] + list(itertools.product(sigmas, reverts, half_lives, lane_sds, cross_sds, jumps, soloqs, syn_sds, syn_other_sds, offroles, orders, late_sds, pairss, marginss))
    for sigma, revert, h, l, x, j, q, sy, so, o, co, lt, pr, mg in settings:
        diff, draft, side = np.nan_to_num(cached_walk(ctx, sigma, revert, h, "W", end=TEST_START, lane_sd=l, cross_sd=x, jump=j, soloq=q, syn_sd=sy, syn_other_sd=so, offrole=o, order=co, late_sd=lt, pairs=pr, margins=mg)[:, m])
        z = rescale_ratings(diff, draft + side, y, month)
        scored = np.isfinite(z)
        size = "no draft terms"
        if draft.std() > 0:
            b, se = slopes(np.c_[draft, diff, np.ones(len(y))], y, side)
            size = f"draft slope {b[0]:.2f} ± {se[0]:.2f}, rating slope {b[1]:.2f}, draft sd {draft.std():.3f}"
        print(f"sigma={sigma} revert={revert} half_life={h} lane_sd={l} cross_sd={x} jump={j} soloq={q} syn_sd={sy} syn_other_sd={so} offrole={o} order={co} late_sd={lt} pairs={pr} margins={mg}: "
              f"log loss {log_loss(y[scored], sigmoid(z[scored])):.4f} (raw {log_loss(y, sigmoid(side + diff + draft)):.4f}), {size}")


def paired_bootstrap(y, p_base, p_new, groups, n=2000, seed=0):
    """Resample groups of games with replacement and recompute log loss(base) - log loss(new).
    Grouping by series keeps games of one series (same teams, same day) together."""
    loss = lambda p: -(y * np.log(p) + (1 - y) * np.log(1 - p))
    d = pd.Series(loss(p_base) - loss(p_new)).groupby(groups).agg(["sum", "size"])
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(d), (n, len(d)))
    gains = d["sum"].to_numpy()[pick].sum(1) / d["size"].to_numpy()[pick].sum(1)
    return gains.mean(), np.percentile(gains, [2.5, 97.5]), float(np.mean(gains <= 0))


def test(ctx, sigma, revert, half_life, lane_sd=0, cross_sd=0, ref=None, jump=None, soloq=0, syn_sd=0, syn_other_sd=0, offrole=0, order=0, late_sd=0, pairs=0):
    games = ctx[0]
    base = cached_walk(ctx, *(ref or (0, 0, 0)), "D")
    new = cached_walk(ctx, sigma, revert, half_life, "D", lane_sd=lane_sd, cross_sd=cross_sd, jump=jump, soloq=soloq,
                      syn_sd=syn_sd, syn_other_sd=syn_other_sd, offrole=offrole, order=order, late_sd=late_sd, pairs=pairs)
    X = features(games, {})
    X["base_diff"], X["diff"], X["draft"] = np.nan_to_num(base[0] + base[1]), np.nan_to_num(new[0]), np.nan_to_num(new[1])
    X["both"] = X["diff"] + X["draft"]
    y = games.blue_win.to_numpy()
    t = in_test(games)
    homes = home_leagues(games)
    cross = (homes.blue_home != homes.red_home).to_numpy()
    a, b = games.blue_team_id.fillna("").to_numpy(), games.red_team_id.fillna("").to_numpy()
    series = pd.Series(games.date.dt.date.astype(str).to_numpy() + np.where(a < b, a + b, b + a))  # same teams, same day
    models = {
        "bar: joint ratings (+ draft with --bar) + side + first pick": ["base_diff", "blue_first_pick"],
        "ratings fit with champion terms, draft ignored": ["diff", "blue_first_pick"],
        "ratings + draft (one feature)": ["both", "blue_first_pick"],
        "ratings + draft (separate features)": ["diff", "draft", "blue_first_pick"],
        "draft only (equal teams) + side + first pick": ["draft", "blue_first_pick"],
        "side + first pick": ["blue_first_pick"],
    }
    rows, preds = {}, {}
    for name, cols in models.items():
        p, model = walk_forward(games, X, cols)
        preds[name] = p = p.to_numpy()
        rows[name] = scores(y[t], p[t]) | {"cross_log_loss": log_loss(y[t & cross], p[t & cross])}
        print(f"{name}: last recalibration {dict(zip(cols, np.round(model.coef_[0], 3)))}, intercept {model.intercept_[0]:+.3f}")
    print(f"\n2026 test, sigma={sigma} revert={revert} half_life={half_life} lane_sd={lane_sd} cross_sd={cross_sd} syn_sd={syn_sd} syn_other_sd={syn_other_sd} pairs={pairs}"
          f"{f', bar = sigma/revert/half_life {ref}' if ref else ''}: {t.sum()} games, {(t & cross).sum()} cross-league")
    print(pd.DataFrame(rows).T.round(4).to_string())
    raw = {"raw model sigmoid(side + ratings + draft)": sigmoid(new[2] + new[0] + new[1]),
           "raw bar": sigmoid(base[2] + base[0] + base[1]),
           "raw draft only sigmoid(side + draft)": sigmoid(new[2] + new[1]),
           "raw side only": sigmoid(new[2])}
    print("\nWithout recalibration:", {k: round(log_loss(y[t], v[t]), 4) for k, v in raw.items()})

    print("\nPaired bootstrap over 2026 (gain = bar log loss - new log loss, 95% interval, share of resamples <= 0):")
    bar = preds["bar: joint ratings (+ draft with --bar) + side + first pick"]
    for name, ref, m in [("ratings + draft (one feature)", bar, t), ("ratings + draft (separate features)", bar, t),
                         ("ratings + draft (one feature)", bar, t & cross),
                         ("draft only (equal teams) + side + first pick", preds["side + first pick"], t)]:
        for unit, g in (("games", np.arange(len(y))), ("series", series.to_numpy())):
            mean, ci, p0 = paired_bootstrap(y[m], ref[m], preds[name][m], g[m])
            vs = "side + first pick" if ref is not bar else "bar"
            print(f"  {name} vs {vs}{', cross-league' if m is not t else ''}, by {unit}: "
                  f"{mean:+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}], p={p0:.4f}")


def champion_table(ctx, sigma, revert, half_life, last_patches=8, top=8, jump=None, soloq=0):
    """Fit on all games; per role, the strongest and weakest champions over the last few patches
    (games-weighted average of their per-patch strength), with picks, bans and plain win rate.

    Bans: a champion that's picked in spite of being ban-worthy is picked by teams that chose to leave it open,
    so its win rate when picked is a selected sample. Reported here: ban rate next to strength."""
    games, idx, lanes, coef = ctx[:4]
    cs = ctx[4 if jump is None else 5]
    model = Model(idx, lanes, coef, **model_kwargs(ctx, sigma, revert, half_life, jump=jump, soloq=soloq))
    model.fit(len(games))
    if soloq:
        print("SoloQ weights per tier group:", dict(zip(SOLOQ_GROUPS, np.round(model.theta[-1 - len(SOLOQ_GROUPS):-1], 3))))
    if half_life and not soloq:
        print(f"presence weights (logits per unit of summed rate): pick {model.theta[-3]:+.3f}, ban {model.theta[-2]:+.3f}")
    strength = model.theta[model.draft0:model.draft0 + cs.S]
    pick_rate, ban_rate = presence(games, half_life) if half_life else (np.zeros((len(games), 10)),) * 2
    w_pick, w_ban = model.theta[-3:-1] if half_life else (0.0, 0.0)
    recent = cs.game_patch >= cs.game_patch.max() - last_patches + 1
    g = games[recent]
    rows = []
    for k, (side, r) in enumerate((s, r) for s in ("blue", "red") for r in ROLES):
        win = g.blue_win.to_numpy() if side == "blue" else 1 - g.blue_win.to_numpy()
        rows.append(pd.DataFrame({"champion": g[f"{side}_{r}_champion"].to_numpy(), "role": r, "win": win,
                                  "patch": cs.game_patch[recent], "pick_rate": pick_rate[recent, k],
                                  "presence": w_pick * pick_rate[recent, k] + w_ban * ban_rate[recent, k]}))
    picks = pd.concat(rows)
    col = pd.MultiIndex.from_frame(cs.states).get_indexer(pd.MultiIndex.from_arrays([picks.champion + "|" + picks.role, picks.patch]))
    picks["chain"] = strength[col]
    picks["strength"] = picks.chain + picks.presence  # what the model adds for picking it
    bans = pd.concat([g[f"{s}_ban{i}"] for s in ("blue", "red") for i in range(1, 6)]).value_counts()
    t = picks.groupby(["role", "champion"]).agg(games=("win", "size"), win_rate=("win", "mean"), strength=("strength", "mean"),
                                                chain=("chain", "mean"), presence=("presence", "mean"), pick_rate=("pick_rate", "mean"))
    t["ban_rate"] = t.index.get_level_values("champion").map(bans).fillna(0) / len(g)
    t = t[t.games >= 20]
    first, last = sorted(set(games.patch.dropna()), key=lambda s: tuple(int(x) for x in s.split(".")))[-last_patches::last_patches - 1]
    print(f"Champion strength, patches {first}-{last} ({len(g)} games), champion-roles with 20+ games. "
          f"strength = logit effect on win probability (0.1 ~ 2.5 points of win rate)")
    for r in ROLES:
        x = t.loc[r].sort_values("strength", ascending=False)
        print(f"\n{r}: top")
        print(x.head(top).round(3).to_string())
        print(f"{r}: bottom")
        print(x.tail(top).round(3).to_string())
    print(f"\nAll champion-roles: corr(strength, ban rate) {t.strength.corr(t.ban_rate):.2f}, "
          f"corr(strength, win rate) {t.strength.corr(t.win_rate):.2f}, corr(win rate, ban rate) {t.win_rate.corr(t.ban_rate):.2f}")
    return model


def main():
    parser = argparse.ArgumentParser(description="Draft model v1: tune on 2024-25 or test on 2026.")
    parser.add_argument("mode", choices=["tune", "test", "champions"])
    parser.add_argument("--sigma", type=float, nargs="+", default=[0.2], help="stationary sd of champion-role strength (logits)")
    parser.add_argument("--revert", type=float, nargs="+", default=[40], help="time constant of the champion chain (patches)")
    parser.add_argument("--half-life", type=float, nargs="+", default=[0], help="presence (pick/ban rate) half-life in days, 0 = off")
    parser.add_argument("--lane-sd", type=float, nargs="+", default=[0], help="prior sd of lane matchup pairs (logits), 0 = off")
    parser.add_argument("--cross-sd", type=float, nargs="+", default=[0], help="prior sd of cross-role matchup pairs (logits), 0 = off")
    parser.add_argument("--syn-sd", type=float, nargs="+", default=[0], help="prior sd of bot-sup / jng-mid / jng-sup synergy pairs, 0 = off")
    parser.add_argument("--syn-other-sd", type=float, nargs="+", default=[0], help="prior sd of the other same-team role pairs, 0 = off")
    parser.add_argument("--offrole", type=float, nargs="+", default=[0], help="role-share bins with this half-life in days, 0 = off")
    parser.add_argument("--order", type=int, nargs="+", default=[0], help="1 = learned counterpick-order weight per role")
    parser.add_argument("--late-sd", type=float, nargs="+", default=[0], help="prior sd of per-champion-role pick-lateness weights, 0 = off")
    parser.add_argument("--jump", type=float, nargs="+", default=[None], help="use reworks; prior sd of the strength jump at gameplay updates")
    parser.add_argument("--soloq", type=float, nargs="+", default=[0], help="SoloQ strength features, shrunk with this many pseudo-games, 0 = off")
    parser.add_argument("--pairs", type=int, nargs="+", default=[0], help="learned from SoloQ: 1 = lane counters and bot-sup duos, 2 = all pairs, from the final stats")
    parser.add_argument("--margins", type=int, nargs="+", default=[0], help="tune: 1 = also learn team strength from how games were won and player experience")
    parser.add_argument("--bar", type=float, nargs=3, help="test: compare against this sigma, revert, half_life instead of ratings only")
    args = parser.parse_args()
    ctx = setup(soloq=any(args.soloq))
    if args.mode == "tune":
        tune(ctx, args.sigma, args.revert, args.half_life, args.lane_sd, args.cross_sd, args.jump, args.soloq, args.syn_sd, args.syn_other_sd, args.offrole, args.order, args.late_sd, args.pairs, args.margins)
    elif args.mode == "test":
        test(ctx, args.sigma[0], args.revert[0], args.half_life[0], args.lane_sd[0], args.cross_sd[0], args.bar, args.jump[0], args.soloq[0], args.syn_sd[0], args.syn_other_sd[0], args.offrole[0], args.order[0], args.late_sd[0], args.pairs[0])
    else:
        champion_table(ctx, args.sigma[0], args.revert[0], args.half_life[0], jump=args.jump[0], soloq=args.soloq[0])


if __name__ == "__main__":
    main()
