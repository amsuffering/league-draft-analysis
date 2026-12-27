"""The one test of the frozen draft terms on the pro games of January to October 2026. Not run by the hunt: the thread that started it runs it, once.

    timeout 7000 <MAIN>/.venv/bin/python -u draft_hunt/test2026.py dry        # first: the same code on games before 2026 only. Stops with an error unless it gives EXPECTED. About 20 minutes
    timeout 7000 <MAIN>/.venv/bin/python -u draft_hunt/test2026.py run        # about 40 minutes. Refuses unless `dry` went through with exactly this code and data

Everything is as in data/draft_hunt/score.py: the team ratings are those of the current model and held fixed, weekly refits from January 2024
on, each forecast from earlier games only, sizes learned monthly on earlier forecasts. SoloQ pairs and shifts: monthly tables from games before the month.

FROZEN on 2026-12-26 (settings chosen on 2019 to 2025; the version of December 25 had no shifts):
  A  model/choices.py as committed: the average of two looks at the champions (the joint fit's own ratings with sigma 0.12, revert 40, offrole 90, margins 1, and
     how_won.py: from result, gold, towers and kills), each together with every SoloQ pair from the final stats (pairs 2); champions' latest shifts in SoloQ's top
     lobbies (soloq_shift.py); sizes of all three, 14 choice weights and 195 weights for styles and changes (styles.py) learned monthly on all earlier forecasts since
     2018 (SIZE_SD (0.3, 0.2, 1.0), CHOICE_SD 0.015, STYLE_SD 0.004). For forecasts.
  B  the same without choices, styles and changes: what the draft tool can use (DRAFT_PAIRS=stats; its own SCALE and soloq_shift.SIZE stand in for the sizes).

PASS RULE. A is the main claim, B a second one of its own (the two overlap a lot: B passing says nothing new about A). Each passes if
  1. the 95% interval (by series) of its gain in draft score over the current term is above 0, and
  2. its gain on top of "better teams" is above 0, and
  3. nothing speaks clearly against it: the interval of its gain over the current term on split pairs of the same series isn't all below 0, and the
     promised edge isn't above the whole interval of the delivered one for edges of 10 to 20 points.
Points 2 and 3 are weak on their own (few games): they can stop a term, they can't make its case. The last lines printed say whether each passes.
EXPECTED GAIN: about +0.0026 (A) and +0.0020 (B). On 2025, the only year with SoloQ data, it was +0.0033 and +0.0026, on settings that had seen that year
(worth about 0.0005 to 0.0008: about 60 looks at the shifts alone). The interval will be about +-0.0013 wide: a real gain of that size passes about 9 times in 10 (A)
and 4 times in 5 (B).
If the gain is positive but its interval includes 0, that is "not shown", not "wrong".

B is close to what the draft tool uses, not the same: the tool fits one more weight for games from before there was SoloQ data, and has its own SCALE.
The current term and both new ones share the same team ratings, with two small flaws that were there before and touch all three alike: lane stats are scaled by their
spread over all years, and a player's home league is the one of the whole year. Weekly fits use the games that began before Monday: in 2024-25 four of them were
still running when the week's first game began (8 forecasts). Choices do the same per day (32 forecasts). Leaving those out changes no gain by more than 0.00002.

Side effect to know about: the current term includes the newer themes (soloq_themes.py), which haven't been scored on 2026 either. This run shows them too.
"""
import contextlib, hashlib, io, re, sys, time
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT), str(ROOT / "data/draft_hunt"), str(ROOT / "draft_hunt")]
import draft_analysis; assert str(ROOT) in draft_analysis.__file__
from draft_analysis.model import draft_model as dm, forecast as fc
from draft_analysis.model.choices import draft_edges
from draft_analysis.model.styles import player_stats
from draft_analysis.model.soloq_themes import load_themes, theme_values
from draft_analysis.ratings.baseline import TEST_END, TEST_START
from draft_analysis.ratings.joint_ratings import walk_forward_diffs
from draft_analysis.ratings.margins import LEARN, margins as learn_margins, team_stats
from draft_analysis.ratings.stat_ratings import player_games
import score as sc
from series_all import same_series

START = "2024-01-01"
# Draft scores of April 2024 to December 2025, `dry` has to give them. The frozen current.npz has 0.0066 for the current term: it was made with slightly other
# team ratings than today's code gives (sd of the difference 0.12 logits on the teams, 0.025 on the draft). On its teams: A 0.00908, B 0.00832.
EXPECTED = {"current": 0.00643, "A": 0.00904, "B": 0.00829}


def key():
    """Of everything a forecast is made from. Walks are kept in a folder with this name, so none made with other code, tables or games can slip in."""
    files = [*sorted((ROOT / "draft_analysis").rglob("*.py")), Path(__file__), ROOT / "draft_hunt/series_all.py", ROOT / "data/draft_hunt/score.py", ROOT / "data/draft_hunt/current.npz", ROOT / "data/processed/games.parquet",
             *(dm.versioned(n).with_suffix(".parquet") for n in ("team_stats", "player_games", "style_stats")), *sorted((ROOT / "data/soloq_stats").glob("[ps]*_n*/*.parquet")),
             *sorted((ROOT / "data/soloq_themes").rglob("*.parquet")), *sorted((ROOT / "data/soloq_pairs").rglob("*.parquet"))]
    h = hashlib.sha256()
    for f in files: h.update(str(f.relative_to(ROOT)).encode() + f.read_bytes())
    return h.hexdigest()[:12]


def told(f, *args):
    """f's result and what it printed (printed all the same)."""
    out = io.StringIO()
    with contextlib.redirect_stdout(out): r = f(*args)
    print(out.getvalue(), end="", flush=True); return r, out.getvalue()


def verdict(name, text, pairs):
    """The pass rule, read off the printed lines."""
    find = lambda pattern, t: [float(x) for x in re.search(pattern, t).groups()]; n = r"([+-]?[\d.]+)"
    low, = find(rf"\), gain {n[1:-1]} \[{n},", text); better, = find(rf"better teams: gain {n} ", text)
    promised, high = find(rf"edges of 10-20 points: \d+ games, promised {n}, delivered {n[1:-1]} \[{n[1:-1]}, {n}\]", text); pair_high, = find(rf"split pairs, {name}: .*over the first {n[1:-1]} \[{n[1:-1]}, {n}\]", pairs)
    rule = {f"1. interval of the gain above 0 (from {low:+.5f})": low > 0, f"2. better teams above 0 ({better:+.5f})": better > 0,
            f"3. split pairs not clearly worse (interval up to {pair_high:+.4f}), edges of 10 to 20 not clearly overpromised ({promised} promised, delivered up to {high})": pair_high >= 0 and promised <= high}
    print(f"{name}: {'PASSES' if all(rule.values()) else 'does NOT pass'} | " + " | ".join(f"{k}: {'yes' if v else 'no'}" for k, v in rule.items())); return all(rule.values())


def main(mode):
    end = {"run": TEST_END, "dry": TEST_START}[mode]
    games = pd.read_parquet(ROOT / "data/processed/games.parquet"); team_stats(games), player_games(games), player_stats(games)  # make the caches the key looks at
    dm.CACHE = ROOT / f"data/hunt2/test2026/{key()}"; dm.CACHE.mkdir(parents=True, exist_ok=True); done = dm.CACHE / "dry_went_through"; print("walks in", dm.CACHE, flush=True)
    assert mode == "dry" or done.exists(), "run `dry` first"
    ctx = dm.setup(); games = ctx[0]; month = games.date.dt.strftime("%Y-%m-01").to_numpy(); late = sorted(set(month[(month >= "2025-01-01") & (games.date < end)]))

    themes = np.zeros(len(games))
    for m in late: themes[month == m] = theme_values(games[month == m], load_themes(m))
    path = dm.CACHE / f"current_{end}.npz"  # the current draft term, as frozen in current.npz
    if not path.exists():
        t, kw = time.time(), dm.model_kwargs(ctx, .12, 40., offrole=90., pairs=1, margins=1)
        np.savez(path, out=walk_forward_diffs(*ctx[1:4], start=START, end=end, freq="W", **kw | {"extra": kw["extra"] + [(themes[:, None], 1.)]})); print(f"current: {time.time() - t:.0f}s", flush=True)
    current = np.load(path)["out"]
    k = ((games.date >= START) & (games.date < end)).to_numpy() & np.isfinite(current[0]); g = games[k].reset_index(drop=True); y = g.blue_win.to_numpy(float)
    team, old, side = (v[k] for v in current); terms = {"current": old, "A": draft_edges(ctx, end)[k], "B": draft_edges(ctx, end, use_choices=False, use_styles=False)[k]}

    # score.py's inputs for this period: better team forecasts and series, made like the ones in current.npz
    before = np.asarray(dm.cached_walk(ctx, .12, 40., 0, "W", start=LEARN[0], end=START, pairs=1, margins=1)); now = np.asarray(current); whole = np.where(np.isfinite(now), now, before)
    better = fc.forecast(games, whole, learn_margins(games, dm.strength_forecast(ctx)), end)[k] - old
    series = np.array([rows[0] if rows else i for i, rows in enumerate(fc.earlier_in_series(games))])[k]
    if mode == "dry":
        ix = pd.Series(np.arange(len(g)), index=g.game_id).reindex(sc.F["game_id"]).to_numpy(int); m = np.isfinite(sc.F["better"])
        off = {n: float(np.abs(v[ix] - sc.F[n])[m].max().round(4)) for n, v in (("team", team), ("side", side), ("draft", old), ("better", better), ("series", series))}
        print("against current.npz, largest difference:", off); assert off["series"] == 0
    sc.F, sc.games = dict(team=team, side=side, draft=old, better=better, series=series, game_id=g.game_id.to_numpy()), lambda: g
    scored = ((g.date >= (TEST_START if mode == "run" else "2024-04-01")) & (g.date < end)).to_numpy()
    assert g.game_id.is_unique and all(np.isfinite(v[scored]).all() for v in (team, side, better, *terms.values()))
    np.savez(dm.CACHE / f"terms_{end}.npz", game_id=g.game_id.to_numpy(str), **terms)
    print(f"\n{'2026' if mode == 'run' else 'before 2026'}: {scored.sum()} games, {g.date[scored].min():%Y-%m-%d} to {g.date[scored].max():%Y-%m-%d}")
    got, text = {}, {}
    for name, d in terms.items(): print(); (score_, _), text[name] = told(sc.score, d, name, scored); got[name] = score_
    month_, k = g.date.dt.strftime("%Y-%m").to_numpy(), scored & np.isfinite(better); z = dm.rescale_ratings(team, side + old, y, month_)
    for name in "AB":  # the teams' monthly slope learned with the current term, for all: no gain from a better slope
        e = (sc.loss(y, z) - sc.loss(y, z + terms[name] - old))[k]; print("\n{}: gain with the current term's team slopes {:+.5f} [{:+.5f}, {:+.5f}]".format(name, e.mean(), *sc.boot(e, series[k])), end="")
    print("\nsame series with all pairs (series_all.py: score.py's own check misses series played while other games ran)"); _, pairs = told(same_series, terms, scored)
    print("\nPass rule:"); [verdict(name, text[name], pairs) for name in "AB"]
    if mode == "dry":
        assert all(abs(got[n] - EXPECTED[n]) < 0.00005 for n in EXPECTED), (got, EXPECTED)
        done.touch(); print("\ndry went through")


if __name__ == "__main__":
    main(sys.argv[1])
