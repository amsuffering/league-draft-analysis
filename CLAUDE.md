# League Draft Analysis

Predict the win probability of a League of Legends **pro draft** (picks/bans), then build a chess-engine-like live draft analyzer that recommends picks and bans. Personal project, built for fun and to work well. `design_notes.md` is the living design doc (decisions, results, everything tried and closed). Read the relevant section before changing direction or trying a model change, and update it when a decision or result changes.

## Core decisions (don't re-litigate without the user)

- **Draft evaluation is player-invariant.** Draft X vs. draft Y gets the same win probability regardless of who plays it. Team/player strength goes into *training* to absorb "good teams pick X" effects, then gets set equal at evaluation. Player ratings exist to serve this, not as a goal of their own.
- **Architecture = "tablebase + search".** A fast, batched scorer for completed drafts (roles as input, reports data coverage), plus search over incomplete drafts. The endgame (after phase-2 bans: R4, B4+B5, R5) is small enough to solve exactly. Target concept is minimax; any pick-prediction model is only for pruning and is never team-specific.
- **Fearless draft:** champions locked out by fearless count as extra bans. The single-game scorer doesn't change.
- **All weights are learned.** Human choices are model structure only.

## Status

- **Bar to beat: 2026 walk-forward log loss 0.5903** (draft model v1 + SoloQ pairs, `draft_model test --sigma 0.12 --revert 40 --pairs 1`; v1 alone 0.5914, ratings alone 0.5970). The test window is closed: 2026-01-01 up to `baseline.TEST_END` (2026-10-31, 9,832 games). Report gains with the paired bootstrap.
- Built: data ingest, joint ratings, draft model v1, scorer + exact endgame solver, early-draft search, posterior draws, next-patch check, strength recalibration (`scorer.SCALE`, a stopgap: the top of the tier list delivers only ~half).
- In progress: SoloQ priors (`--soloq`): the per-patch feature shows no signal at 1.2M games (2026-12-09, 2026 test unspent), but smoothing SoloQ over patches gives a suggestive weight (2026-12-22), so try that before waiting for more data. **Lane counters and bot-sup duos learned from SoloQ do carry over to pro games** (`draft_model --pairs 1`, `model/soloq_pairs.py`; +0.0012 [+0.0005, +0.0019] on 2026, tested 2026-12-22). The whole draft tool uses them: endgame exact (`endgame.solve()`), phase-2 bans near-exact, first bans and picks rough (`search.py`). The champion tier list hasn't been checked with the user yet.
- Later: patch-to-patch strength tracking, patch-note priors, series-level fearless planning.

## Layout

Packages follow the pipeline: `data/` (download, ingest, leagues, SoloQ crawl), `ratings/`, `model/`, `engine/` (strength tables, scorer, solvers: the tool), `app/` (its web page: `app.server`), `analysis/` (diagnostics). Run modules from the project root as `.venv/bin/python -m draft_analysis.<package>.<module>`; each module's docstring gives its usage and run time. `data/` is gitignored and rebuildable from the raw CSVs (Oracle's Elixir downloads are often quota-blocked; the user downloads them in the browser). Expensive fits are cached in `data/walk_forward/<version>/` and `data/strength/<version>/`, where version = hash of `games.parquet` (`paths.versioned`): prefer them over refitting. An ingest that changes the data starts a new version, so everything refits. The hash doesn't see code changes: delete the affected files after changing the model.

`timeout 120 .venv/bin/python -m pytest -q tests` checks the draft order and the data rules (patch as string, sorted dates, no banned-and-picked champions, MISSING players, blue-side rate). Run it after touching ingest or the draft order. A project hook blocks Python runs without `timeout` and `pkill -f`/`pgrep -f`.

## SoloQ server

The crawler runs only on the Hetzner box `league-crawler` (SSH alias; `soloq.crawl` refuses to run anywhere else: one API key). Repo copy at `/opt/league` is a plain folder, so push changes with `./server.sh push`; `./server.sh` also does status/stop/start/pull/ingest, and `./server_status.sh` is the one-line health check. The raw match JSON stays on the server (Riot API terms: champion-level aggregates, no redistribution) and has no backup.

## Data gotchas (verified, don't rediscover)

- **First pick is separate from side since 2026** (red had it in ~30% of 2026 games). Rebuild the draft order from `first_pick_side` (`search.ORDER`), never from side.
- **Blue side wins ~53% every year. First pick has ~0 effect** once side is known.
- `season` is the competition season (fall qualifiers count toward the next year). **Use `date` for anything time-based.**
- About 8% of games lack pick order (mostly 2016 and 2023); champions per role are always present.
- **Key players by Oracle's Elixir player id** (128 names are shared by different people). Academy teams have their own team ids.
- League renames live in `leagues.LEAGUE_LINEAGE`. PCS/VCS/LJL became tier 2 under LCP in 2025; LCP changes format again in 2027.

## Modeling rules

- **Always split by time.** Train on the past, test on the future, refit monthly or more often in the test period. Tune hyperparameters on 2024–25 only and leave 2026 untouched as the test set. Games from `TEST_END` on are the next test set: don't evaluate on them until the user decides to.
- Report log loss (primary), accuracy, Brier score and calibration, plus the subset of games between teams from different leagues.
- Anything fit on all data leaks into predictions: fine for rankings, not for evaluation unless refit walk-forward.
- Expect small effects. Most drafts land near 50/50, and the value is in ranking picks.
- **Thresholds and defaults are provisional** (κ, coverage ≥ 5, `SCALE`, the 0.0005 bar). Most were set by judgment, and a rule that fit early on may not fit now. When one gets in the way, test it on 2024–25 against having no rule instead of taking it as given, and log new or changed ones with their reason in `design_notes.md` "Rules and defaults". Don't loosen a rule just to let a result through. The core decisions and the time split aren't covered by this.

## Working with this user

- They have one undergraduate ML class and strong League knowledge. **Explain each technical term briefly the first time it appears** in a conversation or document, then use it freely. Skip explaining the game. When a result contradicts their League knowledge, assume the system is wrong until shown otherwise.
- Commit only when asked. Match the existing code style: small modules, a docstring explaining *why*, no speculative features.
