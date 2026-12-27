# League Draft Analysis

Predict the win probability of a League of Legends **pro draft** (picks/bans), then build a chess-engine-like live draft analyzer that recommends picks and bans. Personal project, built for fun and to work well.

Where things are written down:
- **How it works and why:** module docstrings, with usage and run time. Packages follow the pipeline: `data/`, `ratings/`, `model/`, `engine/` (the tool), `app/` (its web page: `app.server`), `analysis/` (diagnostics). Run modules from the project root as `.venv/bin/python -m draft_analysis.<package>.<module>`.
- **Data rules, results to beat, solver exactness:** `tests/`. Run `timeout 120 .venv/bin/python -m pytest -q tests` after touching ingest, the draft order, the model or the engine.
- **Thresholds:** a comment at the constant: where the number comes from and when to look at it again.
- **What was tried and decided:** [experiments.md](experiments.md). Check it before trying a model change, add a row for each result, and update the verdict when later evidence changes it.

Put new knowledge in the first of these that fits: a test, a comment at the constant, a docstring, then a row in `experiments.md`. This file is only for what none of them can hold.

## Core decisions (don't re-litigate without the user)

- **Draft evaluation is player-invariant.** Draft X vs. draft Y gets the same win probability regardless of who plays it. Team/player strength goes into *training* to absorb "good teams pick X" effects, then gets set equal at evaluation. Player ratings exist to serve this, not as a goal of their own.
- **Architecture = "tablebase + search".** A fast, batched scorer for completed drafts, plus search over incomplete ones, with the endgame (after the phase-2 bans) solved exactly. The target is minimax. Any pick-prediction model is only for pruning and is never team-specific.
- **Fearless draft:** locked-out champions count as extra bans. The single-game scorer doesn't change.
- **All weights are learned.** Human choices are model structure only.

## Status

- **Bar to beat: draft score 0.0115 on January to October 2026** (how much the draft lowers log loss with the team ratings held fixed; `draft_hunt/test2026_result.txt`), for what the tool can search: SoloQ pairs from the final stats (`model/soloq_stats.py`), ratings from how games were won (`model/how_won.py`), SoloQ's latest shifts (`model/soloq_shift.py`). With pros' choices and play styles, for forecasts only (`model/choices.py`), 0.0117. The tool uses the first of these; `DRAFT_PAIRS=themes` goes back to the older term (0.0082). `tests/test_results.py` still holds the older model's log losses. **2026 up to `baseline.TEST_END` is used up:** the next change needs newer games to be tested.
- With real teams, `model/forecast.py` predicts games better still (0.0067 on July to December 2025).
- The tool and `choices.py` need SoloQ's final stats (`data/soloq_stats/`) for exactly the games in `soloq_games.parquet`. After a new pull, extract them on the server and run `soloq_stats build` (`draft_hunt/server/`).
- The draft tool works for every phase: endgame exact (`endgame recommend`), phase-2 bans near-exact, first bans and picks rough (`search recommend`).
- No next modeling step is agreed. Ideas for later: patch-to-patch strength tracking, patch-note priors, series-level fearless planning.

## Modeling rules

- **Always split by time**, and refit monthly or more often in the test period. Tune on 2024–25 only. Test on 2026 (`baseline.in_test`) once, after a gain of at least 0.0005 on 2024–25, and keep the change only if the paired bootstrap by series excludes 0. Fix the pass rule before running. Games from `baseline.TEST_END` on are the next test set: don't evaluate on them until the user decides to.
- Report log loss (primary), accuracy, Brier score and calibration, plus games between teams from different leagues.
- Anything fit on all data leaks into predictions: fine for rankings, not for evaluation unless refit walk-forward.
- Expect small effects. Most drafts land near 50/50, and the value is in ranking picks.
- **Thresholds are provisional.** When one gets in the way, test it on 2024–25 against other values and against no rule, and prefer the simpler option unless the rule guards against something the test can't see. Don't loosen one just to let a result through. The core decisions and the time split aren't thresholds.

## Data and caches

- `data/` is gitignored and rebuildable from the raw CSVs. Oracle's Elixir downloads are often quota-blocked, so the user downloads them in the browser into `data/raw/oracles_elixir/`.
- Prefer the cached fits in `data/walk_forward/` and `data/strength/` over refitting. They're keyed by the data (`paths.versioned`), not the code: delete the affected files after changing the model.

## SoloQ server

The crawler runs only on the Hetzner box `league-crawler` (one API key): `./server.sh` and `./server_status.sh`. `/opt/league` there is a plain copy, updated by `./server.sh push`. The raw match JSON stays on the server (Riot API terms: champion-level aggregates, no redistribution) and has no backup.

## Working with this user

- Understanding the machine learning is one of the project's goals. **Explain each technical term briefly the first time it appears** in a conversation or document, then use it freely. Skip explaining the game. When a result contradicts the user's League knowledge, assume the system is wrong until shown otherwise.
- Commit finished work once the tests pass, without asking. Match the existing code style: small modules, a docstring explaining *why*, no speculative features.
