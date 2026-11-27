# Prompt: draft scorer + endgame solver

Paste this into a fresh session. Read `CLAUDE.md` first, then these parts of `design_notes.md`: "Core decisions", "Draft model v1", "Completed-draft scorer requirements".

---

Build the first piece of the draft tool. That's a **fast, batched scorer for completed drafts** built on the fitted draft model, plus an **exact minimax solver for the last pick phase**. It recommends picks for a live draft. This is step 5 in the build order ("tablebase + search"). Search over earlier phases comes later.

## Setup (check first)

- **A SoloQ crawl runs in the background for days** (`draft_analysis/soloq.py`, pid in `data/raw/soloq/crawl.pid`). Don't stop or restart it, don't edit `soloq.py` / `soloq_ingest.py`, and never use `pkill -f` or `pgrep -f` patterns. `python -m draft_analysis.soloq status` is safe to run.
- `data/` and `.venv/` are gitignored and live only in `/home/arvind/projects/league_draft_analysis/`. In a git worktree, symlink `data` to that checkout's `data/` and use that checkout's `.venv/bin/python`.
- The draft model is `draft_model.py` + `champions.py` + `joint_ratings.Model`. Use v1 settings: `--sigma 0.12 --revert 40`, no presence or matchup terms. A `--soloq` option exists, but SoloQ data is still being collected, so build on v1. Keep the scorer generic, so SoloQ features and pairwise terms plug in later without code changes to the solver.

## What the model gives you

- **Win equation:** logit P(blue wins) = side + (blue team rating − red team rating) + Σ over roles of strength[champion, role, patch], blue minus red.
- **Champion strength:** one value per champion-role per patch, an Ornstein–Uhlenbeck chain over patch order (`champions.ChampionStates`: `states`, `tr_from/tr_to`, `tr_patches`). Parameters sit at `model.theta[model.draft0 : model.draft0 + cs.S]`.
- **Player-invariant (core decision):** recommendations set both teams to equal strength, so only side + draft count. Keep the side term in. Reported probabilities are draft + side only.
- **Effects are small** (draft sd ~0.1–0.2 logits). Most drafts land near 50/50. The value is in ranking picks.

## The plan

1. **Strength table for a target patch.** Fit on all games before a cut date. For each champion-role:
   - Played on the target patch: use that state.
   - Not played on it: forecast from its last state with the OU decay (phi^gap × value, with variance growing toward sigma²).
   - Never played in pro in that role: 0, with the prior's uncertainty.
   - Also give an uncertainty per champion-role: the diagonal of the inverse Hessian, or a cheap approximation (e.g. 1 / (curvature from its games + chain prior)). Document which you chose.
   - Data coverage = pro games behind the estimate (recent, recency-weighted). The search must not exploit barely-seen champion-roles. Expose a penalty or a lower confidence bound and make it a parameter.
2. **Batched scorer:** arrays of completed drafts (5 champion-roles per side) → win probability, vectorized with numpy, aiming at millions per second. Role assignment:
   - Input with roles: score directly.
   - Input without roles: each team takes its best assignment over the 120 permutations, using only champion-roles with enough data, or that have been played at all.
3. **Endgame solver.** The draft order relative to first-pick team F and other team S: bans F S F S F S, picks F S S F F S, bans S F S F, picks S F F S (rebuild from `first_pick_side`, not side). So after phase-2 bans the endgame is **S's 4th pick, then F's 4th + 5th, then S's 5th**.
   - Solve by exact minimax: S maximizes, F minimizes, then S maximizes. Unavailable champions are those picked, those banned, and fearless lock-outs (`champions.fearless_locks`, counted as extra bans).
   - **Roles constrain choices:** each team must end with one champion per role. Flex picks are allowed: a pick commits a champion, and its role is decided at the end by the team's best assignment.
   - With purely additive champion terms the problem nearly separates (each team takes its best champions for its open roles; the teams interact only through the shared pool). Use that as a correctness check and a fast path. Keep the general minimax, because pairwise terms will break separability later.
   - Output: the top-k moves at the current decision, each with the value under best play, the drop to the next-best move, and the coverage of the champions involved.
4. **CLI for a live draft:** state in (side, first-pick side, patch, bans so far, picks so far in order, fearless locks) → recommendations for whoever is on the clock. If the draft is before the endgame, say so and only score; don't search yet.
5. **Validation (no leakage):** fit on games before a cut, then evaluate on 2026 pro drafts after it.
   - Consistency: the scorer reproduces `Model.predict_draft` for real games, to float precision.
   - Regret: how often the pros' actual endgame picks are in the solver's top 1 / top 5, and the average win-probability loss of the actual picks vs the solver's best.
   - Do the regrets correlate with outcomes? Do teams that deviated more from the solver lose more? That's a weak but honest check, with a bootstrap.
   - **Show the user some example drafts.** They have strong League knowledge and think pros don't always draft well. Recommendations that look absurd mean the model is wrong until shown otherwise (e.g. low-data champion-roles winning on noise).

## Constraints

- Wrap every command in `timeout` and keep it under ~10 minutes. Reuse cached fits; don't refit the whole model per query. Save the fitted strength table to `data/` and load it.
- Technical terms are fine; explain each briefly the first time it appears.
- Small modules with a docstring explaining *why*, no speculative features. Record decisions and results in `design_notes.md`. Update `CLAUDE.md` (status, layout table) when done.
- Commit only when asked, with **no Co-Authored-By or other Claude attribution lines**.
