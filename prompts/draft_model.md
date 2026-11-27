# Prompt: draft model v1

Paste this into a fresh session. Read `CLAUDE.md` and the "Joint ratings" part of `design_notes.md` first.

---

Build **draft model v1**: estimate how much a pro draft (champions per role) changes win probability, on top of team strength, and show it improves walk-forward prediction. This is step 4 in `CLAUDE.md`.

## Setup (check first)

- The ratings code is on branch `joint-ratings`. If `draft_analysis/joint_ratings.py` is missing, run `git merge --ff-only joint-ratings` or work from that branch.
- `data/` and `.venv/` are gitignored and live only in `/home/arvind/projects/league_draft_analysis/`. In a git worktree, symlink `data` to that checkout's `data/` and use that checkout's `.venv/bin/python`.
- Check you can reproduce the bar first: `.venv/bin/python -m draft_analysis.joint_ratings` should print a 2026 log loss of 0.5969 (cross-league 0.5655). It takes ~8 min.

## Where things stand

- **The bar:** 2026 walk-forward log loss 0.5969 (accuracy 67.0%, Brier 0.2063; cross-league 0.5655). That's joint player ratings + lane stats + side + first pick, with a logistic recalibration refit monthly (`baseline.walk_forward`). Elo got 0.6184.
- **`joint_ratings.py`** fits every game at once by MAP (the most likely parameters given the games and the priors):
  - **Win equation:** skill per player per month; team = mean of 5; P(blue) = sigmoid(side + blue − red).
  - **Skill drift:** each player's skill minus their debut league's average is an Ornstein–Uhlenbeck process (a random walk pulled back toward that average).
  - **Lane equation** (gold/XP/CS diff at 15 vs the lane opponent): z = a_role × (Δskill + Δstyle) + (champion lane strength, per champion × role × year) + noise.
  - **Parameter layout:** [skill (P), debut-league averages (L), player style (NP), champion lane strength (NC), side]. Priors are quadratic terms `(M, w)` in `Model.quad` plus a `ridge` vector.
  - **Solver:** Newton steps solved by conjugate gradient (CG), with a tridiagonal preconditioner covering only the skill block.
  - **Walk-forward:** `walk_forward_diffs` refits daily from 2024 in 8 processes, warm-started. `threadpool_limits(1)` is essential: thread oversubscription made it 10x slower.
- **Decisions already made (don't re-litigate):** the lane-stat ratings feed the draft model. Player rankings, if ever shown, are within role and league. Individual player ratings carry about ±160 points of uncertainty from splitting credit between teammates. Team strength is well determined, and team strength is what the draft model uses.

## The plan

1. **Champion × role win strength inside the joint model.** Add the terms to the win equation and fit them jointly with the player ratings, not as a second model on top.
   - Why jointly: past wins depend on past champions, so ratings fit without champion terms absorb champion strength ("good teams pick X" and its reverse, "players who spam strong picks look good"). A joint fit splits each win between players and champions directly.
   - Strength should drift between patches, like player skill drifts between months. Use a random-walk or Ornstein–Uhlenbeck chain per champion-role over patch order, so few games per patch borrow from neighbouring patches. Bigger jumps across patches that changed the champion can wait for patch-note priors.
   - Patch is a string ("13.10" ≠ "13.01"); build a proper patch order.
   - The champion chains aren't in the tridiagonal preconditioner. If CG slows down, give them their own banded block.
2. **Evaluate it like the bar, plus a significance test:**
   - 2026 walk-forward with daily refits, monthly recalibration; report all and cross-league games.
   - Tune only on 2024–25 (weekly refits are fine for tuning).
   - Effects will be small (~0.002–0.01 of log loss). Use a paired bootstrap over 2026 games (resample games, recompute the log-loss difference) to show the gain isn't noise.
3. **Player-invariant check** (success ladder step 3 in `design_notes.md`): the draft-only part, with both teams set to equal strength, should beat "always pick blue" on held-out games.
4. **Sanity-check champion strength against the user's League knowledge:** top and bottom champions per role in recent patches should look like the meta. When a result contradicts the user's knowledge, assume the model is wrong until shown otherwise.
5. **Only after 1–4 work:** a few low-rank pairwise terms, judged the same way. That means lane counters (same-role opponents), duo synergy (bot–sup, jungle–mid), and champion embeddings.

## Things to watch

- **Bans:** the strongest champions get banned, so their win rate when picked is a biased sample. Note it and measure the size of the bias before modelling presence (pick + ban rate).
- **Lane stats:** they already have champion × role × year lane-strength terms. Keep those separate from the win-equation champion terms at first.
- **LPL:** lane stats exist for only ~25% of 2024+ LPL games (LDL none).
- **Data:** ~8% of games lack pick order, but champions per role are always present, so the completed-draft scorer doesn't need pick order. First pick is separate from side since 2026 and has ~0 effect once side is known.
- **Leakage:** anything fit on all data can't be used for scoring. Lane-equation coefficients are regressed on pre-2024 games for this reason.

## Constraints

- Wrap every command in `timeout` and keep it under ~10 minutes. The full ratings run is already ~8 min, so cache walk-forward predictions (npz files in the scratchpad) and use weekly refits while iterating.
- Technical terms are fine, but explain each one briefly the first time it appears. The user knows League deeply and has one ML class.
- Record what you try and the results in `design_notes.md`. Commit only when asked.
