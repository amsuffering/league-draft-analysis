# Prompt: project overview and evaluation

Paste this into a fresh session. Read `CLAUDE.md` and all of `design_notes.md` first, then the module docstrings in `draft_analysis/` (every module explains *why* it exists in its docstring).

---

Write a complete, honest overview of this project as it stands: what has been built, every decision made and why, the alternatives that were tried or that exist, and an evaluation of how good the result is. The reader is the project owner (Arvind). It's their project and they made many of the calls, but they want a single document they can reason from, not a changelog.

## Setup (check first)

- **Read-only task: don't change code or data, and don't commit.** The only new file is the overview itself.
- A SoloQ crawl runs in the background for days (`draft_analysis/soloq.py`, pid in `data/raw/soloq/crawl.pid`). Don't stop or restart it, and never use `pkill -f` or `pgrep -f`. `.venv/bin/python -m draft_analysis.soloq status` is safe.
- `data/` and `.venv/` live only in `/home/arvind/projects/league_draft_analysis/`.
- Numbers come from `design_notes.md`. Don't rerun walk-forward tests or validations to re-derive them (they take minutes each). Only run something if a number you need is missing or the notes contradict each other. Then use cached files (`data/walk_forward/`, `data/strength/`), keep it under ~10 minutes, wrap it in `timeout`, and say in the document that you ran it.
- `git log` shows the order things were built in.

## What to cover

1. **Goal and core decisions.** Player-invariant draft evaluation, "tablebase + search", minimax as the target, fearless lock-outs as bans, learned weights only. For each: what it means in practice, why it was chosen, and what it costs (e.g. what player invariance gives up).
2. **The pipeline, piece by piece**, in build order: data ingest, Elo baseline, league levels, lane-stat ratings, joint ratings, draft model v1, strength tables, scorer, endgame solver, early-draft search, the SoloQ collector. For each:
   - what it does, in plain terms first, then the actual model (equations where they help);
   - the key modelling choices and why (with the evidence, e.g. tuning numbers);
   - what was tried and dropped, and why;
   - its known limits.
3. **A decision register:** one table of every significant decision. Columns: decision, alternatives considered, evidence, who decided (Arvind's explicit calls vs choices from tuning or convention), and whether it's still open. Include the experiments that found nothing:
   - presence;
   - lane and cross-role counters;
   - same-team synergy pairs;
   - embedding synergy;
   - reworks;
   - the off-role term (kept in the solver tables despite no prediction gain: say why);
   - per-role counterpick order and per-champion pick lateness;
   - OpenSkill;
   - Elo variants;
   - recency-weighted tuning.
4. **Alternatives not tried.** For the main design choices, name the realistic alternatives (e.g. a neural draft model instead of additive strengths, a learned incomplete-draft evaluation instead of greedy rollouts, Bayesian sampling instead of MAP + Laplace) and what each would buy or cost here. Only include ones that fit this data size and the project's goals; mark them as your suggestions.
5. **Evaluation.** Be candid; the owner wants to know what's weak.
   - Prediction:
     - every bar in order, with its numbers: side only, Elo, joint ratings, + draft, and what the draft adds on its own;
     - what that size of effect means in practice (~1 point of win probability per pick difference);
     - calibration, the cross-league subset, and bootstrap intervals.
   - The tool:
     - solver exactness checks;
     - search calibration;
     - pros vs solver regret;
     - and the key negative result: regret predicts losses ~6–10× more weakly than the model claims. Give the likely reasons: the optimizer's curse (the best of many noisy estimates is biased upward), missing matchup and synergy terms, and pick-order effects.
   - **What the recommendations are in practice:** a meta tier list plus denial. Show one real example (`search example` output, or the TES vs BLG / TES vs IG Worlds 2026 drafts in the notes).
   - Which results the owner has sanity-checked with League knowledge, and which they haven't. The champion tier list (low ratings of Jhin, Pantheon, Jayce, Corki, Ambessa top) is plausible to them but unconfirmed.
   - Where the model is most likely wrong, and how you'd find out.
6. **Honest overall assessment:** what works well, what's shaky, what's still unproven. Separate "the code does what it claims" (verified: exact solvers, no look-ahead) from "the model is right about League" (much less certain).
7. **What's next**, split by whether it needs SoloQ data. Include the open questions from `design_notes.md`, with your recommended order and why.

## Style

- Plain language first, then the technical version. **Explain each technical term briefly the first time it appears** (log loss, MAP, Laplace approximation, Ornstein–Uhlenbeck, walk-forward, alpha-beta, logits). The owner has one undergraduate ML class and strong League knowledge, so skip explaining the game.
- Numbers with units and context ("0.5914 log loss, lower is better; 0.0055 better than ratings alone, 95% interval [0.0036, 0.0074]"). Don't round away differences that matter, and don't present noise-level differences as results.
- Say who decided what, so the owner can tell their own decisions from inherited defaults.
- Tables for the decision register and the results ladder; prose for reasoning.
- No new claims without a source: cite the design-notes section, module, or command behind each number. If the notes and the code disagree, say so and say which you believe.

## Output

Write it to `overview.md` in the project root, and say how long it is. Then summarize in 5–10 lines the three things you think matter most.
