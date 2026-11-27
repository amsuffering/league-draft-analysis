# Prompt: cross-league player ratings

**Status: done (2026-11-26).** Result: `draft_analysis/joint_ratings.py`, written up under "Joint ratings" in `design_notes.md`. Kept for the record.

Paste this into a fresh session. Read `CLAUDE.md` and the "Global player ratings" / "Lane-stat ratings" parts of `design_notes.md` first.

---

I need **player ratings that are comparable across leagues/regions**, so that a player's rating means the same thing in LCK, LEC, LFL or LCKC. So far every approach either ranks tier-2 players absurdly high or ranks known top players absurdly low. Help me find what actually works. Be skeptical, test against the sanity checks below, and tell me if the data can't support it.

## Why this matters for the project

The project is a **draft win-probability model** (see CLAUDE.md). Draft evaluation must be **player-invariant**: the same draft gets the same win probability regardless of who plays it. Historical win rates are **confounded** by who played the champions. (A confounder is a hidden factor that affects both what you look at and the outcome, here team strength.) If T1 plays Azir a lot and wins, Azir looks strong partly because T1 is strong. So the draft model is trained with a **team-strength term (from player ratings) that absorbs "this team was better anyway"**, and champion effects are measured on top of it. At evaluation, the teams are set equal.

**If the ratings are wrong, the confounding leaks into the champion estimates.** Within one league, plain **Elo** is fine. (Elo is a rating system where every player has a number that goes up on wins and down on losses, by more when the result was an upset.) The problem is **games between leagues** — Worlds, MSI, First Stand, EWC, EMEA Masters, Asia Masters and similar — where raw Elo from separate leagues isn't comparable. Those games are where champion strength is compared across regional metas, and they're the games the final tool will most often be used on.

## Current state (don't redo this)

- Data: `data/processed/games.parquet` (100,298 games, 2016–2026, one row per game with players per role) and `data/processed/player_games.parquet` (lane stats per player-game: gold/XP/CS diff at 15 vs the lane opponent). Rebuild with `.venv/bin/python -m draft_analysis.ingest`. The stats cache is built by `stat_ratings.py` on first run.
- Prediction baseline (`draft_analysis/baseline.py`): player Elo with K=48 (K = the most points one game can move a rating), plus blue side and first pick.
  - The model is a **logistic regression**, which turns a weighted sum of inputs into a win probability.
  - It's evaluated **walk-forward**: refit at the start of each month on all earlier games, then predict that month.
  - It's tested on all 9,828 games of 2026. **Log loss 0.6184** (the average penalty for the predicted probabilities: lower is better, 0.693 is a coin flip, and confident wrong answers are punished hardest). **Accuracy 64.9%.** On the 1,051 games between teams from different leagues: log loss 0.6131.
- Home league of a team = the league it played most that calendar year (`leagues.home_leagues`). Renamed leagues are merged (`leagues.LEAGUE_LINEAGE`). Tier 1 = played at Worlds/MSI/First Stand.

### Approaches tried and what happened

| approach | where | result |
|---|---|---|
| Plain player Elo, team = mean of 5, identical updates for teammates | `ratings.run_elo` | Best predictor so far. Without league adjustment, ERL stars rated like Worlds finalists. |
| Elo + global rating = (rating − league average that year) + league level, with levels fit from cross-league games plus transfer gaps | `levels.py` | Sensible league order (LCK 0, LPL −115, LEC −156, LCS −235, LCKC −281, LFL −283, LCP −343). Top 10: Faker, Cuzz, ShowMaker, Chovy, Knight, Tarzan, Inspired, Hope, **Thayger (LFL) #9**, JackeyLove. **Fails the tier-2 rule.** |
| Transfer study: league-relative rating change of movers over 30 games, minus what similar stayers saw (that subtracts **regression to the mean**: players rated far above average tend to drift back down anyway); median per league pair | `transfers.py` | Promotions and demotions agree (LCKC↔LCK ≈ 265, LDL↔LPL ≈ 200, LFL↔LEC ≈ 155, NACL↔LCS ≈ 275). Using both directions cancels most of the **selection bias**, i.e. movers not being typical players: teams promote players who look better in scrims than their rating, and demote players who look worse. |
| Joint regression: league offsets + player skills + per-year drift | (deleted) | Tier-2 leagues came out as strong as their tier 1. Career growth (young players improve while getting promoted) confounds it. |
| OpenSkill, a TrueSkill-style system: each player has a skill estimate plus an uncertainty, and uncertain players move more per game. Newcomers start at league average; uncertainty grows while inactive. | `ratings.run_openskill`, `--engine openskill` | Worse on both tests: log loss 0.6254, and Faker #25 / Chovy #18 / a 71-game player #14. |
| Elo, newcomers start at their league's running average instead of 1500 | `--engine elo-league-start` | Chovy rises to #1, but log loss gets worse (0.6244), Thayger is still top 10, and an LAS (LCK academy) player lands at #17. |
| Two-pass Elo: cross-league games use league-adjusted ratings for the expected result | `--engine elo-levels` (`levels.level_aware_elo`) | Worse league table (LCKC above LEC). Thayger #8. |
| Lane stats: gold/XP/CS diff at 15 vs lane opponent, **z-scored** within role (converted to "standard deviations from the role's average", so supports are only compared with supports), domestic games only; leagues placed only by lane matchups at Worlds/MSI/First Stand/EWC; placed only if the league had 100+ such matchups in the last 2 years | `stat_ratings.py` | **Passes the tier-2 rule**: Chovy, Knight, Bin, TheShy, Keria, Scout, Kiin, Lucid, Peyz, Zeus. Within-LCK role lists look right. But tier-2 leagues get no global placement at all (passed by construction), it only measures the first 15 minutes (Faker not top 25), it's champion-dependent, and it isn't tested as a predictor. Before the "Riot internationals only" rule, LCKC and NA academy leagues rated above LCK through regional cups. |

### The Thayger case (concrete failure to explain)

Thayger, a jungler on Galions (LFL, tier 2), ranks top 10 globally under Elo, even though Galions **lost 1–3 to T1 Esports Academy (LCK Challengers, tier 2)** at WSCI 2026 and **he went 0–8 in LEC** (8 games for NAVI in 2025). His Elo history:
- 2022–25, LVP SL/EM: rose from 1500 to ~2365.
- LEC 0–8: −157.
- **EM 2026, 43–8: +534.** Elo expected Galions to win 62% and they won 84%. His teammates were rated low (Carlsen 1761, Zoelys 1685, OMON 1789 vs his 2269), so the team looked weak and every win paid out to all five.
- WSCI vs T1 Academy: Elo expected Galions to win 70–79%, because LCKC's raw rating pool sits lower than LFL's.

The two mechanisms behind this: **(a) cross-league games compare raw ratings from separate pools**, and **(b) identical teammate updates let a player farm points on an underrated team** (the same mechanism inflated Cuzz: +588 over 2024–25 at ~.500 on DN SOOPers/KT). A transfer that's only a short stop also distorts the transfer study: Thayger's 8 LEC games make LVP SL → LFL look like LEC → LFL.

## Sanity checks (the user's rules)

1. **A tier-2 player anywhere near the global top 10 disqualifies the method** (unless there's overwhelming evidence).
2. The global top 10 should look like real top players: Faker, Chovy, Knight, Keria, Kiin, Canyon, ShowMaker, Ruler and so on are reasonable. Chovy below Cuzz or ShowMaker needs a reason.
3. League order should be roughly LCK > LPL > LEC ≈ LCS > LCP > CBLOL, with each tier-2 league below its tier 1 (LCKC < LCK, LDL < LPL, LFL < LEC, NACL < LCS).
4. **Prediction must not get worse:** 2026 walk-forward log loss ≤ 0.6184 overall, and better on the cross-league subset (currently 0.6131) is the real goal. Any level fit on all data must be refit walk-forward before it can be scored.

## Ideas not yet tried

- Per-player expected results (each player's own rating vs the opposing team) instead of identical teammate updates. Expect teammates to converge, so check that stars on weak teams aren't punished.
- **Combine** win/loss with lane stats in one model, e.g. stats as evidence about how credit splits within a team.
- A **Bayesian** rating: one model fit on all games at once that treats every strength as an uncertain quantity with a starting guess (a **prior**) that the data updates. It would have league × year strength and player skill drifting over time, like "TrueSkill Through Time", which smooths each player's skill both forward and backward in time, so a game in 2024 can inform the 2023 estimate too. That's instead of one update per game.
- Fit each connected group of leagues on its own scale (ERLs via EM, Asian tier 2 via Asia Masters/WSCI), and link groups to tier 1 only through transfers. A league connected to nothing gets no global placement.
- Pending small fixes: a transfer only counts with 20+ games in the old league; add EM/EUM (and Asia Masters, WSCI) to the lane-stat placement with a connectivity check.
- Weight series wins as well as games, or down-weight long events (51 EM games for one team in a year is a lot of updates).

## Constraints

- Wrap every command in `timeout` and keep it under ~10 minutes. Don't wait on processes with `pgrep -f` patterns that match the waiting command itself. Cache rating histories instead of re-rating 100k games per experiment.
- Technical terms are fine, but explain each one briefly the first time it appears. The user knows League deeply and has one ML class.
- Record what you try and the results in `design_notes.md`. Commit only when asked.
