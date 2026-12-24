# League Draft Analysis — Design Notes

_Last updated: 2026-12-22. Living document from the initial brainstorm. Original idea: `initial.md`._

## Goal

- Estimate the win probability of a League of Legends draft (picks/bans), focused on pro play.
- Later: a chess-engine-like live draft analyzer that recommends picks and bans.
- Motivation: for fun mainly (possibly a portfolio piece). It should actually work well.

## Core decisions

1. **Player-invariant output.** Draft X vs. draft Y gives the same win probability regardless of who plays it. A team-aware mode is an optional later feature.
   - How: model team/player strength during training (so it absorbs "good teams pick X" effects), then evaluate with both teams set to equal strength.
   - "Equal at which level" (e.g. average tier-1 pro) is a parameter of the output.
2. **All weights are learned**, including how much each data source (pro leagues, ERLs, SoloQ tiers/regions) counts. No manual weight tuning; human choices are limited to model structure.
3. **Architecture = "tablebase + search".** A scorer for completed drafts, plus search over incomplete drafts.
   - Endgame (after phase-2 bans: R4, B4+B5, R5) is small enough to solve exactly: roughly 40 × 40·40 × 40 ≈ 2.5M completed drafts once role constraints are applied.
   - Early draft needs search plus an evaluation of incomplete drafts. That evaluation is learnable: every pro game yields 20 incomplete drafts with a known result.
   - Target concept is minimax (best play by both sides), which is consistent with player invariance. A generic "what pros usually pick here" model may be used only to order/prune branches — never team-specific.
4. **Fearless draft:** champions locked out by fearless are treated as extra bans. The single-game scorer is unchanged. Series-level planning is an optional later extension.
5. **Flex picks:** handled naturally by the tree. At a completed draft, each team takes its best role assignment.
6. **Reworks** get a new champion identity (e.g. `Skarner_v2`).

## Rules and defaults (reviewed 2026-12-22)

Thresholds and defaults here are working choices, not findings. Most were set by judgment early on, without a test, and a rule that suited the project then may not suit it now. When one blocks something, or the data or model has changed a lot, test it instead of assuming it:

- Compare it with other values and with no rule at all, on 2024–25 only, with the standard fixed before looking.
- If the evidence for it isn't clear, the simpler option wins, unless it guards against something the test can't see (say what).
- Don't loosen a rule just to let a result through. The core decisions above, the time split and the 2026 test window aren't thresholds, so this doesn't cover them.
- A new threshold gets a row here: where the number comes from and when to look at it again.

| rule | origin | test on 2024–25 | now | look again when |
|---|---|---|---|---|
| κ = 1 (mark uncertain picks down) | added with the solver, untested | **Contradicted.** Uncertain picks do better than the table says: effect of sd +1.33 [+0.44, +2.21] where κ = 1 needs about −1. On 2025, κ = 0 beats κ = 1 by 4–5e-4 log loss under every scale tried | **κ = 0**, sd shown next to each pick | not negative either: pros probably pick rare champions when they've prepared them |
| `SCALE` ×1.13 / ×0.75 by sign | fitted on 2024–25 | Borderline: above − below = −0.39 [−0.82, +0.05]. One overall scale is 0.93 [0.80, 1.09]. But 2026, not used to fit it, shows the same shortfall above 0: 0.55 [0.16, 0.95] | keep (stopgap) | the prior or the model changes, or the next test window is opened |
| role eligibility: coverage ≥ 5 | added after the Lulu jungle bug | No support: the 1,277 real picks it would forbid did +0.157 [+0.032, +0.300] logits better than the table says. But pros chose those on purpose, so it doesn't show that the solver could safely invent such picks | keep as a guard, together with the next row | odd roles did show up (Ambessa mid, Ryze top, 2026-12-22), hence the next row |
| role eligibility: also ≥ 5% of the champion's own pro games (`MIN_SHARE`) | added 2026-12-22: with coverage alone, weak champions escape to a role with ~20 games in it | Real teams given the roles they really played, 2025 / 2026: 78.4 / 77.1% without it, 89.6 / 93.3% at 5%, 91.5 / 92.9% at 10%. It forbids a role really played for 5.8 / 4.2% of teams (10%: 9.0 / 8.4%) | **5%** | a real flex pick is missing from recommendations |
| "low: maybe" label under 100 recency-weighted pro games (`LOW_DATA`) | Arvind's idea; the number is judgment (100 games pin a win rate to about ±5 points) | Display only, changes no value or ranking | keep | too many or too few picks carry it (27% of top endgame picks do) |
| "rare lately" label: picked in the role in under 3% of the last 90 days' pro games where it wasn't banned (`RARE_LATELY`) | added 2026-12-23; both numbers are judgment | Display only, changes no value or ranking. High ratings of such champions are unproven: they deliver 1.41 [−0.64, 3.40] of what they say (996 picks in 2026) | keep | a rare-champion check on more games settles it, or the label shows up on real meta picks |
| ≥ 0.0005 gain on 2024–25 before spending 2026 | judgment | Decide on one year, check on the other, 2,964 setting pairs: 83% of accepted gains hold up, 323 real ones missed. "Interval excludes 0": 86%, 486 missed. "Any gain": 72%, 154 missed | keep | gains being tested are typically smaller than this |
| ~1,600 master+ SoloQ games per pick before the next try | noise estimate | No threshold: the smoothed weight grows gradually, +0.17/+0.34 at ~290 effective games, +0.24/+0.36 at ~575, +0.38/+0.46 at 1,161, +0.51 at 2,326 | **dropped** | – |
| `champions.NEW_CHAMPION`: under 3 recency-weighted pro picks counts as a new champion | judgment | Untested. It's a cliff: in the 2026-12-22 ingest Janna sup and Heimerdinger slipped from ~3.3 to ~2.9 picks with no new games, and lost 0.042 logits (~1 point) at once | keep, untested | next time the off-role term is touched: compare with a gradual version |
| a tier-2 player near the top 10 disqualifies a ranking | Arvind | The one ranking that passes (lane stats) predicts same-league games worst: 0.658 log loss vs 0.624 Elo and 0.613 joint ratings. Same-league games can't test the tier placement itself | keep for player rankings, not for choosing the model's ratings | a ranking is meant to be shown |

Power is low: if any one tool setting were exactly right, the expected gain over the current one is only ~1–3e-4 log loss. So the directions for κ and coverage are the solid part, not the sizes.

## Data

- Candidate sources: Oracle's Elixir (pro CSVs), Leaguepedia (Cargo query API, includes draft order), gol.gg; Riot API (match-v5) for SoloQ.
- Include everything: tier-1 leagues, ERLs/tier 2, international events, single-game and fearless formats, high-elo SoloQ across regions.
- Store full detail at ingest even if v1 ignores it: full pick/ban order, side, patch, league, date, players, roles, game number in series, fearless flag. Re-scraping is the expensive part.
- SoloQ limitations: player pick order isn't recorded (to verify), bans are simultaneous, roles are fixed before the draft. So SoloQ teaches composition value, not draft sequencing.
- SoloQ collection is bottlenecked by the API rate limit, not compute. Possibly a ~$5/month server for 24/7 collection.
- **Ingested so far:** Oracle's Elixir 2016–2026 → `data/processed/games.parquet`, one row per game (100,421 games through 2026-11-21 since the 2026-12-22 ingest; 100,298 before). Draft order = each team's picks/bans in order + `first_pick_side`. ~92% of games have full pick order (most gaps are in 2016 and 2023); the rest still have champions per role.
- Oracle's Elixir quirks:
  - `year` is the competition season (fall qualifiers count toward the next year) — stored as `season`. Use `date` for anything time-based.
  - Patch must be read as a string ("13.10" ≠ "13.01").
  - `MISSING` player placeholder (one shared fake id) → stored as empty.
  - A few self-contradictory games (remakes, pick lists from another game, banned-and-picked) are dropped at ingest.
  - Anonymous Google Drive downloads hit a "too many downloads" quota; download in the browser and put files in `data/raw/oracles_elixir/`.

## Modeling

- **Team/player strength:** player-level ratings; team strength = average of its 5 players. Handles roster changes. Rookies start at a league-tier prior. Can be fit jointly with champion terms in one regression.
- **Global player ratings (built 2026-10-30, `python -m draft_analysis.ratings.levels`):** global rating = (player's Elo − their home league's average that year) + league level. Rules:
  1. Plain player Elo (K=48) over all games, everyone starting at 1500 (`ratings.py`).
  2. A team's home league in a year = the league it played the most games in that year. Renamed leagues share one identity (`leagues.py` LEAGUE_LINEAGE).
  3. Ratings are only compared *within* a league-year (player Elo − league average), because plain Elo leagues drift apart in absolute level.
  4. Tier-2 gaps come from players who moved between leagues (`transfers.py`): change in league-relative rating over their first 30 games in the new league, minus the change similar players saw by staying (regression to the mean). Promotions and demotions agree (LCKC↔LCK ≈ 265, LDL↔LPL ≈ 200, LFL↔LEC ≈ 155, NACL↔LCS ≈ 275).
  5. Tier-1 vs tier-1 gaps come from games between their teams (Worlds, MSI, First Stand, EWC, …), adjusting for each team's within-league rating, recent games weighted more (2-year half-life). Transfers between two tier-1 leagues are ignored (noisy, unrepresentative).
  6. Both kinds of evidence are fit together into one level per league (`levels.py`), LCK = 0.
  - Result (2026): LCK 0, LPL −111, LEC −158, LCS −229, LCKC −269, LFL −290, LCP −335, CBLOL −395, PCS/VCS ≈ −545, LJL −830. Top players: Faker, Cuzz, ShowMaker, Chovy, Knight, Tarzan, Inspired, Hope…
  - **Tried OpenSkill (2026-10-30, `--engine openskill`)**: per-player uncertainty, newcomers start at their league's running average, uncertainty grows while inactive. Lost on both tests — 2026 log loss 0.6254 vs Elo 0.6184, and worse rankings (Faker #25, Chovy #18, a 71-game player at #14). Elo stays the default.
  - Known Elo flaw behind odd orderings (Cuzz/ShowMaker above Chovy): newcomers start at 1500 while LCK's average is ~2019, so teams with rookies look weak and their veterans farm points (Cuzz +588 over 2024–25 at ~.500). Untried cheap fix: start Elo newcomers at their league's average. Win/loss alone can't separate teammates; individual stats (gold/CS diff at 15, damage share) would.
  - **Tried Elo with newcomers at their league's average (`--engine elo-league-start`)**: Chovy rises to #1, but 2026 log loss gets worse (0.6244 vs 0.6184), and Thayger (LFL) is still top 10, plus an LAS (LCK academy) player at #17.
  - **Thayger (LFL) investigation:** his rating comes mostly from Galions going 43–8 at EM 2026 (+534). His 0–8 in LEC (NAVI, 2025) cost only −157. Two mechanisms:
    (a) cross-league games compared raw ratings from separate pools: Galions was "expected" to beat T1 Academy 70–79% (lost 1–3);
    (b) identical teammate updates: low-rated teammates made Galions look weak, so every win paid out.
    A fix for (a), two-pass Elo with league-adjusted expectations (`--engine elo-levels`), made the league table worse (LCKC above LEC) and left Thayger at #8, so it isn't the default.
  - Team identity checked: all 2,004 team ids map to one name each. Academy teams (T1 / T1 Academy / T1 Academy Rookies, KOI / KOI Fénix) are separate.
  - Transfer gaps use the median mover, so a few extreme moves can't set a gap (YellOwStaR/Rekkles/Thayger dropping a tier, Team BDS 2023 promoted together).
  - **Rule (from Arvind): a tier-2 player near the top 10 disqualifies a ranking.** Both Elo variants fail it (Thayger, LFL, #7–#9).
  - Tier 1 = leagues that have sent teams to Worlds/MSI/First Stand. EWC isn't used to decide tier, because it invites tier-2 teams (LFL had been counted as tier 1), but EWC games do count as international games for placing leagues.
- **Lane-stat ratings (`python -m draft_analysis.ratings.stat_ratings`) — passes the tier-2 rule.** Rules:
  1. Each player-game: gold, XP and CS differences at 15 minutes vs the direct lane opponent, each standardized within role, averaged.
  2. Player score = recency-weighted (1-year half-life) average over domestic games only, shrunk toward 0 for few games (n / (n + 20)).
  3. Leagues placed only by lane matchups at Worlds/MSI/First Stand/EWC. Other cross-league events (regional cups, academy/collegiate events) are ignored: they made LCKC and NA academy leagues rate above LCK.
  4. A league gets a global placement only if it has had 100+ international lane matchups in the last two years. Otherwise PCS/LJL (tier 2 since 2025) kept their tier-1-era level.
  - Result: league order LCK 0, LPL −0.09, LCS −0.21, LEC −0.23, LCP −0.35, CBLOL −0.46. Top 10: Chovy, Knight, Bin, TheShy, Keria, Scout, Kiin, Lucid, Peyz, Zeus. Within-LCK role tops: Kiin/Zeus, Lucid/Canyon/Kanavi, Chovy/Scout, Peyz/Smash/Ruler, Keria/Career/Delight.
  - Caveats: the tier-2 rule is passed partly by construction (tier-2 leagues get no global placement, only within-league ranks). Lane stats measure the first 15 minutes only (Faker isn't top 25), and they're champion-dependent (lane bullies inflate them). Not yet tested as a prediction feature.
  - Tried and dropped: a joint regression (league offsets + player skills) — tier-2 leagues came out as strong as their tier 1, because career growth and weak transfer links confounded it.
  - Not yet: league levels are fit on all data (fine for rankings, leaks for prediction). Using them in the baseline needs a walk-forward fit. Levels are one number per league, not per year.
- **Joint ("whole-history") ratings (2026-11-26, `python -m draft_analysis.ratings.joint_ratings [--no-lanes]`) — big prediction win, but individual rankings still fail the rules, and the data can't fix them.** Instead of one update per game (Elo), every game is fit at once, so cross-league games, transfers and a rookie's later results inform all ratings on one scale. Fit by MAP (the most likely ratings given the games and the priors), refit every day in the test period on earlier days only. Rules:
  1. skill[player, month]; team = mean of 5; P(blue wins) = sigmoid(side + blue − red).
  2. Each player's skill minus their debut league's average is an Ornstein–Uhlenbeck process (a random walk pulled back toward that average; time constant 10 years, spread 2.5 logits ≈ 430 points). Rookies start at their debut league's learned average (spread 1.8 logits). Changing league adds a little drift.
  3. Optional lane stats (gold/XP/CS diff at 15 vs the lane opponent, scaled within role): lane score = a_role × (skill + style − opponent's skill − style) + noise. a_role and the noise are regressed on pre-2024 games against a wins-only fit on those games (a ≈ 0.11–0.13 per logit, 0.07 for supports). `style` is a per-player offset for lane stats that don't win games. A champion × role × year term takes the lane advantage that comes from the champion (added after the decision below).
  4. Settings tuned on 2024–25 walk-forward log loss only (weekly refits for speed).
  - Results, 2026 (monthly logistic recalibration as in baseline.py):

    | ratings | accuracy | log loss | Brier | cross-league log loss (1,051 games) |
    |---|---|---|---|---|
    | Elo K=48 (old bar) | 0.649 | 0.6184 | 0.2150 | 0.6131 |
    | joint, wins only (A) | 0.660 | **0.6073** | 0.2105 | **0.5777** |
    | joint + lane stats + champion lane terms (B, final) | 0.670 | **0.5969** | 0.2063 | **0.5655** |

    Gains hold in every slice: tier-1 vs tier-1 at internationals (291 games) 0.652 → 0.612 (A) / 0.605 (B); tier-1 vs other leagues (172) 0.648 → 0.622 / 0.602; same-league games 0.619 → 0.611 / 0.600 (B slices from a run with slightly different lane coefficients, overall 0.5964). Calibration is as good as Elo's (worst bucket off by ~3.5 points).
  - **League table passes check 3 in both:** A: LCK 0, LPL −107, LEC −182, LCS −251, LCKC −308, LFL −342, LCP −343, CBLOL −355, NACL −658. B (final): LCK 0, LPL −104, LEC −226, LCS −304, LCKC −320, LCP −375, CBLOL −433, LFL −445. Every tier-2 league is below its tier 1. No hand-set levels, nothing fit on all data before scoring.
  - Galions vs T1 Academy (WSCI, lost 1–3): Elo said 69%, A 44%, B 33%. B puts Galions roughly level with LEC teams (they went 5–4 vs LEC sides at EWC), which matches their results.
  - **Individual rankings fail checks 1–2 in both, in opposite ways** (cross-role ranks, B before champion terms). A: Faker #1 (+476), Rich (LCKC) #2, Chovy #8, Canyon #30, Keria #199. B: Kiin, Chovy, Peyz on top, Thayger (LFL) #4, YSKM (PCS) #9, Canyon #14, Faker #32, Keria #86.
  - **Why: individuals are barely identified.** Posterior sd per player (Laplace approximation: the curvature of the fit around its best value) is ~260–330 points with wins only and ~160 with lane stats, against a ~400-point spread among the top 25. Team strength is tight; the split inside a team isn't. Win/loss can't separate teammates at all, so the prior decides. Lane stats separate them but only measure the first 15 minutes, and they favour lane bullies over passive or late-game players (Faker's lane score in LCK 2026 is −0.26, Thayger's in EM 2026 is +0.91).
  - **Role levels aren't identified at all.** Every team fields one player per role, so shifting every support up and everyone else down changes no prediction. Unnormalized, B put supports ~200–290 below other roles in LCK/LEC/LCS (they absorb whatever the better-measured roles leave over). So **players are ranked only within role** (relative to the role's 2026 LCK average). League levels don't need a convention: every league has one player per role per game.
  - Tried and dropped:
    - Plain random walk instead of Ornstein–Uhlenbeck: prior range grows with career length, so the longest-tenured player on a strong team absorbs its success (Faker +200 over #2, Keria #142). Worse 2024–25 loss (0.6220 vs 0.6198 before the debut-spread tuning).
    - "Teammates are similar" prior (pull each team-month's players toward their average): worse prediction (0.6148 vs 0.6114 with lanes, 0.6286 vs 0.6198 without) and squashed league gaps (whole Galions roster top 12). The penalty repeats every month a roster stays together, so it forces long-stable teammates almost equal.
    - Ranking by a 95% lower bound (mean − 1.64 sd): every player's sd is similar, so it barely reorders anything. Thayger stays #4.
    - Larger lane-style offsets (sd 2) or lane weight 2: worse prediction, rankings unchanged in character.
  - Checked, not a problem: lane score vs rating difference is close to linear (slope 0.10–0.14 across the range) and similar in cross-league games. There's a small blue-side lane bonus (+0.02) not modelled. Lane residuals share a per-game component (sd 0.23, correlation 0.07; the jungler's correlates 0.12–0.16 with every lane), also not modelled.
  - **Decision (Arvind, 2026-11-26): B (with lane stats) feeds the draft model.** Champion contamination: past lane stats depend on past champions, so a player with a lane-bully pool got an inflated rating, the confounding the draft model is meant to remove. (A isn't clean either: past wins also depend on past champions. That part goes away when the draft model fits champion effects jointly with the ratings.) Fixed for lanes with a champion × role × year lane-strength term (prior sd 0.3 lane-sd units; 0.1 tied):
    - Prediction-neutral: 2024–25 tuning loss 0.6093 → 0.6083 (static per champion 0.6086), 2026 unchanged (0.5969 overall, 0.5655 cross-league).
    - Effects look right (2025–26, sd 0.21 vs 0.85 for a player's lane score): top Irelia/Varus/Kennen/Nidalee win lane, Shen/Ornn/Maokai lose it. Jungle Zyra/Jayce/Zed ahead and Ivern/Maokai/Skarner/Sejuani behind (farm, not ganks). Bot Draven/Caitlyn/MF ahead, Senna/Smolder behind. Supports: mage supports ahead of tanks.
    - Real contamination: for players with 50+ lanes since 2025, rating change vs their champion pool's lane strength correlates −0.35. Typical shift 41 points, up to ~200 (farm junglers Agurin, Norwegian down).
  - **Within-role rankings (B, final), relative to the role's 2026 LCK average:** top Kiin, Zeus, Morgan, Burdol, YSKM (PCS)…; jng Thayger (LFL) +250±177, Lucid +234±156, Canyon +175±155, Inspired, Cuzz…; mid Chovy +378, Zeka, Caps, Knight, kyeahoo, Creme, Faker #7…; bot Peyz, Smash, Ruler, Taeyoon, Diable…; sup Meiko, Aether (LAS), ON, Delight, Kael… (Keria not top 10). Uncertainty doesn't shrink relative to the role average (still ~150–200): almost none of it is shared by the role, it's the split between teammates. Top-10s within a role are mostly within one sd of each other.
  - LPL has lane stats for only ~25% of 2024+ games (LDL none), so LPL players' ratings lean on wins more than other leagues'.
  - **Decision (Arvind, 2026-11-26): player rankings, if shown at all, are split by role and probably by league.** They're a by-product, not a draft-model input: the draft model uses each team's strength (mean of its 5 players' ratings before the game), which is well determined. The individual split only matters when a lineup is new (players from different teams) or in a later team-aware mode. `joint_ratings.py` still prints cross-league within-role lists.
  - Thayger under Elo vs here: Elo #9, A #52, B #4 (lane dominance at EM).
- **Draft model v1 (2026-11-26, `python -m draft_analysis.model.draft_model tune|test|champions`): champion × role strength per patch, fit jointly with the joint ratings (B).** Rules:
  1. Win equation gains Σ over roles of strength[champion, role, patch], blue minus red, in logits. Champion-roles are separate (Gragas top ≠ Gragas jungle). Patches ranked numerically (`champions.patch_ranks`); 524 games without a patch take the previous game's.
  2. Each champion-role's strength over patches is an Ornstein–Uhlenbeck chain around 0 (stationary sd σ, time constant τ patches; a gap of k patches counts as k steps). 40,756 champion-role-patch states over 780 champion-roles. The chains go in the CG preconditioner's tridiagonal band (now one band over the whole parameter vector); fits got ~25% slower (daily walk-forward 354 s → 453 s).
  3. Lane-equation champion terms (champion × role × year) kept separate, unchanged.
  - Tuning (2024–25, weekly refits, raw log loss of sigmoid(side + ratings + draft); no champion terms = 0.6083): σ 0.08/0.15/0.25 × τ 5/80 → 0.6048/0.6032, 0.6045/0.6030, 0.6082/0.6045; σ 0.08/0.12 × τ 250/1000 → 0.6037/0.6046, 0.6034/0.6044; σ 0.12 × τ 40/80/150 → 0.6029/0.6029/0.6031. Flat near the top. **Chosen: σ 0.12, τ 40 patches.** Long memory wins: champions keep most of their pro strength across seasons (per-patch step sd ≈ 0.027).
  - **2026 results (daily refits, monthly recalibration):**

    | model | accuracy | log loss | Brier | cross-league log loss |
    |---|---|---|---|---|
    | bar: joint ratings + side + first pick | 0.670 | 0.5969 | 0.2063 | 0.5655 |
    | ratings fit with champion terms, draft ignored | 0.671 | 0.5966 | 0.2061 | 0.5647 |
    | **ratings + draft** | **0.676** | **0.5914** | **0.2038** | 0.5631 |
    | draft only (equal teams) + side + first pick | 0.547 | 0.6864 | 0.2467 | 0.6894 |
    | side + first pick | 0.535 | 0.6909 | 0.2489 | 0.6878 |

    - Paired bootstrap (2,000 resamples of 2026 games, or of series = same teams same day): ratings + draft beats the bar by 0.0055 [0.0036, 0.0074], no resample ≤ 0. Cross-league only: +0.0024 [−0.003, +0.008], not significant (1,051 games). Draft only beats side only by 0.0045 [0.0024, 0.0065] (success ladder step 3 passes).
    - Recalibration keeps the draft's scale near the ratings' (coefficients 0.79 vs 0.89 when separate), so the draft term isn't overfit. One combined feature does as well as two. Without recalibration the joint model alone gets 0.5968 (bar's raw: 0.6027).
    - Fitting champions jointly barely moved the ratings' own predictions (0.5969 → 0.5966): the contamination of the ratings by champion pools is small compared with the draft's direct effect.
  - **Champion table (fit on all games, last 8 patches) looks partly wrong; not yet checked with Arvind.** Strength barely correlates with ban rate (−0.03) though raw win rate rises with ban rate (2022+ picks: 48% at ≤5% bans → 55% at 60%+). Nocturne jungle (60% banned) is near the bottom. Low-game champions sit high on old-patch history (Ivern jng +0.07 on a 40% win rate in 30 games, Zoe mid). Suspected causes: the ban selection bias, τ = 40 patches carrying old strength, and strong teams picking a champion lowering its strength (Lulu sup 52% win rate → −0.09).
  - **Pick-order bias (from Arvind, 2026-11-26):** champions picked early or blind (before the lane opponent, or before most enemy champions, are known) get counterpicked, so their measured strength reads low. Champions usually picked last, as counters, read high. v1 strength mixes how good a champion is with when it tends to be picked. To measure: per champion-role, win rate and strength split by whether it was picked before or after its lane opponent (pick order is in ~92% of games). Matchup (counter) terms should absorb much of it, since the counter's advantage then belongs to the pair. Separately, Arvind expects high-presence champions may genuinely be weak (weaker teams pick them; pros draft imperfectly), so a negative presence weight isn't automatically a bug.
  - **Presence (2026-11-26, `--half-life`): tried, no gain, left out of v1.** Each picked champion's pick rate (per champion-role) and ban rate (per champion), recency-weighted over all leagues from earlier days only (`champions.presence`). Rate = picks or bans / games the champion was available in: from its first appearance, minus games where fearless locked it out. Win equation gets blue − red summed pick rate and summed ban rate, one learned weight each (either sign).
    - Fearless detection (`champions.fearless_locks`): a series (same teams, same day) is fearless when no champion repeats across its games. Matches Arvind's "every series from 2025" for all major leagues (LCK, LPL, LEC, LCS, LCP, CBLOL, MSI, Worlds, EWC: 100%). Non-fearless LCK/LPL/LEC 2024 series: 0–3%. Some minor leagues mixed: HW 2025 23%, LJL 2025 15%, DCup 2025 65%, LPLOL 2026 Winter 47%. LCKC and NACL went fearless in summer 2024. Lock-outs affect 50–53% of 2025–26 games.
    - Tuning (2024–25, weekly): presence alone 0.6083 → 0.6081 (half-life 14 or 42 days). With the champion chains 0.6029 → 0.6029/0.6028. Noise-level, so the 2026 test wasn't spent on it.
    - Learned weights (fit on all games, with chains): pick −0.10, ban −0.08 logits per unit of summed rate. A team whose five champions have 0.5 more summed rate gets ~−0.05 logits. Presence only: pick −0.18, ban +0.04. Once team strength is in, popular and ban-worthy champions don't win more, in line with Arvind's view that pros overvalue some meta picks. The raw rise of win rate with ban rate (48% → 55%) is mostly which teams pick them.
- **Matchup (counter) terms (2026-11-26, `--lane-sd`, `--cross-sd`): tried, no significant gain, left out of v1.** One antisymmetric term per pair of opposing champion-roles (`champions.matchup_pairs`), static over all years, prior sd tuned. Lane = the 5 same-role pairs per game (11,742 pairs, 2,888 with 20+ games). Cross-role = the other 20 opposing pairs (46,586 pairs). Arvind: a champion can lose its lane and still be a strong pick because it matches well into the other four. Median pair: 4 games.
  - Tuning (2024–25, weekly; v1 = 0.6029): lane sd 0.05/0.1/0.2 → 0.6026/0.6026/0.6041. Lane 0.07 → 0.6025; adding cross-role sd 0.02/0.04 → 0.6025/0.6025.
  - 2026 (daily), lane sd 0.07: 0.5913 vs v1's 0.5914. Paired bootstrap by series +0.0001 [−0.0003, +0.0006].
  - Learned lane counters are small (sd 0.011, max 0.125 logits), and the biggest are on well-sampled pairs (500–3,300 games): Alistar > Nautilus, Rell > Leona, Sylas > Ahri, Gnar > Renekton, Kai'Sa > Ezreal.
  - **Same-team synergy pairs (2026-11-27, `--syn-sd`, `--syn-other-sd`; `champions.synergy_pairs`): tried, no gain, left out.** One term per champion-role pair on the same team, static over all years, +1 for blue's pairs and −1 for red's.
    - Two prior sds: one for bot–sup, jng–mid, jng–sup (Arvind's "pairings people care about"; 11,814 pairs, median 4 games, 3,242 with 20+), one for the other 7 role pairs (33,843 pairs).
    - Tuning (2024–25, weekly; v1 = 0.6029): key sd 0.05/0.1/0.2 → 0.6029/0.6034/0.6057; adding other pairs sd 0.02/0.05 → 0.6029/0.6032. 2026 not spent.
    - Learned values are tiny (sd 0.006, max 0.076). The biggest are on well-sampled duos: Aphelios+Thresh +0.08 and Xayah+Rakan +0.08; Kai'Sa+Nautilus −0.06 and Lee Sin+Karma −0.06.
    - Arvind wants synergy beyond pairs (3–5 champions). Direct terms per set are hopeless: nearly every 5-champion team is unique. The structure that covers every order at once is champion-role embeddings (learned trait vectors; team synergy = a learned function of the five vectors), which lets a rare combination borrow from its champions' traits. Not built: it's nonconvex, needs PyTorch, and pro data didn't support even pairs. SoloQ volume is the natural training source.
  - **Off-role term (2026-11-27, `--offrole`; `champions.role_share`): real effect, no prediction gain.**
    - Motivation: the solver's Locke bot line. Thin champion-roles sit at the prior (average), so search moved known-weak picks into barely-seen roles.
    - Feature: each pick's role share = the champion's recency-weighted pro picks in that role / in all roles, from earlier days only. Bins < 5%, 5–20%, 20–50%, plus "almost no pro history" (< 3 weighted picks). Baseline 50%+. One learned weight per bin, either sign, prior sd 1.
    - Volume since 2024: 3,918 slots < 5%, 8,827 at 5–20%, 13,683 at 20–50%.
    - Tuning (2024–25, weekly): 0.6029 with or without, at half-life 90 or 365 days. Off-role picks are too rare to move the average. 2026 not spent.
    - Weights (all games, ± Laplace sd), 90 / 365-day half-life: < 5% −0.054 ± 0.023 / −0.060 ± 0.022; 5–20% −0.023 ± 0.018 / −0.030 ± 0.017; 20–50% −0.016 ± 0.013 / +0.006 ± 0.013; new champion −0.04 ± 0.07 / −0.03 ± 0.09.
    - So a true off-role pick loses ~1.5 points of win probability beyond its champion-role strength (~2.5 sd from 0, and smaller as the role gets more usual). Arvind's framing: show only what the data demonstrates. It does demonstrate this, but only at this size.
    - **In the solver's tables (Arvind, 2026-11-27):** fits include the term (half-life 90 days; 90 and 365 tied), and table strength = chain + the bin weight for the champion's role share as of the cut. So a champion-role a champion has never played gets −0.054 instead of the average.
      - The chains still match `Model.predict_draft` to 3e-16. The off-role part uses shares at the cut rather than at each game's day: mean gap 0.002 logits, max 0.11.
      - Validation (κ = 1) barely moves: pros' picks rank median 33/35/21/19 (S4/F4/F5/S5; was 38/40/28/25) and top-5 13–20%. Regret vs outcome slope 0.65 [0.19, 1.10] with rating control (was 0.59).
      - It doesn't flip the TES vs IG line: still Rell, then Ornn, with Locke bot and Ambessa mid. Search values: Locke bot −0.14 vs mid −0.24, Ambessa mid −0.19 vs top −0.24. The data says both are weak enough in their main roles (197 and 1,498 weighted games) that a penalized, barely-seen role still looks better. That's what the pro data shows; it can't tell whether Locke bot really works.
  - **Pick-order bias (2026-11-27, `--order`, `--late-sd`; `champions.counterpick_order`, `champions.pick_lateness`): checked, explains little, no prediction gain, left out.** Arvind's hypothesis was that champions picked blind get countered and read low.
    - Raw (2022+): the team holding the lane counterpick wins 49.4–50.0% in every role, confounded with side, since S is usually red. Blind-pick share vs win rate over 177 champion-roles with 300+ games: corr +0.09.
    - Suspects, win rate blind / countering:
      - Pantheon jng (63% blind) 47.3% / 50.8%, fits the hypothesis.
      - Jayce top (63%) 48.6% / 50.1%.
      - Jhin (31% blind) 45.8% / 47.5%: order doesn't explain it.
      - Rumble top (83% blind) wins 55%.
    - Per-role counterpick weight, fit jointly: top +0.037 ± 0.010 (~1 point), mid +0.016 ± 0.010, jng/bot/sup ~0. Strengths barely move (max shift 0.026: Jayce top −0.139 → −0.120, Rumble +0.04 → +0.07; Jhin, Pantheon, Corki unchanged). **So the low ratings of Jhin/Pantheon/Corki are what pro results say, not a blind-pick artifact.** Tuning 0.6029 with or without.
    - Per-champion-role lateness (Arvind: "how late it's generally picked"): weight on (enemy picks visible − 2.5)/2.5, one per champion-role, prior sd 0.03/0.06/0.12 → 0.6029/0.6031/0.6036.
      - The learned weights are League-plausible: want a late pick Pyke +0.20, Malphite top +0.13, Draven +0.12, Gwen top +0.11, Blitzcrank +0.11; fine blind Yuumi −0.17, Karthus jng −0.15, Corki −0.13, Shen sup −0.13, Ambessa top −0.10.
      - But they don't predict held-out games, so they're mostly noise at pro volume. Team-wide lateness isn't identified: every team sees 12 or 13 enemy picks in total, the same as first pick.
    - Next (Arvind): how a champion matches into all 5 enemies. Cross-role counter pairs already failed on pro data; the embedding version (synergy.py extended with an enemy-interaction term) waits for SoloQ like synergy. (Tried on pro data 2026-11-27 as the `enemy` low-rank term: no gain, see below.)
  - **Embedding synergy (closed 2026-11-27, see the next entry; `synergy.py`, CPU PyTorch).** Residual on v1's walk-forward logit (weekly 2018–23 run cached as `W_2018-01-01_2024-01-01_s0.12_r40.0.npz`): synergy(team) = g(Σ vectors) − Σ g(each alone), one prior sd on all weights, dim 8, quarterly refits on 2024–25 (~95 s per setting). First grid: sd 0.1 → 0.6029 (collapses to no synergy), 0.3 → 0.6834, 0.6 → 0.6977 (memorizes training games).
  - **Low-rank interactions and embedding synergy (2026-11-27, `synergy.py --kind net|enemy|pair`): tried, no gain, left out. Closes the embedding-synergy experiment.** All three are residuals on v1's walk-forward logit, MAP with one normal prior sd on every weight, fixed seed, quarterly refits on 2024–25 (v1 = 0.6029, 2026 not spent). Champion-roles with no training game get zero vectors.
    - `net`: the existing embedding synergy, g(Σ vectors) − Σ g(each alone).
    - `enemy` (counters, "how a champion matches into all 5 enemies"): Σ over blue i and red j of u_i·v_j, minus the same with the sides swapped, i.e. (Σu_blue)·(Σv_red) − (Σu_red)·(Σv_blue). Rank = vector size.
    - `pair` (same-team low rank, the overview's uᵢᵀWvⱼ): Σ_{i<j} (u_i·v_j + u_j·v_i)/2, a rank-r symmetric pair matrix.
    - Tuning (raw log loss; in brackets, the sd of the term's logit over 2024–25 games):

      | kind | rank/dim | prior sd → log loss [term sd] |
      |---|---|---|
      | enemy | 1 | 0.05 → 0.6029 [0]; 0.08 → **0.6028** [0.04]; 0.1 → 0.6030 [0.08]; 0.12 → 0.6033; 0.15 → 0.6041; 0.25 → 0.6062; 0.4 → 0.6095 |
      | enemy | 2 | 0.1 → 0.6033 [0.10] |
      | enemy | 4 | 0.08 → 0.6029 [0.05]; 0.1 → 0.6036; 0.25 → 0.6177; 0.4 → 0.6309 |
      | pair | 2 | 0.08 → 0.6029 [0]; 0.1 → 0.6029 [0.002]; 0.15 → 0.6034 [0.09]; 0.25 → 0.6067; 0.4 → 0.6118 |
      | pair | 4 | 0.1 → 0.6029 [0.002] |
      | net | 2 | 0.15 / 0.2 / 0.25 → 0.6029 [0] |
      | net | 4 | 0.15 / 0.2 → 0.6029 [0]; 0.25 → 0.6103 [0.28] |
      | net | 8 | 0.15 / 0.2 → 0.6029 [0]; earlier 0.3 → 0.6834, 0.6 → 0.6977 |

    - Each family has a sharp switch: below a prior sd the fit collapses to zero (zero is a stable point of a product of small weights), and just above it the term already overfits. No setting improves on v1 by more than 0.0001. The best (enemy rank 1, sd 0.08, 0.6028) is noise, so 2026 wasn't spent.
    - Same reading as the per-pair lane/cross-role counters and synergy pairs: **pro data has no interaction signal that low rank can borrow, either within a team or across teams.** The code stays for SoloQ, where volume could put the sd threshold where the signal is (with a learned pro offset).
  - **Takeaway (Arvind agrees): pro data runs out at pairwise terms.** Next data source: high-elo SoloQ, for matchup and synergy evidence in volume, with a learned pro offset.
- **Reworks (from Arvind, 2026-11-26; `--jump`): built, prediction-neutral.** A big rework makes a champion essentially new (Dr. Mundo 2021). List from https://wiki.leagueoflegends.com/en-us/Champion_update, curated into `draft_analysis/model/champion_updates.csv` (86 updates since 5.24; wiki V25.x/V26.x = OE 15.x/16.x; visual- and sound-only updates left out).
  - "new" (gameplay and visual updates, plus Aurelion Sol's comprehensive update): the champion-role chain is cut at that patch, so the reworked champion starts over at the prior. 81 chain links cut.
  - "changed" (gameplay and class-scale updates, e.g. Mel 16.03, the 6.22 assassin update): that step gets extra variance jump² (tuned). 133 steps flagged.
  - Tuning (2024–25, weekly): overall 0.6029 with or without (jump sd 0/0.1/0.2 → 0.6029/0.6030/0.6031). On just the 6,952 games with a champion within 10 patches after its update: v1 0.5950, cuts only 0.5950, jump 0.1 0.5953, jump 0.2 0.5957. Probably because a reworked champion's pro games pile up fast (hundreds per patch), so the old strength is overridden within a patch or two either way, and gameplay updates aren't bigger shifts than an ordinary patch.
  - Kept as an option, not in the reported v1 numbers. The cuts are structurally right for the draft tool (a reworked champion shouldn't inherit its old strength) and cost nothing. They matter more once SoloQ priors or patch-note priors carry strength across patches.
- **SoloQ data (2026-11-26, in progress; `soloq.py`, `soloq_ingest.py`, `champions.soloq_strength`, `draft_model --soloq`).**
  - **What the Riot API allows (probed):** personal key (it doesn't expire; the 24-hour dev key has the same limits and stays unused, since using several keys to get around limits breaks Riot's policy). The binding limit is 100 requests / 2 min per routing value (kr, asia, euw1, europe, …), about 72k requests per day per region. Method limits (match-v5 2,000 / 10 s, league lists 30 / 10 s, entries 50 / 10 s) never bind. Match details are kept for about **two years, rolling** (late Dec 2024 still fetches, earlier ids 404). **A player's match list only holds their ~1,000 most recent games**: the top KR Challenger's list reaches back only to June 2026, while of 75 random GMs ~40% reach before April 2026, ~20% before 2026 and a few before mid-2025. Old weeks are reachable only through players who play little, so they shrink every day as those players keep playing.
  - **Plan (Arvind):** backfill everything reachable, then keep adding new patches as they come out. Max window (how many patches back to use) not decided yet. Collection runs newest and oldest together, so any window is a subset of what's collected.
  - **Elo (Arvind):** Platinum+ is fine as evidence, with higher elo counting more. Seeds per platform: all of Challenger/GM/Master (~11k, refreshed daily) plus random entry pages of Diamond, Emerald and Platinum (~4.1k each, tier and LP snapshotted once). Each match is tagged with the tier group of the seed whose list had it first (the lobby's elo, roughly; it's current rank, not rank at game time). Lower-tier players play less, so their lists reach further back (they found most of the early-2025 matches in the first minutes).
  - **Collector:** one thread per platform (KR, EUW1, NA1 = asia, europe, americas buckets). Half of the requests page seeds' match lists while unpaged seeds remain (old weeks are disappearing; ids are kept once found), half fetch matches. Fetches go to the (week, tier group) cell with the fewest fetched matches relative to the group's share (master+ 0.4, diamond 0.3, emerald 0.2, platinum 0.1; changeable any time), oldest week first, so every week fills evenly. A match id's week is estimated by interpolating its number between fetched matches (ids are sequential per platform). Seeds are re-paged weekly for new games. **Changed 2026-11-27 (Arvind: more of the recent data, less the further back):** a week's fetch target = group share × max(0.5^(age / 13 weeks), 0.25), with age counted from now so the emphasis follows new patches. The floor keeps every 2026 patch (test) and 2025 (tuning) covered. Discovery dropped from 50% to 15% of requests: after one evening, ~840k ids were queued against ~11k fetched. Fetches went from ~20 to ~29 per minute per platform (~125k matches/day total). Raw JSON is stored zlib-compressed in SQLite (~11 KB per match). Throughput: ~50 requests/min per platform, so ~35k matches/day across the three platforms while discovery runs, ~100k/day after.
  - **Ingest:** one row per game like `games.parquet` (no pick order: SoloQ bans are simultaneous and champion select order isn't recorded). Champion ids → Data Dragon display names, which match Oracle's Elixir's exactly. Patch = `gameVersion` major.minor with the minor zero-padded ("16.03"). Dropped: remakes (early surrender or < 5 min, ~2%), teams without exactly one player per `teamPosition`, other queues. **2026-12-13:** the daily ingest was OOM-killed on Dec 11–12 (the box has 3.8 GB, shared with the crawler). The final table build peaked at 2.8 GB at 1.5M games; per-file downcasting and one less copy halved that with identical output. Also added a 4 GB swapfile (`/swapfile`, swappiness 10) for headroom as the data grows, and `server_status.sh` now flags a `soloq_games.parquet` older than 30 h (systemd's result field showed "success" during a run that followed failures).
  - **Model, first version (built; first evaluation 2026-12-09: no signal yet, see below):** for each pro game, SoloQ strength of each picked champion-role on that game's patch, per tier group = logit of its SoloQ win rate, shrunk toward 50% with `--soloq` pseudo-games, **from SoloQ games before the pro game's day only** (as-of, so training and test games see the same kind of partial-patch data, and no leakage). Feature per group = blue − red sum; one learned weight per group (prior sd 1), so how much SoloQ counts and how much more high elo counts are learned. The v1 champion-patch chains stay and now hold the pro-specific part (the learned per-source offset, slowly drifting with τ = 40 patches). Pro games lag a patch by a week or more, so the patch's SoloQ data is usually plentiful by then. Why not SoloQ games as extra rows of the win equation: a learned scale between SoloQ and pro logits would be bilinear; as a feature it's one linear weight.
  - **Evaluation caveat:** SoloQ coverage starts Dec 2024 and is thin in early 2025, so tuning on 2024–25 really means 2025. Report coverage per patch.
  - **2026-11-27 smoke test:**
    - Data so far: 13,625 games ingested over 49 patches, ~280 per patch (master+ 5.3k, diamond 4.1k, emerald 2.7k, platinum 1.5k). Discovery has paged only ~850 of ~23,600 seed lists per region.
    - `draft_model tune --soloq 100` runs end to end and scores 0.6029, the same as v1, as expected at ~3 games per champion-role per patch.
    - When it's worth evaluating: discovery should finish in about a day. After that ~40 fetches/min per region is ~170k games/day across the three regions, ~3.5k per patch per day. About a week gives ~25k per patch, i.e. ~1,000+ games for a common champion-role (win-rate sd ~1.5 points, ~0.06 logits).
  - **2026-12-09 first evaluation: no signal at this coverage ("not yet", not closed).** Decision rules were fixed before running: test on 2026 only if the best `--soloq` beats `--soloq 0` on 2024–25 by ≥ 0.0005, keep only if the 2026 paired-bootstrap interval excludes 0.
    - Data: 1,199,104 games (patches 14.23–16.24; ~7k master+ per patch through 16.12, rising to 13–22k for 16.13–16.22 and 43k for 16.23, from the recency weighting).
    - Coverage behind pro picks (same champion-role, patch and tier group, SoloQ games before the pro game's day; median / 25th percentile / share ≥ 400):

      | group | 2025 | 2026 |
      |---|---|---|
      | master+ | 340 / 180 / 41% | 372 / 194 / 47% |
      | diamond | 208 / 111 / 19% | 223 / 111 / 26% |
      | emerald | 127 / 68 / 7% | 140 / 72 / 12% |
      | platinum | 58 / 31 / 0% | 66 / 34 / 2% |
      | all tiers pooled | 743 / 403 / 75% | 812 / 428 / 77% |

      At 376k games (2026-12-04) the master+ median was 111 / 127 (2025 / 2026). Coverage scaled ×3.1 for ×3.2 games, as predicted; master+ ended a bit under the ~400 forecast. Win-rate noise at the master+ median ≈ 2/√n ≈ 0.10 logits, about the size of real champion differences.
    - Tuning, 2024–25, weekly refits, `--sigma 0.12 --revert 40` (~80 s per setting): `--soloq 0` (v1) **0.6029**; 30 → 0.6037; 100 → 0.6034; 300 → 0.6033. Every setting is worse than v1, more so with less shrinkage (consistent with the feature adding mostly noise). Draft-only log loss moves the same way (0.6865 → 0.6870–0.6877). **Tuning rule failed, so the 2026 test was skipped and the test set stays unspent.** The per-role champion sanity check was skipped with it.
    - Weights at `--soloq 300`, fit on games before 2026 (posterior sd from the Laplace approximation): master+ +0.054 ± 0.092, diamond −0.036 ± 0.097, emerald −0.004 ± 0.101, platinum +0.085 ± 0.119. **All within 1 sd of 0.** Sum of the four +0.099 ± 0.194, also indistinguishable from 0. The sd of the sum is about what independent weights would give, so the tier columns aren't trading off against each other much, and pooling tiers (not done, a structural change for Arvind to decide) wouldn't obviously help.
    - Next run planned at ~1,600 master+ games per median pro pick (noise ~0.05), about 4.5× the current coverage. (Dropped 2026-12-22: there is no such threshold, see "Rules and defaults". Smooth over patches first, as in the entry below.)
  - **2026-12-22 audit: the per-patch feature hides most of what signal there is. Suggestive, not established.** Scratch experiment, not in the code; 2024–25 only, 2026 still unspent. Same 1.2M games, but each champion-role's SoloQ wins and games are summed over earlier patches too, halving in weight every 4 patches (300 pseudo-games, still as-of the day before).
    - Learned weight, fit on games before 2026 (± Laplace sd):

      | tier | games | median effective games per pro pick | weight, alone | weight, all four together |
      |---|---|---|---|---|
      | master+ | 487k | 2,326 | +0.51 ± 0.15 (this patch only: +0.05 ± 0.09) | +0.47 ± 0.16 |
      | diamond | 356k | 1,455 | +0.24 ± 0.15 | +0.08 ± 0.17 |
      | emerald | 237k | 876 | +0.19 ± 0.14 | +0.09 ± 0.15 |
      | platinum | 120k | 398 | +0.09 ± 0.13 | 0.00 ± 0.14 |
      | all pooled | 1.2M | 5,105 | +0.53 ± 0.17 | |

    - **Placebo:** shuffling which champion gets which SoloQ history (60 times, master+) gives weights with sd 0.19 instead of 0.15, and 2 of 60 reach the real +0.51. So p ≈ 0.03–0.05, not the 3.5 sd the Laplace interval suggests. Laplace intervals on other learned weights are probably ~1.3× too narrow as well.
    - **Prediction barely moves:** 2024–25 log loss gain over v1 +0.0001 for master+ or all tiers pooled, −0.0001 for four separate columns. Fails the tuning rule, so 2026 wasn't spent.
  - **2026-12-22 pairs within SoloQ (step 1 of retrying interactions): clear signal.** Question: do champion pairs predict later SoloQ games better than champion strength alone? Scratch experiment, SoloQ only, no pro games touched. The pass rule was fixed before the test: 95% interval above 0.
    - Setup: 1.2M games, ridge logistic with one prior sd per block. Fit before 2026-10-13, settings chosen on 10-13 to 11-12, judged once on the last 120,536 games with weekly refits. Baseline = champion-role strength + its deviations per quarter, patch and tier group (sd 0.15 / 0.03 / 0.02 / 0.02; smaller and larger values were no better), so pairs can't win by tracking recent strength.
    - Test log loss: side only 0.69319, baseline 0.68888 (champion strength gains 43e-4). On top of that:

      | added | prior sd | gain (×1e-4) | master+ only | sd of the term (win% points) |
      |---|---|---|---|---|
      | lane counters (5 per game) | 0.08 | +12.7 [+9.5, +16.0] | +14.4 [+9.6, +19.2] | 3.0 |
      | bot + support | 0.05 | +3.6 [+2.3, +4.8] | +2.6 [+0.8, +4.4] | 1.3 |
      | both | | +16.4 [+12.9, +19.8] | +17.0 [+11.9, +22.1] | 3.2 |
      | both + all other enemy (0.05) and team (0.02) pairs | | +25.4 [+20.6, +30.2] | +27.5 [+20.4, +34.6] | 4.5 |

    - Check: with results simulated from the baseline (no pair effects) the same model loses 6.9e-4, so the gain isn't an artifact of the method.
    - Largest: Sylas over Malphite top, Kayle over Garen top, Galio over Akali mid, Rell over Nautilus sup; Lucian/Tristana/Zeri + Yuumi, Samira + Nautilus, Kalista + Renata Glasc up, Ezreal + Yuumi and Ashe + Nautilus down. Arvind: the duos look accurate (lane counters not commented on).
    - Not shown: that any of it carries over to pro games, where the same pairs learned from pro data gave nothing. Part of it may be who plays the pick (mains, duos) rather than the matchup. (It does carry over: next entry.)
  - **2026-12-22 SoloQ pairs on pro games: they carry over. First interaction term that helps.** Scratch experiment, 2024–25 only (20,245 games), 2026 unspent. The pair values come only from SoloQ; pro games learn one weight for them, on top of v1's walk-forward logit (1 = worth as much as in SoloQ). Rules fixed before running: interval by series above 0, at most 5% of shuffled-champion placebos as high, and ≥ 0.0005 gain with the weight learned on the other year.

    | pairs (from all 1.2M SoloQ games) | weight | gain, weight from the other year (×1e-4) |
    |---|---|---|
    | **lane counters + bot-sup (primary)** | **+0.77 [+0.51, +1.01]** | **+7.3 [+0.9, +14.4]** |
    | lane counters | +0.71 [+0.44, +0.97] | +6.3 [+1.0, +11.7] |
    | bot-sup | +1.08 [+0.40, +1.78] | −0.1 [−3.9, +3.6] |
    | all enemy and team pairs | +0.71 [+0.54, +0.89] | +14.8 [+6.6, +22.9] |

    - Placebo (champions trade places with similarly popular ones in their role, 300 times): mean 0.00, sd 0.16, none as high as 0.77. It isn't leftover champion strength either: with SoloQ strength as a second feature the pairs keep +0.74 [+0.47, +0.99] (strength: +0.45 [+0.22, +0.69]).
    - **Fully as-of check** (Feb–Dec 2025, 9,524 games: pairs from SoloQ before each month, weight from earlier pro months): lane + bot-sup +5.8 [+0.7, +11.0], all pairs +5.6 [−1.3, +12.4], lane + bot-sup + SoloQ strength +6.6 [+0.6, +12.7]. It grows with SoloQ volume (67k games in Feb, 453k in Dec): July–December alone gives +11.4 and +15.2.
    - Why pro data alone found nothing: a median of 4 pro games per pair, against 600–2,800 SoloQ games behind a typical lane matchup.
    - Caveats: the bot-sup part alone isn't established out of year, and the pair settings were tuned on late-2026 SoloQ (fixed in the next entry). Lane counters make the two teams' values depend on each other, so the solver's exactness arguments (additive values) stop holding once this is in the scorer. (Solved for the endgame: `endgame.solve()`.)
  - **2026-12-22 in the draft model: `draft_model --pairs 1` (`model/soloq_pairs.py`). Passes tuning, 2026 not spent yet.** SoloQ data pulled again from the server: 2,949,442 games, 2024-12-07 to 2026-12-12, ~300k per quarter in 2025. The 1.2M games of the entries above are in it unchanged (kept as `soloq_games_1199104.parquet`).
    - One learned weight on lane counters + bot-sup duos. Each pro game uses the pair table fit on SoloQ games before its month (`data/soloq_pairs/`).
    - Pair settings chosen again on SoloQ Oct–Dec 2025 only (fit on games before), so nothing from 2026 went into them: lane 0.08 and duo 0.05 win again. The champion strength sds moved a little (0.08, quarter 0.015, patch 0.03, tier 0.03); the loss is flat there.
    - Judged on 2025, fixed before running, because without SoloQ data the feature is 0 in 2024 (both years together: 0.6029 → 0.6025):

      | pro games | gain over v1 (×1e-4, by series) |
      |---|---|
      | **2025, one weight (10,042 games)** | **+6.6 [+0.2, +13.2]** |
      | 2025, separate lane and duo weights | +5.7 [−0.3, +11.9] |
      | 2025 Jan–Jun / Jul–Dec | +4.9 [−1.1, +11.2] / +9.3 [−4.9, +23.4] |
      | 2025 cross-league (1,095 games) | +34.1 [+14.8, +52.6] |

    - **Pair values aren't matched to the patch (Arvind asked; tested on SoloQ Oct–Dec 2025, weekly refits, no pro games).** Gain over no pairs (×1e-4): one value over all earlier patches +16.1 [+14.0, +18.2]; same quarter only +3.4 [+2.0, +4.7]; same patch only +0.3 [−0.4, +1.0]. Letting each pair also shift per patch or quarter doesn't help either (−0.05 to −1.2 against the single value). One patch has too few games per pair, and matchups are stable on average. Champion strength does follow the patch, in both models. Not ruled out: single champions whose matchups change after a big update.
    - Learned weight before 2026: 0.86 ± 0.23 (separate: lane 0.79 ± 0.25, duo 0.95 ± 0.56). One weight stays.
    - Not independent of the previous entry: the same 2025 pro games. The 2026 test is the real check. Keep it only if the 2026 interval by series excludes 0.
    - `draft_model test --bar` ignored the bar model's draft part, so it compared against that model's ratings only. Fixed before the 2026 run (v1 vs v1 now gives exactly 0).
    - **2026 test (run once, 2026-12-22): passes. New bar 0.5903.** 9,832 games, daily refits, `draft_model test --sigma 0.12 --revert 40 --pairs 1 --bar 0.12 40 0`:

      | | accuracy | log loss | Brier | cross-league log loss |
      |---|---|---|---|---|
      | ratings alone | 0.670 | 0.5970 | 0.2063 | 0.5662 |
      | v1 (ratings + draft) | 0.676 | 0.5914 | 0.2038 | 0.5638 |
      | **v1 + SoloQ pairs** | **0.679** | **0.5903** | **0.2033** | 0.5625 |

      Gain over v1 by series: **+0.0012 [+0.0005, +0.0019]**. Cross-league (1,055 games): +0.0013 [−0.0008, +0.0035], so the large 2025 cross-league gain didn't repeat at that size. The draft now adds 0.0067 over ratings alone, against 0.0055 for v1.
  - **2026-12-22 champion embeddings on SoloQ: clearly better there, not shown to help pro games. Not adopted.** Each champion-role gets a short vector (size 6–8); a pair is worth z_a' M z_b, with one small matrix M per role pair, so similar champions share evidence. Scratch experiment (scripts and settings kept in `data/embeddings_experiment/`, gitignored; needs a GPU PyTorch), no 2026 pro games used.
    - Fitting: plain MAP either memorizes or depends heavily on its settings. What works: an sd per vector entry (variational fit) with the shrinkage phased in, 3 runs averaged, then champion strengths and small separate pair corrections refit on top. Results then barely depend on size 6 or 8.
    - Settings chosen on SoloQ Oct–Dec 2025, tested once on 2026 SoloQ (six months, 878,944 games, fit on everything before each month). Gain over champion strength alone (×1e-4):

      | terms | gain |
      |---|---|
      | lane + duo, separate (in the model now) | +20.7 [+19.3, +22.1] |
      | lane + duo, embeddings + separate | +22.9 [+21.4, +24.3] |
      | all pairs, separate | +33.2 [+31.4, +35.0] |
      | **all pairs, embeddings + separate** | **+48.2 [+46.1, +50.2]** |

      Embeddings vs separate, all pairs: +15.0 [+13.7, +16.3], similar in every month and tier. With results simulated without pair effects they gain nothing (−5.5).
    - **Pro games (Feb–Dec 2025, 9,524 games; tables from SoloQ before each month, weight from earlier pro months; champion averages removed from the pair values).** To replace the current terms they had to beat them by ≥ 5e-4 with the interval by series above 0. They don't:

      | feature on top of v1 | weight | gain over v1 (×1e-4) | gain over lane + duo |
      |---|---|---|---|
      | lane + duo, separate (current) | 0.98 ± 0.21 | +9.9 [+2.5, +17.4] | – |
      | all pairs, embeddings + separate | 0.71 ± 0.14 | +9.5 [+2.0, +16.7] | −0.4 [−7.6, +6.8] |
      | all pairs, separate | 0.84 ± 0.17 | +8.8 [+1.0, +16.7] | −1.1 [−6.7, +4.7] |

    - Reading: the other pairs aren't worthless in pro (own weight 0.59 ± 0.19 next to lane + duo), but they carry over less, and what they add is too small to see in ~9,500 games. The interval still allows a gain of up to ~7e-4. The second half of 2025, with more SoloQ behind it, reads +4.4 [−9.3, +18.3].
    - So lane counters + bot-sup duos stay the only pair terms, and the early-draft search only has to handle those. Look again when the next pro test window is opened, since there will be more pro games and three times the SoloQ data of 2025.
- **Champion strength across sources:** shared strength + learned per-source offset (e.g. a pro offset). Pro offsets are expected to be fairly stable across patches (Azir/Kalista-type champions).
- **Presence (pick + ban rate)** is a strength signal, especially in pro. The strongest champions get banned, so their win rate when picked is a biased sample.
- **Side (blue/red)** term, varying by patch.
- **First pick** term, separate from side: through 2025 blue always had first pick, but in 2026 red had it in ~30% of games (~70%+ in LCK/LPL).
- **Pick position** is mostly absorbed by matchup terms in the completed-draft scorer. Not a priority.
- **Patch dynamics:** each champion's strength is a hidden value per patch (state-space / Kalman-style):
  - Predict: carry last patch's strength forward, shifted by patch notes. Uncertainty grows — more if the champion was changed, reset entirely on a rework.
  - Update: blend the prediction with this patch's games. Few games → trust the prediction; many games → trust the data.
- **Patch notes:** an LLM extracts structured changes (champion, ability, stat, % change, buff/nerf) → prior on the strength change. SoloQ data overrides it quickly. Testable question: does this beat a "no change" prior on day-1 predictions?
- **Item changes → champions:** exposure = how often the champion builds the item × size of the change. This measures the champion "as played", which is what outcomes reflect. Alternative: optimal-build sources (e.g. coachless.gg).

## SoloQ as a starting guess for champion strength (2026-12-23)

- SoloQ strength smoothed over patches (4-patch half-life, 2.9M games, `data/soloq_prior_experiment/`): Feb–Dec 2025, on top of the current model: +0.0002 [−0.0001, +0.0004], needed 0.0005. Rare picks, where it should help most: weight +0.28 [−0.41, +0.99], and 23% of shuffled champions reach it.
- Verdict: not adopted; 2026 not spent. Look again with more pro games to learn the weight from. Aug–Dec alone gave +0.0005 [−0.0001, +0.0012], but that split was picked afterwards.

## Completed-draft scorer requirements

- Fast and batched — search will call it millions of times.
- Takes roles as input.
- Reports data coverage/uncertainty, so search can't exploit barely-seen compositions.

## Scorer + endgame solver (2026-11-26; `strength_table.py`, `scorer.py`, `endgame.py`)

- **Strength table** per (fit cut, patch), built on draft model v1 (σ 0.12, τ 40, no presence/matchups), saved in `data/strength/<hash of games.parquet>/` (all fit caches are keyed this way since 2026-12-22: they index games and states by position, so they're invalid after an ingest). A fit takes ~5 s (+11 s setup).
  - Strength = the champion-role's state on the target patch, else its last earlier state × φ^gap (φ = e^(−1/40) per patch), else 0.
  - **sd: Laplace (curvature of the fit) restricted to the champion chains.** Game curvature Σ p(1−p) + the chain prior is tridiagonal, so the exact inverse diagonal is cheap. This ignores coupling with ratings and other champions, so it's a bit too small. Forecast variance: φ^2k·var + σ²(1 − φ^2k).
  - **sd floors around 0.07 even for champions with thousands of games**, against 0.12 for never-played. That's honest for this model: strength may drift ~0.027 per patch, so each patch's value is uncertain. So sd separates seen from unseen only weakly.
  - Coverage = training games in that role, each weighted φ^(2·patches away), i.e. the share of their information that reaches the target patch (half-life ~14 patches).
- **Scorer:**
  - With roles: 12M drafts/s. Without roles: 2.75M/s, best assignment of each team by a dynamic program over filled-role sets (5× faster than the 120 permutations).
  - Search values are strength − κ·sd, with **κ = 0 by default since 2026-12-22** (was 1, a lower confidence bound; see "Rules and defaults"). `--kappa 1` gives the old behavior.
    - The first few of each role barely change. Below them thin-data picks climb: Riven top 18th → 9th (coverage 18), Rengar jng 11th → 5th (16), Swain mid 11th → 5th (48). Arvind looked over the biggest climbers and found them fine (2026-12-22).
    - The top endgame move changes in 35% of 1,500 real decisions since 2026-08. More: Aurelion Sol 0.9 → 6.2%, Alistar 5.1 → 10.6%. Less: Ornn 13.7 → 7.3%, Bard 4.7 → 1.0%.
    - Recommendations still rest on data: in 1,200 of those decisions the lowest coverage in the role filled is 50, and 6.8% are under 100 (0.9% at κ = 1), nearly all Aurelion Sol mid (~70) and Akali top (~54).
  - **Role eligibility = coverage ≥ 5.** With "played at all", Lulu's one-off jungle game sat at the prior (0), which beat her weak support (−0.09). The solver put Lulu in the jungle and recommended Rell to her team. A champion with no role over the bar keeps its most-played role. Never-played champions may take any role. An ineligible slot costs 10 logits. Since 2026-12-22 the role must also be ≥ 5% of the champion's own pro games ("Rules and defaults").
- **Solver:**
  - `minimax()`: general, for any scorer. All legal moves at the root. Deeper, the top 4 champions per (team, role it can still fill). That's exact for additive values (a champion outside the top 4 for a role always has a better one left, which is better for the picker and denies more), and a heuristic once pairwise terms exist. ~0.6 s for S4.
  - `exact()`: additive fast path. Each team's value table over pairs of added champions, plus top-k "best remaining" lists, over all moves without pruning. ~0.07 s for S4.
  - **`solve()` (2026-12-22): exact with lane counters and bot-sup duos.** `endgame recommend` uses it; `minimax()` and `exact()` stay for additive scorers.
    - Why a new solver: with lane counters, a team's best roles depend on the enemy's roles. The rule used: the team picking last (S) settles its roles knowing the other team's, so a draft's value is F's best assignment against S's best answer. Who commits first hardly matters (over 0.25 points in 3.7% of 3,869 real 2026 drafts). Ignoring the enemy does: over 0.25 points in 29.8%, up to 8.9.
    - Checks: equals a separate brute force on 24 small random drafts, equals `exact()` with matchups off, and table + pairs equals the fitted model's draft value to 3e-16. S4 takes 0.36 s (median; 1.6 s at most), F4 0.17 s, F5/S5 under 0.01 s.
    - Effect on 1,200 real decisions (Aug–Oct 2026, results not used): the top pick stays the same in only 20–30%, and the old top pick costs 1.0–1.5 points. 86 different champions come first instead of 26. Pros' own picks rank a little higher (S4 median 33, was 42; S5 15, was 18). Less: Alistar, Ashe, Ahri, Rell. More: Blitzcrank, Swain, Zaahen, Malphite, Galio.
    - **It leans on thin data more than before:** 27% of its top picks have under 100 pro games in the role they fill and 9% under 30 (it was 7% under 100 without matchups and with the old role rule). Mostly Aurelion Sol, Swain and Yasuo mid, Sett top, Rengar jng, Morgana sup (~10). The matchup part rests on plenty of SoloQ games, the strength part on almost nothing. Hence the "low: maybe" label, and a separate "maybe good" list under the main one. Arvind finds Swain and Yasuo mid, Sett top and Rengar jng plausible as frequent last-phase picks (2026-12-22).
    - The earlier phases use matchups too since later the same day ("Early-draft search").
  - Output: top-k moves with win% under best play, drop to the next move, coverage, and the best continuation. CLI: `endgame recommend`. Before the endgame it only scores the picks so far.
- **Validation (2026, monthly fits before each month, table at each game's patch):** 9,750 games with full pick order, 39,000 endgame decisions.
  - Consistency: table scorer = `Model.predict_draft` + side to 4e-16. Pruned minimax = exact fast path to 2e-15 on 60 decisions.
  - Where the pros' actual picks rank among all legal picks (κ = 1; κ = 0 in brackets):

    | decision | top 1 | top 5 | median rank | mean regret (win-prob points) |
    |---|---|---|---|---|
    | S4 | 3.2% [2.3] | 12.8% [9.6] | 38 [53] | 4.1 [4.0] |
    | F4 | 5.9% [4.7] | 12.9% [10.1] | 40 [53] | 3.4 [3.4] |
    | F5 | 4.7% [3.1] | 17.6% [13.0] | 28 [41] | 4.4 [4.5] |
    | S5 | 4.0% [3.1] | 17.9% [14.0] | 25 [38] | 4.1 [4.2] |

    Pros agree with κ = 1 more than with κ = 0: they lean on well-known champions.
  - Rerun 2026-12-22 with today's defaults (κ = 0, `SCALE`): S4/F4/F5/S5 top 5 10.3/10.9/15.1/16.1%, median rank 48/49/33/29, mean regret 3.4/3.0/3.9/3.6 points. Consistency 3e-16, minimax vs exact 2e-15. Regret vs outcome slope 0.48 [0.05, 0.93], or 0.67 [0.21, 1.10] with rating diff, and `posterior ppc` still predicts that (0.42 and 0.67).
  - Rerun 2026-12-22 with the 5% role rule (still without matchups): S4/F4/F5/S5 top 5 11.1/11.8/17.6/18.8%, median rank 43/42/26/22, mean regret 3.9/3.7/4.5/4.4 points.
  - **Regret vs outcomes, corrected 2026-12-22: teams that deviate from the solver lose about as much as it says.** The low slopes below came from a few games, not from the model.
    - About 1–3% of real picks only fit in a role the solver forbids. The 10-logit penalty gives them 30+ points of regret (all others stay under 14), and those games swamped the regression. `outcome_check` and `posterior ppc` now leave them out; the choice uses the draft only, not the result.
    - Without them (8,800 games): slope **3.36 [2.26, 4.44]**, 4.00 [2.82, 5.32] with rating diff. If the model is right it should be 2.87 [2.02, 3.79]; at half the draft effect 1.51 [0.66, 2.30]; at none 0.05 [−0.81, 1.05]. So half strength and none are both ruled out.
    - The regrets behind the old numbers, treated the same way, go from 0.47 to 3.08 (κ = 1) and 3.22 (κ = 0).
    - In 5,281 games where one team's regret was 2+ points larger, that team won 46.2%.
    - Limits: champion strengths only (no matchups), it's about the whole endgame rather than single picks, and it says nothing on whether the very top of the tier list is right (`SCALE` covers that).
  - **Regret vs outcomes: real but ~7–10× weaker than the model claims.** _(Wrong, see the entry above. First retracted 2026-11-27 for a different reason; see "Posterior draws".)_
    - Logistic slope of the result on the regret difference: 0.43 logits per unit of win probability [0.00, 0.86], or 0.59 [0.13, 1.03] controlling for rating difference (bootstrap by series). Taken at face value, the model's own values would give ~4.
    - In the 5,994 games where one team's regret was 2+ points larger, that team won 47.1%, against the ~8 points per team-game the model claims.
    - Expected causes: the optimizer's curse (the best of ~150 noisy estimates is biased upward), no matchup/synergy terms, and pick-order bias (blind picks read low).
  - Examples (Worlds 2026):
    - Recommendations are a meta tier list plus denial: Rell, Ashe, Ornn, Qiyana, Akali, Cassiopeia show up everywhere.
    - High-presence picks are rated low: Jhin bot −0.14, Pantheon jng −0.14, Jayce top −0.13, Corki −0.13, Ambessa top −0.17.
    - TES's Pantheon (vs BLG, 10-30) ranks 105th, and their Jhin vs IG (09-17) 137th.
    - Denial shows up as intended: TES with Renekton/Syndra/Lulu is told Qiyana, which fills its jungle and takes BLG's best jungler.
  - **Not yet checked with Arvind** whether the tier list and the low ratings of Jhin, Pantheon and Jayce are plausible or a model failure. The pick-order bias above would push all of them down.

## Early-draft search (2026-11-27, `search.py`)

- **2026-12-23: phase 1 judges positions directly (`position_value`), two moves ahead. This replaces the greedy play-outs and `EXPOSED` described below.**
  - Why: one greedy play-out per move was so noisy that the win% jumped at every step (Arvind). Along the search's own best moves, steps fell from 2.1 to 0.3 points.
  - Drafts are about as good, scored by the phase-2 search: −0.30 ± 0.28 points (20 starts), −0.08 ± 0.17 with a prototype (26).
  - Tried instead: averaging 16–32 play-outs still jumped and took ~90 s per draft. Learned weights didn't beat the plain formula (−0.03 ± 0.06). Charging early picks for counters (`EXPOSED`) added nothing (−0.07 ± 0.12), so it's gone.
  - Pros against the search again (60 games from 2026): first bans median rank 8, 0.3 points of regret (1.4 before, mostly noise). First-phase picks rank 18 of about 21, 3.8 points. Phase-2 bans rank 4, 0.6 points.
- **2026-12-22: matchups in every phase (`search recommend`); the entries below describe the additive version it replaced.**
  - Endgame: `endgame.solve()`, so both tools give the same answer.
  - Phase-2 bans: searched to the end over a pool of ~40 champions. All endgames share one table of last pairs against last pairs. Search asks "can S still get at least t?", and only bans that hit the winner's plan are tried, which loses nothing. Matches brute force on 8 small drafts. On 40 real states (Aug–Oct 2026) a pool of ~59 changes the value by 0.06 points on average, 0.6 at most. Usually ~1 s, up to ~10 s with many flex picks.
  - Phase 1: one move ahead over the 20 best-looking moves, then a greedy play-out that counts lanes and duos. New: an early pick is charged half (`EXPOSED`) of what the enemy gains from its best counter.
  - Self-play (two versions draft phase 1 against each other on 4 patches with 15 random locks, both sides; scored by the phase-2 search, ± standard error, in win% points):

    | versions | gain | starts |
    |---|---|---|
    | greedy play with matchups vs the old additive search | +2.6 ± 1.0 | 24 |
    | greedy, `EXPOSED` 0.5 vs 0 | +2.1 ± 0.9 | 24 |
    | greedy, 1 vs 0.5; 1.5 vs 1 | +1.3 ± 0.8; +0.4 ± 0.4 | 24; 96 |
    | one move ahead vs greedy | +3.6 ± 0.9 | 24 |
    | **one move ahead vs the old search** | **+2.6 ± 0.8** | 24 |
    | same with `EXPOSED` 1 vs the old search | +1.1 ± 1.1 | 15 |
    | one move ahead, `EXPOSED` 1 vs 0.5 | −0.7 ± 1.1 | 14 |
    | 40 moves instead of 20; two moves ahead instead of one | −0.7 ± 1.0; +0.4 ± 1.0 | 13; 12 |

    So the simplest version stays. This measures search quality by the model's own values, not results of real games.
  - **Pros' real moves against the search, with matchups (2026-12-23; random 2026 games, monthly fits; `validate`'s logic, run in parts).** 112 games for phase 1, 41 for phase-2 bans; one pick that only fits a forbidden role left out. Regret in win% points by the model's own values [95%, by game].

    | phase | top 1 | top 5 | median rank | mean regret |
    |---|---|---|---|---|
    | phase-1 bans | 8% | 43% | 6 | 1.42 [1.30, 1.52] |
    | phase-1 picks | 2.5% | 12% | 20 (of 21) | 4.42 [4.21, 4.62] |
    | phase-2 bans | 6% | 80% | 4 | 0.50 [0.43, 0.58] |

    - Regrets are higher than the additive version's (0.47/3.24/0.29). Not a like-for-like comparison: other games, and matchups widen the values.
    - The top suggestion is far less popular than what pros do: picked or banned in 15% of the patch's games for picks (pros' own picks 36%). Most suggested first-phase picks: Poppy 14%, Ashe 13%, Dr. Mundo 7%, Xayah 6%, Akali 5%, Blitzcrank 4%.
    - **Does a high rating deliver?** All eligible 2026 picks, value as the tool uses it, rating diff + side as offset, bootstrap by series (1 = as rated, 0 = worthless): rated +0.05 or more 0.90 [0.39, 1.33] when picked in 3%+ of the previous 90 days' games (15,131 picks), 1.41 [−0.64, 3.40] when rarer (996 picks). So the tier list holds up overall and is **unproven for champions pros have mostly dropped**. Those are 39% of the top first-phase pick suggestions and 55% of the phase-2 ban ones. Champion strengths only, no matchups; when pros do pick a rare champion it's probably in a spot that suits it.
    - The low-data label doesn't catch these: it counts pro games from any patch (fading over ~14 patches), so Blitzcrank has plenty. Hence the "rare lately" label: 36% of the top first-phase pick suggestions, 29% of the ban ones, 55% of the phase-2 bans.
    - **Does pick order explain the disagreement (Arvind)? Not for the picks pros love, maybe for some the search loves.** Refit on all games with the two pick-order terms from 2026-11-27 (per role; per champion, prior sd 0.06): no strength moves more than 0.023 logits (~0.6 points).
      - Result above the rating expectation since 2024, in win% points, picked before / after the lane opponent: Ryze mid −1.8 / −3.4, Lulu −2.7 / −3.5, Jhin −2.0 / −3.2, Azir −3.5 / −2.6, Pantheon jng −2.9 / −2.2. They underperform even with the counterpick.
      - Ashe bot +3.6 / +2.8 is fine early. Blitzcrank (+9.1 / +2.7) and Akali top (+12.0 / +7.5) do well both ways, but with only 130 and 35 blind picks. The per-champion term reads both as better late (blind 0.07 vs 0.16 and 0.15 late), so their early ratings are the shakiest.
      - The strengths don't know pick order. The search does: seat order, answers, and `EXPOSED` for early picks.
    - Speed: about 0.5 games/s for phase 1 whatever the number of processes (memory-bound, 4–8 is enough); phase-2 bans take 5 s per game at the median, 105 s at worst.
  - Not done: regret vs outcome for phase 1 (~100 games are far too few).
- **Whole-draft recommendations** for whoever is on the clock. Values are minimax under the draft model: blue win logit, side + draft, equal teams, strength − κ·sd. `search recommend` takes each team's bans and picks so far in their own order ("none" = no ban) and replays the draft order from first-pick side.
  - Endgame: `endgame.minimax`, exact.
  - Phase-2 bans: exact.
  - Phase 1: shallow search.
- **Phase-2 bans (S F S F, then the endgame): exact.**
  - With additive values, a champion outside the top n per (team, open role), n = removals left (bans + picks), always has a better one left. So banning it equals not banning (PASS), and nobody ever picks it.
  - Search: alpha-beta over those candidates + PASS, memo on the available set. The leaves are the endgame on its own exact pool (top 4 per team and role), using pair-value tables computed once per decision, since picks don't change during these bans.
  - Check on 8 real 2026 states: 3 more candidates per (team, role) change no value (gap 0). 0.3–5 s per first phase-2 ban.
- **Phase 1 (bans and picks 1–6): shallow search.** Alpha-beta 2 moves deep over the 6 best candidates per move, the 20 best at the root.
  - Leaves: play greedily to the endgame, then solve the endgame exactly.
    - Greedy pick = own value (best open role given the current assignment) + denial of the opponent's best.
    - Greedy ban = the opponent's denial minus our own, ties to the opponent's most valuable.
    - Candidate bans are ordered by value to the opponent.
  - First version bug: with empty teams every denial is 0, so rollout bans fell on the alphabetically first champion (effectively passes). Fixing it cut the depth instability from 0.85 to 0.56 points.
  - Calibrated against the exact answer at phase-2 first bans (12–20 real 2026 states): the depth-2 choice gives up 0.09–0.10 win-probability points vs the exact best, and values states within ~0.3–0.5 points. Depth 3 was no better, depth 1 worse.
  - In phase 1 the rollouts are long, and state values move ~0.5 points (max 1.3) between depths 1 and 3. **Differences under ~0.5 points between phase-1 moves are noise.**
- **Validation (240 sampled 2026 games, monthly fits, `search validate`).** Pros' moves ranked among the searched moves (phase 1: the 20 best-looking + the actual; phase 2: every distinct ban):

  | phase | top 1 | top 5 | median rank | mean regret (pts) |
  |---|---|---|---|---|
  | phase-1 bans | 3.8% | 29% | 8 | 0.69 |
  | phase-1 picks | 3.8% | 10% | 21 | 3.95 |
  | phase-2 bans | 7.0% | 86% | 4 | 0.43 |

  - Rerun 2026-12-22 with today's defaults (κ = 0, `SCALE`): top 5 24/7/86%, median rank 8/21/4, mean regret 0.47/3.24/0.29 points. Calibration on 20 states: depth 2 gives up 0.01 points vs the exact best (depth 1 0.12, depth 3 0.06).
  - Bans matter little under the model: most legal bans are near-equivalent, especially in phase 2.
  - Picks cost ~4 points each by the model's count, in phase 1 as in the endgame: the same tier-list disagreement (Qiyana, Ashe, Ornn, Rell recommended over and over).
- Example (`search example`, TES vs BLG, Worlds 2026-10-30): the solver wants Qiyana, Ashe or Ornn at nearly every pick. It rates TES's Syndra, Lulu, Renekton and Pantheon and BLG's Renata, Ambessa and Kalista at 4–8 points each. TES won.
- Not done: a regret vs outcome check for phase 1 (240 games is too few), series-level fearless planning, pick-prediction pruning.

## Posterior draws (2026-11-27, `posterior.py`)

- **What:** 64 draws per monthly 2026 fit from the full Laplace posterior N(MAP, H⁻¹) over all 182k parameters (ratings, lanes, champions, side, off-role weights), not just each champion chain. Perturbation sampling: b = A'(√(p(1−p))·e) + Σ M'(√w·e) + √ridge·e has covariance H, so H⁻¹b is an exact draw. That's one batched preconditioned CG solve, ~1.5–2.5 s per draw, ~2.5 min per cut. Saved as deviations from the cached fit in `draws_<cut>.npz`, next to the fits. Table draws forecast to the target patch like the table, plus forecast noise and off-role weight draws.
- **The table's sd was nearly right** (cut 2026-10-01, patch 16.20). Draw sd / table sd has a median of 1.01–1.03 in every coverage band (300+: 0.084 vs 0.081). Correlations between well-covered champion-roles average +0.006, no bigger than sampling noise. Coupling with ratings and other champions adds ~2%.
- **Posterior predictive check of the regret–outcome slope.** Outcomes for 2026 were simulated from the model itself (truth = walk-forward rating diff + side + the actual draft's strength), and the same regression was rerun on the same κ = 1 endgame regrets, 64 simulated seasons each:

  | truth | slope (alone) | with rating diff |
  |---|---|---|
  | **observed** | **0.47** | **0.65** |
  | MAP draft × 1 | 0.41 [0.03, 0.78] | 0.66 [0.15, 1.16] |
  | each posterior draw | 0.43 [0.10, 0.82] | 0.69 [0.24, 1.20] |
  | MAP draft × 0.5 | 0.18 [−0.14, 0.49] | 0.35 [−0.10, 0.78] |
  | MAP draft × 0.25 | 0.07 [−0.21, 0.36] | 0.20 [−0.19, 0.60] |
  | no draft effect | −0.12 [−0.46, 0.17] | −0.06 [−0.53, 0.34] |

  - _(Corrected 2026-12-22: the table and the two bullets below are superseded. The low slope wasn't attenuation by design but a few games with a penalized pick. Without them the observed slope is 3.36 where the model predicts 2.87, and ×0.5 is ruled out; see "Scorer + endgame solver".)_
  - **This retracts "regret is 6–10× weaker than the model claims."** "~4" was the wrong reference. A model that is exactly right produces the observed slope. The regression is attenuated by design: in zero-sum play the regret difference telescopes to (value of the final draft − minimax value at S4). That leaves out the first six picks, and its "best possible" part never gets played, so it carries little of the outcome.
  - The test is weak. It fits a draft effect at full model scale best, and only barely rules out zero. It can't separate ×0.5 from ×1. It says nothing either way about the tier list (Jhin, Pantheon and the rest).
- **The optimizer's curse doesn't change decisions here.** Strengths are posterior means (already shrunk), and the draft logit is additive. So any fixed line's expected value over the posterior equals its value at the MAP, and "best on average across draws" is minimax at κ = 0. A curse would need a wrong prior or a wrong model, not noise the posterior already knows about. κ > 0 is risk aversion, not a bias fix. The real test of the top of the list is still the next-patch check (do top-rated champion-roles deliver on later patches?).
- Not built: per-recommendation "P(this pick really beats that one)" from the draws (the infrastructure is there).

## Next-patch check (2026-11-27, `next_patch.py`)

- **Question:** do the table's extremes deliver in games the fit never saw? For each 2026 month, take the table from the fit before the month on each game's patch (κ = 0, off-role included). Regress the result with walk-forward rating diff + side as a fixed offset, with one coefficient per strength bucket on blue − red summed strength. 1 = right on average, 0 = worthless; bootstrap by series. 9,828 games, all of 2026.

  | picks with predicted strength | picks | mean | coefficient [95%] |
  |---|---|---|---|
  | all | 98,280 | −0.007 | 0.88 [0.69, 1.09] |
  | < −0.08 | 17,352 | −0.125 | 1.11 [0.77, 1.45] |
  | −0.08 to −0.03 | 18,372 | −0.053 | 1.42 [0.58, 2.19] |
  | −0.03 to +0.03 | 31,722 | 0.000 | (no information: strengths ≈ 0) |
  | +0.03 to +0.08 | 17,517 | +0.053 | 0.81 [−0.06, 1.61] |
  | > +0.08 | 13,317 | +0.117 | **0.52 [0.11, 0.92]** |
  | top 5 eligible of the role (solver's favourites) | 18,502 | +0.104 | 0.70 [0.33, 1.06] |
  | the rest | 79,778 | −0.032 | 1.00 [0.74, 1.29] |

  - Split at 0: below 1.16 [0.81, 1.50], above 0.55 [0.16, 0.95]; the difference is −0.6 [−1.25, 0.00], 2.6% of resamples ≥ 0.
  - Patches with no games before the fit (6,458 games, pure forecast) look the same: > +0.08 → 0.58 [0.08, 1.17], < −0.08 → 1.27 [0.86, 1.70].
- **Reading:** the bottom of the tier list holds up. Champion-roles rated weak (Jhin bot, Pantheon jng, Jayce top type) really lose about as much as predicted in later games. **The top is overstated by about half**: picks rated +0.08 or more deliver ~0.5× their strength. The solver's favourites are exactly that top, so its recommendations are inflated roughly 2× in value, though still positive.
- **Not plain noise.** A posterior the model already knows about would shrink both tails alike (see "Posterior draws"), and the shortfall is one-sided. Candidates, untested:
  - selection: a strong champion gets through bans mainly when the opponent is ready for it (counter, comp);
  - the Gaussian prior is wrong in shape: strong outliers are rarer than weak ones;
  - patch nerfs hit the strong champions, and τ = 40 carries their old strength.
- **It replicates on 2024–25** (`--period tune`: 24 monthly fits, 20,233 games, weekly walk-forward ratings as the offset), a little milder:
  - all picks 0.93 [0.81, 1.07];
  - below 0: 1.13 [0.86, 1.40];
  - above 0: 0.75 [0.48, 1.01];
  - > +0.08: 0.73 [0.47, 0.99];
  - top 5 of role: 0.76 [0.55, 0.98], the rest 1.08 [0.89, 1.28];
  - pure-forecast patches: > +0.08 → 0.65 [0.32, 1.00], < −0.08 → 1.09 [0.73, 1.44].

  So in both periods the top delivers ~0.5–0.75× and the bottom ~1.1×. The tuning years now have their own fits (`fit_2024-*`, `fit_2025-*`), so a fix can be tuned there.
- **The 2026 test set was spent on this as a diagnostic.** Any fix (shrinking positive strengths, an asymmetric prior, a nerf-aware forecast) has to be tuned on 2024–25, which needs monthly fits and tables for those years first.

## Strength recalibration (2026-11-27, `next_patch.py --period tune`, `scorer.SCALE`)

- Builds on "Next-patch check" (the shortfall replicates on 2024–25: below 0 ×1.13, above 0 ×0.75). Pure-forecast patches are no worse than patches already in the fit, so patch nerfs don't look like the main cause (causes: `top_causes.py`, see "Causes of the top-end shortfall": none of prior shape, staleness or lane counterpicks explains it, so this scale stays).
- **Fix: a sign-dependent scale learned on 2024–25.** The strength becomes ×1.13 below 0 and ×0.75 above, before κ·sd (`scorer.SCALE`, the default in every Scorer). It's a two-weight logistic fit on the 2024–25 next-month games with the same offset.
  - 2026 log loss, offset + draft: raw table 0.59797, scaled 0.59775 (2026's own best fit: 0.59769). The gain of +0.0002 [−0.00005, +0.0005] by series (5% of resamples ≤ 0) is prediction-neutral. The point is honest tool values, not prediction.
  - Tool effect on 300 sampled 2026 endgame decisions (κ = 1): the top move changes in 10%, always to one of the raw top 5. The gap between the best and fifth move shrinks from 1.3 to 1.1 points.
  - It stays additive, so the solvers' exactness arguments still hold. The consistency check and the posterior predictive check use `scale=(1, 1)`, since they compare against the raw model.
  - The first tables in the solver sections are raw (no scale, κ = 1); the 2026-12-22 reruns there use the scale. The asymmetric prior as a structural alternative is untried.

## Causes of the top-end shortfall (2026-11-27, `top_causes.py`)

- Three candidate causes, each with its own predicted pattern. Each split gets separate coefficients for positive and negative picks; 2024–25 only, offset and bootstrap as in "Next-patch check". Coverage terciles of positive picks: 551 and 1,286 recency-weighted games.

  | cause | prediction | positive picks: coefficient [95%] | verdict |
  |---|---|---|---|
  | prior shape (Gaussian under-shrinks rare strong outliers) | shortfall in thin data, ~1 when well covered | low coverage 0.85 [0.45, 1.29], mid 0.78 [0.34, 1.16], **high 0.70 [0.39, 1.02]** | **not supported.** It's the reverse of the prediction (high − low −0.18 [−0.63, 0.26]) |
  | stale strength (nerfs, τ = 40 memory) | grows with patches past the fit | same patch 0.82 [0.41, 1.25], 1 on 0.63 [0.26, 1.00], 2+ on 0.87 [0.24, 1.47] | **not supported**: no trend |
  | selection (strong pick let through, then countered) | shortfall in picks whose lane opponent came later | **counterpicked 0.63 [0.32, 0.94]**, had the counter 0.83 [0.51, 1.16] | right direction, **not significant**: difference −0.20 [−0.57, 0.21], 14% of resamples ≥ 0 |

  - Negative picks are ~1.0–1.2 in every split; no split moves them.
- **Reading:** none of the three explains the shortfall. It is about the same in every slice. If anything it's worst for the best-known strong picks (high coverage, counterpicked), which fits "opponents prepare for known strong champions" better than estimation noise. It also matches the earlier presence result: popular champions don't win more once team strength is in. Two candidates are left, neither testable here:
  - draft-context selection beyond the lane counter (comps, bans aimed at the pick);
  - strong ratings being partly "who picked it" confounding the ratings don't absorb.
- **Consequence:** no structural fix is indicated, so the sign-dependent scale ("Strength recalibration") stays as the treatment. The test has little power, since each coefficient's interval is ±0.3–0.4. An effect half the size of the shortfall would go undetected.

## Evaluation

- Always split by time: train on patches ≤ N, test on patch N+1. Never random splits (they leak across patches).
- **The 2026 test window is closed (2026-12-22): 2026-01-01 up to `baseline.TEST_END` = 2026-10-31.** It was open-ended, so newly ingested games would have changed what 0.5914 refers to. The date keeps the 9,828 games behind every number in these notes up to then. Games from 2026-10-31 on are the next, untouched test set.
  - **2026-12-22 ingest:** +123 games (37 Worlds, 35 LAS, 18 LCP, 18 HLL, 15 AL), 4 of them inside the window, so it's now 9,832. A full daily refit gives the same bar: 0.5914, ratings alone 0.5970, gain +0.0055 [+0.0037, +0.0074] by series. The raw file also corrected ~20 old player entries and one top/bot swap. The old table is kept as `data/processed/games_6674a55674.parquet`, since the old caches only fit it.
  - Champion strengths barely moved (mean change 0.004 logits, correlation 0.99).
- Metrics: accuracy, log loss, Brier score, calibration plots.
- Success ladder:
  1. Ratings + side baseline, well calibrated.
  2. Adding the draft improves log loss over that baseline on held-out future patches.
  3. Equal-teams draft-only model beats "always pick blue" on held-out pro games.
  4. Stretch: compare against post-draft betting odds.
- **Baseline result (2026-10-30)** — `python -m draft_analysis.ratings.baseline`. Player Elo (K=48, picked on 2024–25) + side + first pick, logistic regression refit monthly, tested on all 9,828 games of 2026:

  | model | accuracy | log loss | Brier |
  |---|---|---|---|
  | coin flip | — | 0.6931 | 0.2500 |
  | side + first pick | 0.535 | 0.6909 | 0.2489 |
  | ratings + side + first pick | **0.649** | **0.6184** | **0.2150** |

  - Blue side wins 53.1–53.5% every year, regardless of who had first pick. First pick's coefficient is ~0, even after 2026 separated it from side.
  - Calibration is good at the extremes; slightly overconfident in the 40–60% range (worst bucket: predicted 43%, actual 38%).
  - Known limits: everyone starts at 1500, so leagues are only linked through international events; no rating decay between seasons.
  - Elo bar: log loss 0.6184 on 2026. **Superseded (2026-11-26) by joint ratings with lane stats: 0.5969 overall, 0.5655 cross-league.** That's the number the draft model has to beat.
- Expectation: most drafts land near 50/50 and a single pick moves things by a few %. The value is in ranking picks, not big swings.

## Build order

1. Pro data ingest + ratings/side baseline.
2. Interpretable draft model on top (champion-per-role + side + ratings + a few pairwise terms). Measure lift over the baseline.
3. High-elo SoloQ data as priors.
4. Patch-to-patch strength tracking.
5. Exact endgame solver for the second pick phase. (Built 2026-11-26 on v1; see "Scorer + endgame solver".)
6. Incomplete-draft evaluation + early-draft search (with generic pruning). (Built 2026-11-27: exact phase-2 bans, shallow search with greedy rollouts in phase 1; see "Early-draft search".)
7. Patch-note priors.

## Later / out of scope for now

- Optimal build discovery (item win rates are confounded; never-built combos can't be discovered from outcome data — would need a simulator).
- Team-aware evaluation mode.
- Series-level fearless planning.
- Betting.
- Alternatives from the 2026-11-27 overview, decided not to build for now:
  - **Neural draft model:** only with millions of SoloQ games; pro data memorizes.
  - **Kalman-style online updates:** they buy speed only, and a fresh table fit takes ~15 s, fast enough for a live tool.
  - **Betting-odds benchmark:** blocked, no free bulk data.
    - OddsPortal has per-match pre-match odds, with no download. Those test ratings, not drafts.
    - Post-draft odds exist only in paid feeds (PandaScore, OddsPapi, odds-api.io).
  - **Expectimax against a generic pro-behaviour model:** declined by Arvind (2026-11-27). Minimax only (core decision 3).

## Open questions

- Verify current fearless draft usage across leagues and events. Oracle's Elixir has no fearless flag or series id — infer per league/season, or from series (no repeated champions across a series' games).
- Live draft input: manual entry for v1? Which live feed later?
- Default "equal teams" level — average tier-1 pro?
- Role assignment at a completed draft: each team's best assignment vs. inferred from each champion's usual roles.
- Confirm what the Riot API records about SoloQ pick order.
- Player renames: ratings key on Oracle's Elixir player ids (only 1 of 5,789 ids shows two names, a capitalization change; 128 names are shared by different ids, so names alone would merge people). Unconfirmed whether OE keeps the id when a player renames — if not, that player restarts at the default rating. ~1% of player slots have no id and fall back to name.

## Environment

- Ryzen 7 7800X3D (8c/16t), 15 GB RAM visible to WSL, RTX 4070 Super 12 GB, ~870 GB free disk.
- Python 3.12; PyTorch not installed yet.
- Local compute is sufficient for the foreseeable future. Cloud budget up to ~$100/month if ever needed.
- Learning path: scikit-learn logistic regression first; PyTorch later for embeddings/neural scorers.
