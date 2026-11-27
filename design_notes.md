# League Draft Analysis — Design Notes

_Last updated: 2026-11-26. Living document from the initial brainstorm. Original idea: `initial.md`._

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

## Data

- Candidate sources: Oracle's Elixir (pro CSVs), Leaguepedia (Cargo query API, includes draft order), gol.gg; Riot API (match-v5) for SoloQ.
- Include everything: tier-1 leagues, ERLs/tier 2, international events, single-game and fearless formats, high-elo SoloQ across regions.
- Store full detail at ingest even if v1 ignores it: full pick/ban order, side, patch, league, date, players, roles, game number in series, fearless flag. Re-scraping is the expensive part.
- SoloQ limitations: player pick order isn't recorded (to verify), bans are simultaneous, roles are fixed before the draft. So SoloQ teaches composition value, not draft sequencing.
- SoloQ collection is bottlenecked by the API rate limit, not compute. Possibly a ~$5/month server for 24/7 collection.
- **Ingested so far:** Oracle's Elixir 2016–2026 → `data/processed/games.parquet`, one row per game (100,298 games). Draft order = each team's picks/bans in order + `first_pick_side`. ~92% of games have full pick order (most gaps are in 2016 and 2023); the rest still have champions per role.
- Oracle's Elixir quirks:
  - `year` is the competition season (fall qualifiers count toward the next year) — stored as `season`. Use `date` for anything time-based.
  - Patch must be read as a string ("13.10" ≠ "13.01").
  - `MISSING` player placeholder (one shared fake id) → stored as empty.
  - A few self-contradictory games (remakes, pick lists from another game, banned-and-picked) are dropped at ingest.
  - Anonymous Google Drive downloads hit a "too many downloads" quota; download in the browser and put files in `data/raw/oracles_elixir/`.

## Modeling

- **Team/player strength:** player-level ratings; team strength = average of its 5 players. Handles roster changes. Rookies start at a league-tier prior. Can be fit jointly with champion terms in one regression.
- **Global player ratings (built 2026-10-30, `python -m draft_analysis.levels`):** global rating = (player's Elo − their home league's average that year) + league level. Rules:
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
- **Lane-stat ratings (`python -m draft_analysis.stat_ratings`) — passes the tier-2 rule.** Rules:
  1. Each player-game: gold, XP and CS differences at 15 minutes vs the direct lane opponent, each standardized within role, averaged.
  2. Player score = recency-weighted (1-year half-life) average over domestic games only, shrunk toward 0 for few games (n / (n + 20)).
  3. Leagues placed only by lane matchups at Worlds/MSI/First Stand/EWC. Other cross-league events (regional cups, academy/collegiate events) are ignored: they made LCKC and NA academy leagues rate above LCK.
  4. A league gets a global placement only if it has had 100+ international lane matchups in the last two years. Otherwise PCS/LJL (tier 2 since 2025) kept their tier-1-era level.
  - Result: league order LCK 0, LPL −0.09, LCS −0.21, LEC −0.23, LCP −0.35, CBLOL −0.46. Top 10: Chovy, Knight, Bin, TheShy, Keria, Scout, Kiin, Lucid, Peyz, Zeus. Within-LCK role tops: Kiin/Zeus, Lucid/Canyon/Kanavi, Chovy/Scout, Peyz/Smash/Ruler, Keria/Career/Delight.
  - Caveats: the tier-2 rule is passed partly by construction (tier-2 leagues get no global placement, only within-league ranks). Lane stats measure the first 15 minutes only (Faker isn't top 25), and they're champion-dependent (lane bullies inflate them). Not yet tested as a prediction feature.
  - Tried and dropped: a joint regression (league offsets + player skills) — tier-2 leagues came out as strong as their tier 1, because career growth and weak transfer links confounded it.
  - Not yet: league levels are fit on all data (fine for rankings, leaks for prediction). Using them in the baseline needs a walk-forward fit. Levels are one number per league, not per year.
- **Joint ("whole-history") ratings (2026-11-26, `python -m draft_analysis.joint_ratings [--no-lanes]`) — big prediction win, but individual rankings still fail the rules, and the data can't fix them.** Instead of one update per game (Elo), every game is fit at once, so cross-league games, transfers and a rookie's later results inform all ratings on one scale. Fit by MAP (the most likely ratings given the games and the priors), refit every day in the test period on earlier days only. Rules:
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

## Completed-draft scorer requirements

- Fast and batched — search will call it millions of times.
- Takes roles as input.
- Reports data coverage/uncertainty, so search can't exploit barely-seen compositions.

## Evaluation

- Always split by time: train on patches ≤ N, test on patch N+1. Never random splits (they leak across patches).
- Metrics: accuracy, log loss, Brier score, calibration plots.
- Success ladder:
  1. Ratings + side baseline, well calibrated.
  2. Adding the draft improves log loss over that baseline on held-out future patches.
  3. Equal-teams draft-only model beats "always pick blue" on held-out pro games.
  4. Stretch: compare against post-draft betting odds.
- **Baseline result (2026-10-30)** — `python -m draft_analysis.baseline`. Player Elo (K=48, picked on 2024–25) + side + first pick, logistic regression refit monthly, tested on all 9,828 games of 2026:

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
5. Exact endgame solver for the second pick phase.
6. Incomplete-draft evaluation + early-draft search (with generic pruning).
7. Patch-note priors.

## Later / out of scope for now

- Optimal build discovery (item win rates are confounded; never-built combos can't be discovered from outcome data — would need a simulator).
- Team-aware evaluation mode.
- Series-level fearless planning.
- Betting.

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
