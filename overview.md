# League Draft Analysis: overview and evaluation

_Written 2026-11-27, at commit `8b47410`._

This is a snapshot of the whole project: what exists, why it is built the way it is, what was tried, and how good it is. Numbers come from `design_notes.md` (cited as notes "Section"), module docstrings, and `git log`. I ran four things myself, all read-only and on cached files:
- `search example` (the TES vs BLG walkthrough in §5.2);
- a calibration table for the draft model from the cached 2026 walk-forward run (§5.1);
- a summary of the strength table for patch 16.20 (§5.2);
- `soloq status` plus the crawl log (§3.11).

Each place that uses one of these says so.

---

## 0. Terms used throughout

Each term is also explained where it first comes up. This table is for looking back.

| term | meaning here |
|---|---|
| **logit** | log-odds, log(p / (1 − p)). The model adds effects in logits. Near 50%, **0.04 logits ≈ 1 point of win probability**. 1 logit = 174 Elo points. |
| **log loss** | average penalty −log(predicted probability of what happened). Lower is better. A coin flip scores 0.6931. Primary metric. |
| **Brier score** | mean squared error of the probability. Lower is better; a coin flip scores 0.25. |
| **accuracy** | share of games where the favourite won. |
| **calibration** | whether "60%" games are won 60% of the time. |
| **walk-forward** | train only on games before a date and predict after it, then move the date forward. No look-ahead. |
| **recalibration** | a small logistic regression refit each month on earlier months, mapping the model's logit to a probability. It fixes scale, and it's where first pick enters. |
| **MAP** | maximum a posteriori: the single most likely parameter values given the games and the priors. Ridge regression is the simplest case. |
| **prior / prior sd** | how far a parameter is allowed to move from its default before data pushes it. Here prior sds are tuned on 2024–25, never set by hand. |
| **Laplace approximation** | uncertainty from the curvature of the fit at its best point. Sharp peak = well determined. Cheap, but it assumes a bell shape. |
| **Ornstein–Uhlenbeck (OU)** | a random walk with a pull back toward a mean. Two numbers: the long-run spread σ and a time constant τ, the time to forget about two-thirds of a deviation. |
| **paired bootstrap** | resample test games (or whole series) 2,000 times and recompute model A's log loss minus model B's. That gives an interval for the gain. |
| **minimax** | best play by both sides: each side picks the move that is best assuming the other side then plays best. |
| **alpha-beta** | minimax that skips lines which can't change the answer. Same result, less work. |
| **regret** | how much win probability a move gives up compared with the best move, both valued under best play afterwards. |
| **optimizer's curse** | when you pick the best of many noisy estimates, the winner's estimate is biased upward, because it probably won partly on noise. |

---

## 1. One-page summary

- **What it does.** It takes a pro draft and gives a win probability that ignores who is playing. From any point in a live draft it recommends bans and picks by searching for best play by both sides.
- **Prediction works, modestly.** The draft model adds **0.0055 log loss** over the best ratings-only model on 2026 games: 0.5969 → 0.5914, 95% interval [0.0036, 0.0074]. That is clearly real and clearly small, in line with the project's own expectation that "a single pick moves a few percent".
- **The search code is exact where it claims to be.** Two endgame solvers agree to 1e-15. Phase-2 bans were checked against wider candidate sets and the gap was 0. The scorer reproduces the model to 4e-16. Every evaluation is walk-forward.
- **The tool's recommendations are not yet trustworthy as advice.** Deviating from the solver costs, by the model's own count, about 4 points per pick. In real outcomes it costs **~6–10× less** than that.
- **Why the recommendations look the way they do.** They amount to "the patch's tier list plus denial": Rell, Ashe, Ornn, Qiyana everywhere. On patch 16.20 the model's uncertainty about a single champion-role (median sd 0.098 logits) is *larger* than the spread of its estimates across well-played champion-roles (sd 0.069). The model knows roughly a third of what there is to know about any one champion-role on a given patch, so the top of its list is partly noise.
- **Pro data has run out of signal for anything beyond single champions.** Presence, counters, synergy pairs, embeddings, pick order and reworks all gave no held-out gain. SoloQ volume is the planned fix. Collection is running, but nothing has been evaluated on it yet.

---

## 2. Goal and core decisions

The goal (notes "Goal"): estimate the win probability of a pro draft, then build a chess-engine-like draft analyzer. It's for fun, but it should actually work well.

The core decisions below came out of the initial brainstorm (`initial.md`, Arvind's idea, refined with the assistant). They are recorded as "don't re-litigate without the user" in `CLAUDE.md`, so they are Arvind's calls.

### 2.1 Player-invariant draft evaluation

- **Meaning.** Draft X vs draft Y gets one number, whoever plays it.
- **In practice.** Team strength is a term in the *training* model, so "good teams pick X" doesn't inflate X. At evaluation both teams are set equal, and only side + draft count (`scorer.py`).
- **Why.** The question is "is this a good draft", not "will T1 win". Team-specific advice would also need far more data per team than exists.
- **What it costs:**
  - **No champion pools or comfort.** A recommendation can be unplayable for the actual player. In pro play comfort is real, and Arvind's own prior is that pros sometimes pick weak meta champions they're good at.
  - **No player × champion mastery.** The ratings control for *team* strength only (mean of 5 players). A champion that one star player wins with still looks strong. Fitting champions jointly with ratings fixes the "good teams pick X" part, not the "Faker's Azir" part.
  - **The "equal at which level" parameter (notes "Core decisions" 1, open question "Default equal-teams level") is moot for now.** The model is additive in logits, so equal teams cancel at any level. It only matters if team strength and champion value ever interact, e.g. "hard champions are worth more for strong teams". _(My observation; the notes don't say this.)_

### 2.2 "Tablebase + search"

- **Meaning.** A fast scorer for *completed* drafts, plus search over incomplete ones, like a chess engine with an exact endgame tablebase.
- **Why.** After the phase-2 bans the rest (S4, F4+F5, S5; F = first-pick team, S = the other) is small enough to solve exactly (notes "Core decisions" 3). Before that, search with a cheap evaluation.
- **Cost.** Every value is only as good as the completed-draft scorer. Search amplifies scorer errors, because it actively looks for the drafts the scorer likes most. This is exactly what shows up in §5.2.

### 2.3 Minimax as the target

- **Meaning.** Recommendations assume the opponent replies with its best move *under our model*.
- **Why.** It's consistent with player invariance: no "what would this team do" model. A generic pick-prediction model may be used for pruning only.
- **Cost:**
  - It's pessimistic about opponents who don't play best. It also assumes the opponent shares our evaluation.
  - With an additive scorer, minimax reduces mostly to "take the best available and deny the opponent's best". The search is right, but it can't produce anything more strategic than the scorer knows.

### 2.4 Fearless lock-outs count as bans

- **Meaning.** A champion used earlier in a fearless series is simply unavailable. The single-game scorer is unchanged.
- **Why.** It's simple, and it's correct for one game.
- **Cost.** There's no series planning, e.g. "don't burn Azir in game 1". This is listed as a later extension.

### 2.5 All weights are learned

- **Meaning.** Humans choose structure (which terms exist). Every weight and every prior sd comes from data or from tuning on 2024–25 walk-forward log loss.
- **Why.** Hand weights encode guesses, and the project wants to show only what the data shows. Arvind's framing on the off-role term was the same: "show only what the data demonstrates".
- **Cost.** Where data is thin, the structure choices and their tuned priors do all the work. There are also a few hand-set constants in the *tool* layer, not the model, that this rule doesn't cover:
  - κ = 1, the lower-confidence-bound multiplier;
  - coverage ≥ 5 for role eligibility;
  - the role-share bin edges;
  - the 10-logit ineligible-slot penalty.

  None of them were tuned against outcomes (§6).

### 2.6 Two smaller structural decisions (notes "Core decisions" 5–6)

- **Flex picks:** a pick commits a champion, and its role is settled at the end by each team's best assignment.
- **Reworks:** a reworked champion is treated as a new identity. Built as chain cuts, but off by default (§3.7).

---

## 3. The pipeline, in build order

The `git log` order is ingest → Elo baseline, levels, transfers and lane-stat ratings (2026-10-30) → joint ratings → draft model v1 → SoloQ collector → scorer + endgame → early-draft search (2026-11-26/27).

### 3.1 Data ingest (`ingest.py`, `download.py`)

**What it does.** It turns Oracle's Elixir's 12 rows per game into one row per game with the full draft: bans and picks in each team's order, first-pick side, champion/player/player id per role, league, date, patch and game number. That's **100,298 games from 2016–2026** (notes "Data").

**Choices and why:**
- **Draft order is rebuilt from `first_pick_side`, not side.** In 2026, red had first pick in ~30% of games (70%+ in LCK/LPL).
- **Patch is stored as a string.** "13.10" ≠ "13.01".
- **`season` and `date` are kept apart.** Oracle's Elixir's "year" is the competition season; `date` is used for anything time-based.
- **Players are keyed by player id.** 128 names are shared by different people.
- **Self-contradictory games are dropped.** That covers remakes, pick lists copied from another game, and champions both banned and picked.

**Limits:**
- ~8% of games have no pick order (mostly 2016 and 2023). Champions per role are always present.
- There's no fearless flag and no series id; both are inferred (§3.6).
- It's unconfirmed whether a renamed player keeps their id (notes "Open questions").

### 3.2 Elo baseline (`ratings.py`, `baseline.py`)

**What it does.** Plain player Elo. A team's rating is the mean of its 5 players, and each game moves every player on a team by the same amount. Its output feeds a monthly-refit logistic regression with side + first pick.

**Model.** P(blue) = sigmoid(b₀ + b₁·(R_blue − R_red)/100 + b₂·first_pick), fit walk-forward. K = 48 was chosen on 2024–25 (`baseline.choose_k`).

**Result (2026, 9,828 games).** Log loss **0.6184**, accuracy 64.9%, Brier 0.2150.
- Calibration is good at the extremes and slightly overconfident in the middle: the 43% bucket won 38% (notes "Evaluation").
- Blue wins 53.1–53.5% every year. First pick is ~0 once side is known.

**Tried and dropped (notes "Modeling"):**

| variant | 2026 log loss | problem |
|---|---|---|
| OpenSkill (per-player uncertainty, newcomers at league average) | 0.6254 | worse rankings: Faker #25, Chovy #18, a 71-game player at #14 |
| Elo with newcomers at league average | 0.6244 | Chovy rises to #1, but Thayger (LFL) still top 10 |
| two-pass Elo with league-adjusted cross-league expectations | not recorded | worse league table (LCKC above LEC), Thayger #8 |

**Known flaws.** These are why joint ratings were built:
- Separate leagues drift apart as separate pools. Galions was "expected" to beat T1 Academy 70–79%.
- Rookies start at 1500 while the LCK average is ~2019, so veterans on teams with rookies farm points (Cuzz +588 over 2024–25 at ~.500).

### 3.3 League levels and transfers (`leagues.py`, `transfers.py`, `levels.py`)

**What it does.** Makes Elo comparable across leagues: global rating = (player Elo − their league's average that year) + league level. Levels are fit from two kinds of evidence:
- international games, with recent games weighted more (2-year half-life);
- players moving between leagues, measured by the change in their league-relative rating minus the regression to the mean that similar non-movers show. Only used when one of the two leagues is below tier 1.

**Result.** LCK 0, LPL −111, LEC −158, LCS −229, LCKC −269, LFL −290, …
- Promotions and demotions agree (LCKC↔LCK ≈ 265, LFL↔LEC ≈ 155).
- **Arvind's rule: a tier-2 player near the top 10 disqualifies a ranking.** This fails it, with Thayger at #9.

**Status.** Used for rankings only. It's fit on all data, so it would leak into predictions. It was superseded by joint ratings, which place leagues inside a walk-forward fit. `leagues.py` (home league, renamed-league lineage, tier-1 detection) is still used everywhere.

### 3.4 Lane-stat ratings (`stat_ratings.py`)

**What it does.** Rates players from gold, XP and CS difference at 15 minutes against the direct lane opponent, standardized within role.
- Domestic games only, 1-year half-life, shrunk toward 0 with n/(n+20).
- Leagues are placed only by lane matchups at Worlds/MSI/First Stand/EWC.

**Result.** It passes the tier-2 rule: Chovy, Knight, Bin, TheShy, Keria, … at the top. But it passes partly by construction, since tier-2 leagues get no global placement.
- It only sees the first 15 minutes (Faker isn't in the top 25).
- It favours lane bullies.
- **Tried and dropped:** a joint regression of league offsets + player skills put tier-2 leagues as high as their tier 1, because career growth and weak transfer links confounded it.

**Status.** Not a prediction feature on its own. It showed that lane stats are the only data that separates teammates, which led to their use inside joint ratings.

### 3.5 Joint ("whole-history") ratings (`joint_ratings.py`)

**What it does.** Fits every player's skill over their whole career from all games at once. A cross-league game, a transfer, or a rookie's later results all inform every rating on one scale. This is the same family as Whole-History Rating (Coulom 2008); the notes don't name it.

**Model** (notes "Joint ratings"; constants in `joint_ratings.py:48`):

```
skill[player, month] − debut_league_avg[player]  ~  OU process (time constant 120 months, spread 2.5 logits ≈ 430 Elo)
debut_league_avg ~ learned per league (rookie spread 1.8 logits); changing league adds extra drift (sd 0.3)
team strength = mean of the 5 players' skills
logit P(blue wins) = side + team_blue − team_red
lane score (gold/XP/CS @15, scaled within role) = a_role · ((skill + style) − (opp skill + opp style))
                                                   + champ_lane[champion, role, year] − champ_lane[opp…] + noise
```

- **Fit.** MAP, solved by Newton steps with conjugate gradient (an iterative linear solver).
- **Walk-forward.** Refit daily in the test period, on earlier days only, in 8 processes.
- **Lane coefficients.** a_role ≈ 0.11–0.13 per logit (0.07 for supports), regressed on pre-2024 games, so they don't leak into tuning or test.

**Key choices and evidence:**

| choice | evidence | who |
|---|---|---|
| OU instead of a plain random walk | 2024–25 tuning 0.6198 vs 0.6220. With a random walk the longest-tenured star absorbed the team's success (Faker +200 over #2) | tuning |
| lane stats in (model B) | 2026: 0.5969 vs 0.6073 wins-only; cross-league 0.5655 vs 0.5777 | **Arvind** chose B for the draft model |
| champion × role × year lane term | prediction-neutral (2024–25 0.6093 → 0.6083). Removes real contamination: rating change vs pool's lane strength correlates −0.35, typical 41 points, up to ~200 (farm junglers) | added for correctness |
| rankings within role only | role levels are *not identified* (every team fields one per role) | **Arvind**: rankings, if shown, by role and probably by league |

**Results (2026).**

| model | log loss | cross-league |
|---|---|---|
| Elo | 0.6184 | 0.6131 |
| joint, wins only | 0.6073 | 0.5777 |
| joint + lanes (B) | **0.5969** | **0.5655** |

- Accuracy 67.0%, Brier 0.2063.
- The gain holds in every slice: tier-1 internationals 0.652 → 0.605, tier-1 vs others 0.648 → 0.602, same-league 0.619 → 0.600. These B slices come from a run with slightly different lane coefficients (overall 0.5964).
- League table: LCK 0, LPL −104, LEC −226, LCS −304, LCKC −320, LCP −375, CBLOL −433, LFL −445. Every tier-2 league is below its tier 1.

**Tried and dropped:**
- **"Teammates are similar" prior:** 0.6148 vs 0.6114 with lanes, and it squashed league gaps.
- **Ranking by a 95% lower bound:** every player's sd is similar, so it reorders almost nothing.
- **Larger style offsets or lane weight 2:** worse prediction.

**Limits:**
- **Individuals are barely identified.** Posterior sd is ~160 Elo points per player with lanes, against a ~400-point spread among the top 25. Thayger is #4 in jungle at +250 ± 177.
- **That's fine for what the draft model uses:** team strength, which is well determined.
- **LPL has lane stats for only ~25% of 2024+ games** (LDL none), so LPL ratings lean more on wins.
- **Two lane effects aren't modelled:** a +0.02 blue-side lane bonus, and a shared per-game lane component (sd 0.23).

### 3.6 Draft model v1 (`champions.py`, `draft_model.py`, inside `joint_ratings.Model`)

**What it does.** Adds, inside the same joint fit, one strength per champion × role × patch. Gragas top and Gragas jungle are separate.

**Model** (notes "Draft model v1"):

```
logit P(blue wins) = side + (team_blue − team_red) + Σ_roles [ s(champ_blue,r, r, patch) − s(champ_red,r, r, patch) ]
s(c, r, ·) over patch order ~ OU chain around 0: stationary sd σ = 0.12 logits, time constant τ = 40 patches
   → per-patch step sd ≈ 0.027 logits; a gap of k patches counts as k steps
```

- **Size.** 40,756 champion-role-patch states over 780 champion-roles.
- **Ordering.** Patches are ranked numerically (`champions.patch_ranks`); 524 games without a patch take the previous game's.
- **Fit.** Champion chains are fit jointly with player ratings, so a win is split between players and champions directly.
- **Speed.** The chains live in the solver's tridiagonal preconditioner. Daily walk-forward went from 354 s to 453 s.

**Why fit jointly.** Ratings fit without champion terms absorb champion strength, and champion win rates without ratings absorb "good teams pick X". The handoff prompt asked for this (`prompts/draft_model.md`). In the event, joint fitting barely moved the ratings' own predictions (0.5969 → 0.5966), so the contamination was small compared with the draft's direct effect.

**Tuning** (2024–25, weekly refits, raw log loss; no champion terms = 0.6083):

| σ \ τ | 5 | 40 | 80 | 150 | 250 | 1000 |
|---|---|---|---|---|---|---|
| 0.08 | 0.6048 | | 0.6032 | | 0.6037 | 0.6046 |
| 0.12 | | **0.6029** | 0.6029 | 0.6031 | 0.6034 | 0.6044 |
| 0.15 | 0.6045 | | 0.6030 | | | |
| 0.25 | 0.6082 | | 0.6045 | | | |

The surface is flat near the top. The choice of σ 0.12, τ 40 is tuning plus a tie-break. **Long memory wins:** a champion keeps most of its pro strength across seasons. That's convenient for thin patches, and a risk right after big balance changes (§8).

**Result (2026, daily refits, monthly recalibration).** **0.5914** log loss, accuracy 67.6%, Brier 0.2038, cross-league 0.5631. Full ladder in §5.1.

Every experiment below was judged the same way: tune on 2024–25, and spend 2026 only if tuning showed something. See the register (§6) for numbers.
- **Presence** (pick and ban rate, fearless-aware). Fearless detection (`champions.fearless_locks`): a series is fearless when no champion repeats across its games. It matches Arvind's "every series since 2025" in all major leagues.
- **Lane and cross-role counters.**
- **Same-team synergy pairs.**
- **Embedding synergy.**
- **Reworks.**
- **Off-role term.**
- **Pick-order terms.**

**Limits:**
- **Additive only.** No champion interacts with any other champion.
- **Champion strength for one patch is poorly determined** (§5.2).
- **The champion table hasn't been confirmed by Arvind** (§5.4).

### 3.7 Reworks (`champion_updates.csv`, `--jump`)

**Arvind's idea:** a big rework is a new champion.
- 86 updates curated from the League wiki since 5.24.
- "New" (gameplay + visual) updates cut the chain, 81 links. "Changed" updates add extra variance at that step, 133 steps.

**Result.** Neutral overall (0.6029 either way). It's also neutral on the 6,952 games shortly after an update (0.5950 vs 0.5950). A reworked champion's pro games pile up fast (hundreds per patch), so the old strength is overridden within a patch or two either way.

**Kept as an option, off by default.** It's structurally right and costs nothing, and it will matter once SoloQ or patch-note priors carry strength across patches. _(Who decided "off by default" isn't recorded. It reads as an implementer default following "no gain → leave out".)_

### 3.8 Strength tables (`strength_table.py`)

**What it does.** For a fit cut date and a target patch, it produces every champion-role's strength, uncertainty and data coverage, cached in `data/strength/`. A fit takes ~15 s.
- **Strength:**
  - the chain's state on the target patch;
  - else the last earlier state × φ^gap, with φ = e^(−1/40);
  - else 0.
  - Plus the learned off-role weight for the champion's role share at the cut (§6, off-role).
- **Uncertainty (sd).** Laplace, restricted to the champion chains: game curvature Σp(1−p) plus the chain prior. That's tridiagonal, so the exact inverse diagonal is cheap. Forecast variance grows as φ^2k·var + σ²(1 − φ^2k).
  - **It ignores coupling with ratings and other champions, so it's slightly too small.**
  - The sd floors around 0.07 even with thousands of games, because strength may drift ~0.027 per patch. So sd separates "seen" from "unseen" (0.12) only weakly.
- **Coverage.** Training games in that role, weighted φ^(2·patches away), with a half-life of ~14 patches.
- **Checks.** Matches `Model.predict_draft` to 3e-16 on the chain part. The off-role part uses role shares at the cut, not per game: mean gap 0.002 logits, max 0.11.

### 3.9 Scorer (`scorer.py`)

**What it does.** Batched numpy scoring of completed drafts:
- **12M drafts/s** with roles;
- **2.75M/s** with each team's best role assignment, by a dynamic program over filled-role sets (5× faster than trying all 120 permutations).

**Choices:**
- **Search values are a lower confidence bound, strength − κ·sd, with κ = 1.** κ barely changes the top of each role; it mostly drops thin-data picks. Pros' picks agree with κ = 1 more than with κ = 0 (endgame validation), but κ wasn't tuned against outcomes.
- **Role eligibility = coverage ≥ 5.** "Played at all" was too loose: Lulu's one-off jungle game sat at the prior (0), above her weak support (−0.09). The solver put Lulu in the jungle and recommended Rell to her team.
  - A champion with no eligible role keeps its most-played role.
  - Never-played champions may take any role.
  - An ineligible slot costs 10 logits.

The solver only calls `score()`, so SoloQ or pairwise terms can replace the scorer without solver changes.

### 3.10 Endgame solver (`endgame.py`)

**What it does.** Exact minimax over S4 → F4, F5 → S5 after the phase-2 bans, roughly 2.5M completed drafts (notes "Core decisions" 3). There are two solvers:
- **`minimax()`, general.** All legal moves at the root. Deeper, the top 4 champions per (team, role it can still fill).
  - That's exact for an additive scorer: a champion outside a role's top 4 always has a better one left, which is better for the picker and denies more.
  - It becomes a heuristic once pairwise terms exist. ~0.6 s.
- **`exact()`, additive fast path.** Pair-value tables per team plus "best remaining" lists. Exact over all moves. ~0.07 s.

**Checks.** The two agree to 2e-15 on 60 decisions.

**CLI.** `endgame recommend` gives the top-k moves, the drop to the next move, coverage and the best continuation.

Validation results are in §5.2.

### 3.11 Early-draft search (`search.py`)

**What it does.** Recommendations from the first ban.
- **Phase-2 bans (S F S F, then the endgame): exact.**
  - With additive values and n removals (bans + picks) left, a champion outside the top n for every (team, open role) can never matter. So banning it equals passing.
  - Alpha-beta over the remaining candidates plus PASS, with the endgame solved exactly at the leaves.
  - Check: on 8 real 2026 states, 3 extra candidates per (team, role) changed no value (gap 0). 0.3–5 s.
- **Phase 1 (bans and picks 1–6): shallow.**
  - Alpha-beta 2 moves deep over the 6 best candidates per move, the 20 best at the root.
  - Leaves are valued by greedy play to the endgame, then the exact endgame:
    - greedy pick = own value + denial of the opponent's best;
    - greedy ban = the opponent's denial minus our own.
- **Calibration.** Checked against the exact answer at 12–20 real phase-2 states:
  - depth 2 gives up **0.09–0.10 points** vs the exact best;
  - it values states within ~0.3–0.5 points;
  - depth 3 was no better, depth 1 worse.
- **Caveat.** In phase 1, values move ~0.5 points (max 1.3) between depths. **Phase-1 differences under ~0.5 points are noise.**
- **Bug found and fixed.** With empty teams every denial is 0, so rollout bans fell on the alphabetically first champion. Fixing it cut depth instability from 0.85 to 0.56 points.

### 3.12 SoloQ collector and ingest (`soloq.py`, `soloq_ingest.py`, `--soloq`)

**What it does.** Crawls Platinum+ ranked solo games in KR, EUW1 and NA1 from the Riot API into SQLite (raw JSON, resumable), then ingests them into a `games.parquet`-like table.
- No pick order: SoloQ bans are simultaneous, and select order isn't recorded.
- Champion names match Oracle's Elixir via Data Dragon (Riot's static data files).

**API constraints (probed).**
- 100 requests / 2 min per region.
- Matches are kept ~2 years, rolling.
- A player's list holds only their last ~1,000 games, so old weeks are reachable only through players who play little, and they shrink daily.

**Arvind's calls:**
- Platinum+ is fine as evidence, with higher elo counting more (a learned weight).
- Backfill everything, then keep adding patches.
- Recent weeks get more data: fetch target = group share × max(0.5^(age/13 weeks), 0.25).

**Model, built but not evaluated.**
- Per pro game, each picked champion-role's SoloQ win-rate logit on that patch, from SoloQ games *before that day*, shrunk toward 50%.
- One learned weight per tier group.
- The v1 chains then hold the pro-specific offset.
- Why a feature and not extra rows: as rows, the SoloQ-to-pro scale would multiply two unknowns; as a feature it's one linear weight.

**Status now** (I ran `soloq status` and read the crawl log, 18:21 today):
- **~23.7k matches fetched**: KR 7,856, EUW1 7,810, NA1 8,080.
- **~33 matches/min per region**, i.e. **~140k/day across the three**.
- About 38–40 requests/min per region; the notes say ~50.
- Seed discovery has paged ~900–1,000 of ~23,600 seed lists per region, at ~1.4 per minute. **At that rate discovery needs ~11 more days**, not the "about a day" in notes "SoloQ data" (written before discovery dropped to 15% of requests). Fetching doesn't wait on discovery (~300k+ ids already queued per region), so data volume isn't blocked.
- The smoke test (13,625 games, ~3 per champion-role per patch) scored 0.6029, the same as v1, as expected at that volume.

---

## 4. How the pieces fit

```
Oracle's Elixir CSVs ──ingest──► games.parquet ─┐
                                                ├─► joint fit (MAP, daily walk-forward):
SoloQ crawl ──ingest──► soloq_games.parquet ────┘     player skill × month (OU) + lane stats
          (feature, not yet evaluated)                + champion × role × patch strength (OU chains)
                                                          │
                                                          ▼
                                strength table per (cut, patch): strength, sd, coverage, off-role
                                                          │
                                                          ▼
                         scorer: side + Σ (strength − κ·sd), best role assignment, eligibility
                                                          │
                     ┌────────────────────────────────────┼──────────────────────────┐
                     ▼                                    ▼                          ▼
           phase 1: shallow alpha-beta       phase-2 bans: exact alpha-beta     endgame: exact minimax
           + greedy rollouts                 over top-n candidates + PASS       (two solvers, agree 1e-15)
```

---

## 5. Evaluation

### 5.1 Prediction

All numbers are 2026 walk-forward (9,828 games; 1,051 cross-league), daily refits for joint models, monthly recalibration.

| model | log loss | accuracy | Brier | cross-league log loss | source |
|---|---|---|---|---|---|
| coin flip | 0.6931 | — | 0.2500 | — | notes "Evaluation" |
| side + first pick | 0.6909 | 53.5% | 0.2489 | 0.6878 | notes "Draft model v1" |
| **draft only** (equal teams) + side + first pick | 0.6864 | 54.7% | 0.2467 | 0.6894 | notes "Draft model v1" |
| Elo K=48 + side + first pick | 0.6184 | 64.9% | 0.2150 | 0.6131 | notes "Evaluation" |
| joint ratings, wins only | 0.6073 | 66.0% | 0.2105 | 0.5777 | notes "Joint ratings" |
| **bar:** joint ratings + lanes + side + first pick | 0.5969 | 67.0% | 0.2063 | 0.5655 | notes "Joint ratings" |
| ratings fit with champion terms, draft ignored | 0.5966 | 67.1% | 0.2061 | 0.5647 | notes "Draft model v1" |
| **ratings + draft (v1)** | **0.5914** | **67.6%** | **0.2038** | **0.5631** | notes "Draft model v1" |
| v1 + lane counters (sd 0.07) | 0.5913 | | | | notes "Matchup terms" |

**What the draft adds:**
- **On top of ratings: +0.0055**, paired bootstrap 95% [0.0036, 0.0074], no resample ≤ 0. Resampling by series gives the same conclusion.
- **On its own vs side only: +0.0045**, [0.0024, 0.0065]. Success-ladder step 3 (an equal-teams draft model beats "always pick blue") passes.
- **Cross-league only: +0.0024, [−0.003, +0.008], not significant.** 1,051 games is too few to tell.
- Ratings remain ~17× more predictive than the draft: 0.6909 → 0.5969 vs 0.5969 → 0.5914.
- **Recalibration doesn't hide overfitting.** The draft's learned scale stays near the ratings' (0.79 vs 0.89 when separate). The raw joint model without recalibration gets 0.5968, against the bar's raw 0.6027.

**What that size means in practice:**
- **Spread across real 2026 games (my computation from the cached run).** The draft-only model's recalibrated predictions have median 52.8% (that's the side advantage). The middle half is 49.2–56.4% and the middle 90% is 44.4–61.0%. A typical real draft moves the game about ±4 points from 53% in total, across both teams' ten picks.
- **Per champion-role (strength table for 16.20, fit before 2026-10-01; my summary).** The 160 champion-roles with coverage ≥ 50 have strengths with sd **0.069 logits ≈ 1.7 points**. The extremes are about ±0.15 logits ≈ ±3.7 points: Rell sup +0.15, Ashe bot +0.13, Cassiopeia mid +0.13; Azir mid −0.22, Corki mid −0.15, Pantheon jng −0.15.
- So swapping one ordinary pick for another is worth ~1–2 points, and a top-tier vs bottom-tier swap ~5–7 points.

**Calibration.** My computation from the cached daily runs (`data/walk_forward/D_all_*.npz`), same recalibration as `draft_model test`:

| predicted bucket | games | v1 predicted | v1 won | bar predicted | bar won |
|---|---|---|---|---|---|
| 0–20% | 725 / 681 | 12.3% | 13.4% | 12.6% | 12.9% |
| 20–30% | 741 / 729 | 25.3% | 26.7% | 25.4% | 28.0% |
| 30–40% | 1,157 / 1,067 | 35.4% | 34.1% | 35.5% | 35.5% |
| 40–50% | 1,496 / 1,550 | 45.2% | 45.0% | 45.2% | 43.6% |
| 50–60% | 1,666 / 1,828 | 55.0% | 55.5% | 55.0% | 54.5% |
| 60–70% | 1,575 / 1,580 | 64.8% | **61.5%** | 64.9% | **60.7%** |
| 70–80% | 1,200 / 1,193 | 74.7% | 74.6% | 74.7% | 76.5% |
| 80–100% | 1,268 / 1,200 | 87.8% | 87.1% | 87.7% | 86.7% |

- Good overall. The worst bucket is 60–70%: 3.3 points overconfident for v1, 4.2 for the bar.
- The draft-only model is also well calibrated within its narrow range (e.g. predicted 54.5%, won 55.2%).

### 5.2 The tool

**Is the code exact? Yes, where it says so:**

| check | result | source |
|---|---|---|
| table scorer vs `Model.predict_draft` + side | equal to 4e-16 (chains 3e-16) | notes "Scorer + endgame solver" |
| pruned `minimax()` vs `exact()` | equal to 2e-15 on 60 decisions | same |
| phase-2 ban search vs 3 extra candidates per (team, role) | gap 0 on 8 real states | notes "Early-draft search" |
| phase-1 depth-2 choice vs exact | gives up 0.09–0.10 points; values within 0.3–0.5 | same |
| no look-ahead | monthly fits before each month; SoloQ and presence features as of earlier days | throughout |

**Pros vs solver (endgame, 2026, 9,750 games, 39,000 decisions).**

| decision | top 1 | top 5 | median rank (κ=1) | median rank with off-role term | mean regret (points) |
|---|---|---|---|---|---|
| S4 | 3.2% | 12.8% | 38 | 33 | 4.1 |
| F4 | 5.9% | 12.9% | 40 | 35 | 3.4 |
| F5 | 4.7% | 17.6% | 28 | 21 | 4.4 |
| S5 | 4.0% | 17.9% | 25 | 19 | 4.1 |

Source: notes "Scorer + endgame solver". The off-role columns are from notes "Off-role term", where top-5 rates are 13–20%.

**Early draft (240 sampled 2026 games):**

| phase | top 1 | top 5 | median rank | mean regret |
|---|---|---|---|---|
| phase-1 bans | 3.8% | 29% | 8 | 0.69 |
| phase-1 picks | 3.8% | 10% | 21 | 3.95 |
| phase-2 bans | 7.0% | 86% | 4 | 0.43 |

Source: notes "Early-draft search". Bans barely matter under the model. Picks cost ~4 points each in every phase.

**The key negative result: regret predicts losses ~6–10× more weakly than the model claims.**
- Regress game outcome on the two teams' regret difference.
  - If the model's values were right, the slope would be ~4 logits per unit of win probability.
  - Measured: **0.43 [0.00, 0.86]**, or **0.59 [0.13, 1.03]** controlling for rating difference, or **0.65 [0.19, 1.10]** with the off-role term (bootstrap by series).
  - That's 4/0.65 ≈ 6× to 4/0.43 ≈ 9× too weak.
- In the 5,994 games where one team's regret was 2+ points larger, that team won 47.1%. The model expected a much bigger gap (~8 points per team-game).
- The effect is real (the interval excludes 0 with the rating control), so the model knows *something*. It's far less than it claims.

**Likely reasons, in my order of weight:**
1. **Optimizer's curse.** This is the big one, and the strength table shows why (my computation, 16.20 table).
   - For a well-played champion-role, the posterior sd is ~0.07–0.11 logits (median 0.098), while the spread of the estimated strengths is 0.069.
   - Since posterior variance + spread² ≈ prior σ² (0.098² + 0.069² ≈ 0.12²), the data has resolved only about a third of each champion-role's prior variance on the current patch.
   - The solver takes the maximum over ~150 such estimates at every pick. The winner is disproportionately one whose noise was positive. So the solver's "best" is overstated, and the pros' picks (usually not the max) look worse than they are.
   - κ = 1 is a partial defence, but it subtracts the same ~0.07–0.1 from almost everyone, so it reorders little.
2. **Missing interactions.** No counters, no synergy, no comp logic. A pro picking Lulu for a hypercarry, or a counterpick into a known lane, is scored as if in a vacuum. Pro data couldn't support these terms (§6), so the scorer can't credit them.
3. **Pick-order and selection effects.** Champions picked blind get countered; Arvind's hypothesis.
   - The measured effect is small: top lane +0.037 ± 0.010 logits for holding the counterpick, mid +0.016, others ~0, and strengths shift by at most 0.026.
   - So pick order explains little of Jhin's or Pantheon's low rating.
   - Other selection effects (strongest champions get banned, the remainder are a biased sample) remain unmodelled.
4. **Model-wide overconfidence in the draft term.** Recalibration scales the draft to ~0.8 when it's a separate feature. That's mild, and it's a different effect from regret overconfidence.

**What the recommendations are in practice: a meta tier list plus denial.** I reran `search example` on the last game in the data: Worlds 2026-10-30, Top Esports (blue) vs Bilibili Gaming (red), patch 16.20, red first pick, TES won. Table fit before 2026-10-01. Percentages are the win probability of the side on the move under best play.

```
 1. red  ban   actual Akali           45.8%  |  best: Ornn 46.3%, Blitzcrank 46.1%, Kai'Sa 45.9%
 2. blue ban   actual Olaf            52.3%  |  best: Ornn 53.0%, Rell 52.8%, Ashe 52.8%
 3. red  ban   actual Rumble          45.9%  |  best: Qiyana 47.7%, Ahri 47.6%, Rell 47.4%
 4. blue ban   actual Cassiopeia      52.4%  |  best: Tristana 53.7%, Dr. Mundo 53.6%, Zaahen 53.6%
 5. red  ban   actual Nocturne        46.1%  |  best: Ashe 46.7%, Qiyana 46.3%, Rell 46.2%
 6. blue ban   actual Lee Sin         53.2%  |  best: Rell 53.8%, Ahri 53.8%, Qiyana 53.5%
 7. red  pick  actual Renata Glasc    41.5%  |  best: Ornn 46.3%, Rell 46.1%, Vayne 45.6%
 8. blue pick  actual Syndra          54.5%  |  best: Ashe 58.5%, Qiyana 58.5%, Ahri 57.8%
 9. blue pick  actual Lulu            46.9%  |  best: Qiyana 54.5%, Ashe 54.3%, Ornn 54.1%
10. red  pick  actual Ambessa         46.5%  |  best: Ashe 53.1%, Qiyana 53.1%, Ornn 51.7%
11. red  pick  actual Kalista         42.7%  |  best: Qiyana 46.5%, Ahri 46.1%, Ashe 45.7%
12. blue pick  actual Renekton        53.9%  |  best: Qiyana 57.4%, Ornn 57.4%, Ashe 57.1%
13. blue ban   actual Ahri            53.4%  |  best: Ahri 53.4%, Ornn 53.4%, Zaahen 53.4%
14. red  ban   actual Yunara          45.6%  |  best: Ashe 46.6%, Qiyana 46.6%, Tristana 45.7%
15. blue ban   actual Sylas           53.9%  |  best: Ornn 54.4%, Dr. Mundo 54.0%, Zaahen 54.0%
16. red  ban   actual Xin Zhao        45.0%  |  best: Qiyana 46.1%, Ashe 46.0%, Tristana 45.0%
17. blue pick  actual Pantheon        47.6%  |  best: Qiyana 55.0%, Ashe 52.7%, Dr. Mundo 52.7%
18. red  pick  actual Yone            50.7%  |  best: Ornn 52.4%, Qiyana 52.4%, Viktor 51.8%
19. red  pick  actual Maokai          48.3%  |  best: Qiyana 50.7%, Dr. Mundo 49.6%, Zaahen 49.5%
20. blue pick  actual Tristana        50.8%  |  best: Ashe 51.7%, Tristana 50.8%, Kai'Sa 50.6%
```

How to read it:
- **The same five names recur** (Qiyana, Ashe, Ornn, Rell, Ahri). That's the tier list: on 16.20 Qiyana jng is +0.12, Ashe bot +0.13, Rell sup +0.15, Ornn top +0.09.
- **Neither team bans them**, so the solver keeps recommending them until the end.
- **Bans move ~0.5–2 points; picks move 4–8.** Lulu at pick 9 costs 7.6 points by the model's count; Lulu sup is −0.09.
- **Denial is visible.** Qiyana is often recommended partly because it fills a role and takes the opponent's best jungler (notes "Examples").
- **Taken at face value**, TES's five picks cost them ~23 points and BLG's five ~19. TES won, which proves nothing alone, but the 6–10× result says such totals are much inflated.
- **The rollout probabilities jump around.** The value at ban 1 is 45.8% for red, at pick 7 the best is 46.3%, and red sits at 41.5% after Renata. Phase-1 values carry ±0.5 points of search noise.

The other recorded example, TES vs IG (Worlds 2026-09-17), has the same character. Rell, then Ornn, recommended; Locke bot and Ambessa mid suggested, because both are rated weak enough in their main roles that a penalized, barely-seen role still looks better. TES's Jhin there ranked 137th (notes "Scorer + endgame solver", "Off-role term").

### 5.3 How sure is the tier list?

The low ratings Arvind may find surprising, in the 16.20 table: Jhin bot −0.14 (coverage 1,354), Pantheon jng −0.15 (1,343), Jayce top −0.14 (969), Corki mid −0.15 (275), Ambessa top −0.11 (1,548), Nocturne jng −0.08, Lulu sup −0.09.
- These are well-covered champion-roles, sd ≈ 0.07–0.08. Corki is the thinnest, sd 0.11.
- **Pick order doesn't explain them** (notes "Pick-order bias").
- **Presence doesn't flip them.** The presence weights were slightly negative: popular champions don't win more once team strength is in.
- **What could still make them wrong:**
  - draft-context selection: champions picked into specific enemy comps;
  - τ = 40 carrying older patches;
  - the remaining "who picks it" confounding at the player level.

### 5.4 What Arvind has and hasn't sanity-checked

| result | status |
|---|---|
| ranking rules (tier-2 player near top 10 disqualifies; league order; global top 10 shape) | **Arvind's rules**, applied to every rating method |
| league table from joint ratings | passes Arvind's check 3 |
| individual rankings | fail checks 1–2. Arvind decided they're a by-product, shown within role and league only |
| fearless detection | matches Arvind's "every series from 2025" for all major leagues |
| presence weights negative | plausible to Arvind ("pros overvalue some meta picks") |
| pick-order hypothesis | Arvind's hypothesis; tested, small effect |
| "pro data runs out at pairwise terms" | Arvind agrees |
| off-role term in the solver tables | Arvind's decision |
| **champion tier list** (Rell/Ashe/Ornn/Qiyana top; Jhin, Pantheon, Jayce, Corki, Ambessa top low) | **plausible to Arvind but not confirmed.** Notes still say "not yet checked" |
| lane-champion effects (Irelia/Kennen win lane, Ornn/Maokai lose it), lateness weights (Pyke, Draven want late) | described as "look right" / "League-plausible" in the notes; **not recorded as Arvind's judgement** |
| solver lines (Qiyana jungle everywhere, Locke bot, Ambessa mid, Renata costing 4.8 points) | **not checked** |
| within-role rankings (Thayger #1 jng) | not endorsed; flagged as within one sd of neighbours |

### 5.5 Where the model is most likely wrong, and how to find out

1. **The top of each role's list on the current patch.** This is where the optimizer's curse bites.
   - *Test:* for each monthly fit, take the strengths of champion-roles on the *next* patch, bucket them by predicted strength, and compare with realized (rating-adjusted) results. If the top bucket under-delivers, strengths are overconfident at the extremes.
   - *Test:* Monte Carlo. Draw "true" strengths from N(mean, sd), rerun the endgame validation, and measure how much of the 4-point regret is pure selection noise. Cheap with the 12M/s scorer.
2. **Thin or new champion-roles.** Qiyana jng (coverage 365) leads its role; Locke bot is recommended.
   - *Test:* list every recommendation that relies on coverage < 300 and have Arvind judge them.
   - *Test:* compare κ = 0, 1, 2 by the regret-vs-outcome slope on 2025.
3. **Fresh balance changes.** τ = 40 means a champion nerfed this patch still carries most of its old strength until pro games pile up.
   - *Test:* residuals of champion-roles in the first 1–2 patches after a big buff or nerf. The rework list already marks some of these; patch notes would mark the rest.
4. **Composition-dependent champions.** Lulu, Renata, Yuumi, Kalista are valued for what they enable. An additive model can only give them an average. SoloQ-scale interaction terms are the planned test.
5. **Pro vs SoloQ.** Once SoloQ is in, champions with big pro offsets (Azir type) are where a learned offset may be wrong. Check the learned SoloQ weights per tier group and the residual pro offsets.

The ultimate external test is the success ladder's stretch step: compare with post-draft betting odds. Odds encode team knowledge, so they test the ratings + draft model, not the draft alone.

---

## 6. Decision register

Who: **Arvind** = an explicit call recorded in the notes or handoff prompts. **Core** = a core decision from the brainstorm, Arvind's per `CLAUDE.md`. **Tuning** = chosen by 2024–25 walk-forward log loss. **Default** = implementer choice or convention, not tuned and not recorded as Arvind's. All tuning numbers are 2024–25 weekly, raw log loss, against v1 = 0.6029 unless stated.

| # | decision | alternatives considered | evidence | who | open? |
|---|---|---|---|---|---|
| 1 | Player-invariant evaluation | team-aware mode | design principle; team-aware listed as a later option | Core | closed (team-aware later) |
| 2 | Tablebase + search | learned whole-draft evaluator | endgame ≈ 2.5M drafts, exactly solvable | Core | closed |
| 3 | Minimax target; pick prediction only for pruning | expectimax over pro behaviour | consistency with 1 | Core | closed |
| 4 | Fearless lock-outs = bans | series-level planning | simplest correct single-game rule | Core | series planning open |
| 5 | All weights learned | hand-set source weights | principle | Core | tool constants κ, coverage untuned (rows 31–32) |
| 6 | Oracle's Elixir as the pro source | Leaguepedia, gol.gg | full drafts 2016–2026, 100,298 games | Default | closed |
| 7 | Walk-forward evaluation, tune 2024–25, test 2026 | random splits | leakage across patches | Arvind / convention | closed |
| 8 | Elo K = 48 for the old bar | other K | tuned on 2024–25 | Tuning | superseded |
| 9 | OpenSkill | — | 2026 0.6254 vs Elo 0.6184; worse rankings | Tuning / Arvind's rules | dropped |
| 10 | Elo variants (newcomers at league average; league-adjusted two-pass) | plain Elo | 0.6244 vs 0.6184; Thayger still top 10, LCKC above LEC | Arvind's rules | dropped |
| 11 | League levels from internationals + transfers | joint regression of offsets (stat ratings) | passes league order; fails tier-2 rule; leaks (fit on all data) | Default | superseded by joint ratings |
| 12 | Tier 1 = sent teams to Worlds/MSI/First Stand; EWC counts as international but not for tier | count EWC | EWC invites tier-2 teams (LFL) | Arvind | closed |
| 13 | Joint (whole-history) ratings instead of Elo | Elo, OpenSkill | 2026 0.6073 (wins only) vs 0.6184 | Default, then adopted | closed |
| 14 | OU skill drift (τ 10 yr, σ 2.5) | plain random walk | 0.6198 vs 0.6220; random walk lets veterans absorb team success | Tuning | closed |
| 15 | "Teammates are similar" prior | none | worse: 0.6148 vs 0.6114 (lanes), 0.6286 vs 0.6198 (no lanes) | Tuning | dropped |
| 16 | Lane stats in the ratings (model B) | wins only (A) | 2026 0.5969 vs 0.6073; cross-league 0.5655 vs 0.5777 | **Arvind** | closed |
| 17 | Champion × role × year term in the lane equation | none / static per champion | prediction-neutral (0.6093 → 0.6083; static 0.6086); removes contamination (corr −0.35, up to ~200 pts) | Default (for correctness) | closed |
| 18 | Rankings only within role (and league) | global ranking | role levels unidentified; ±160 pts individual sd | **Arvind** | closed |
| 19 | Champion strength fit jointly with ratings | two-stage | handoff prompt's design; 0.5969 → 0.5966 shows contamination small | Default (handoff prompt) | closed |
| 20 | Champion-role × patch OU chains, σ 0.12, τ 40 | short memory (τ 5), static (τ 1000), other σ | grid in §3.6, flat top at 0.6029 | Tuning | closed |
| 21 | Presence (pick + ban rate, fearless-aware) | — | 0.6029 → 0.6029/0.6028; weights pick −0.10, ban −0.08 | Tuning | dropped; Arvind finds negative weights plausible |
| 22 | Lane counters | — | sd 0.07: 0.6025; 2026 0.5913 vs 0.5914, bootstrap +0.0001 [−0.0003, +0.0006] | Tuning | dropped on pro data; retry with SoloQ |
| 23 | Cross-role counters | — | sd 0.02/0.04: 0.6025 (no gain over lane) | Tuning | dropped; Arvind wants "match into all 5", waits for SoloQ |
| 24 | Same-team synergy pairs (key pairs bot–sup, jng–mid, jng–sup per Arvind) | — | key sd 0.05/0.1/0.2 → 0.6029/0.6034/0.6057; others no gain | Tuning | dropped on pro data |
| 25 | Embedding synergy (any team size) | pairs | prior sd 0.1 → 0.6029 (collapses to none), 0.3 → 0.6834, 0.6 → 0.6977 (memorizes). sd 0.15–0.25 and dim 2–4 untried | Arvind (wants >pairs) | **open, in progress**; natural home is SoloQ |
| 26 | Reworks (chain cuts / extra variance) | — | neutral: 0.6029 vs 0.6029/0.6030/0.6031; 0.5950 on post-update games | Arvind's idea, tuning | built, off by default |
| 27 | Off-role term in the *model* | — | 0.6029 with or without; real effect −0.054 ± 0.023 for < 5% role share | Tuning | left out of reported v1 |
| 28 | Off-role term in the *solver tables* | leave thin roles at 0 (average) | fixes a structural failure: thin roles sat at the average, so search moved weak champions there (Locke bot, Lulu jungle). The effect is demonstrated (~2.5 sd), even though too rare to move average log loss. Median pro ranks improve (38/40/28/25 → 33/35/21/19); regret slope 0.59 → 0.65 | **Arvind** | closed |
| 29 | Per-role counterpick order | — | top +0.037 ± 0.010, mid +0.016, others ~0; 0.6029 with or without; strengths shift ≤ 0.026 | Arvind's hypothesis, tuning | dropped |
| 30 | Per-champion pick lateness | — | sd 0.03/0.06/0.12 → 0.6029/0.6031/0.6036; weights plausible but don't predict | Arvind's idea, tuning | dropped |
| 31 | Search value = strength − κ·sd, κ = 1 | κ = 0 | pros agree more with κ = 1 (median rank 38 vs 53 at S4); regret slope not compared across κ | Default | **open**: should be tuned against outcomes |
| 32 | Role eligibility coverage ≥ 5 | "played at all" | Lulu-jungle failure | Default | open (untuned) |
| 33 | Laplace sd restricted to champion chains | full inverse Hessian, sampling | cheap and exact on its block; known slightly too small | Default | open (see §7) |
| 34 | Endgame pruning top 4 per (team, role) | all moves | provably exact for additive values; matches `exact()` to 2e-15 | Default (proof) | closed while additive |
| 35 | Phase-2 bans exact via top-n + PASS | shallow search | proof + gap 0 on 8 states | Default | closed while additive |
| 36 | Phase-1 depth 2 × width 6 × root 20, greedy rollouts | depth 1, 3 | depth 2 best vs exact (0.09–0.10 pts); width/root not varied in notes | Default + calibration | partly open |
| 37 | SoloQ: Platinum+, KR/EUW1/NA1, higher elo counts more (learned) | Master+ only | volume; elo weight learned | **Arvind** | closed |
| 38 | SoloQ fetch favours recent weeks (13-week half-life, floor 0.25) | uniform | recent patches matter most; floor keeps 2025 tuning and 2026 test covered | **Arvind** | closed |
| 39 | SoloQ as a feature (per-tier logit win rate, as-of) | SoloQ games as extra rows | rows would need a bilinear scale | Default | **open: not evaluated** |
| 40 | SoloQ max window (how many patches back) | — | not decided | Arvind to decide | open |
| 41 | "Recency-weighted tuning" | — | **I found no record of this experiment** in the notes, code, git log or prompts. Recency weighting appears only *inside* features (lane-stat 1-year half-life, levels 2-year, presence 14/42 days, off-role 90/365 days tied) and in the SoloQ crawl. If it means weighting recent games more in the tuning loss, it hasn't been tried | — | unknown: please confirm |

---

## 7. Alternatives not tried (my suggestions)

These fit ~100k pro games, a hobby compute budget (one GPU, ~$100/month cloud ceiling) and the project's goals.

1. **Posterior sampling instead of MAP + diagonal Laplace.**
   - *What:* draw strength tables from the posterior, either a full-covariance Laplace over the champion block (sparse, feasible) or MCMC on a frozen-ratings model.
   - *Buys:* correct uncertainty with coupling, and a direct fix for the optimizer's curse. Choose the move that's best on average across draws, or correct the winner's value by its expected selection bias.
   - *Costs:* fit time, roughly ×10–100 for sampling.
   - *Cheapest first step:* the Monte Carlo regret check in §5.5. **This is my top suggestion.**
2. **Tune the tool's caution against outcomes.**
   - *What:* treat κ, or a shrinkage factor on strengths, as a hyperparameter and pick it on 2025 so the regret-vs-outcome slope is closest to the model's claim.
   - *Buys:* a tool whose numbers mean what they say.
   - *Costs:* nothing structural. It's what "all weights learned" implies for the tool layer.
3. **Low-rank interaction terms** (strength + uᵢᵀ W vⱼ for champion-role vectors, rank 1–4), between per-pair terms and a neural net.
   - *Buys:* counters and synergy that borrow across similar champions. Bilinear but well behaved.
   - *Costs:* nonconvex. On pro data, likely the same null result as pairs.
   - Mainly worth it with SoloQ. The embedding experiment is the same idea for synergy; the cross-team version isn't built.
4. **A neural draft model** (a set model or transformer over 10 champion-roles plus patch).
   - *Buys:* arbitrary interactions.
   - *Costs:* pro data is far too small. The embedding experiment already memorizes at prior sd ≥ 0.3. Only viable on millions of SoloQ games, and then only as a SoloQ-side component with a pro offset.
   - **Not recommended for pro alone.**
5. **A learned incomplete-draft evaluation instead of greedy rollouts.**
   - *Buys:* speed, and a way to value phase-1 states once the scorer has interactions (greedy rollouts are near-exact only for additive values).
   - *Costs:* training data would have to come from the solver itself (distillation). Training on pros' game outcomes would learn pro behaviour, not minimax, which conflicts with decision 3.
   - **Not worth it while the scorer is additive**: greedy loses only ~0.1 points.
6. **Online (Kalman-style) updates instead of daily refits.**
   - *What:* the notes' "patch dynamics" design is already an OU chain. A Kalman update would make a live tool update within a patch without an 8-minute refit.
   - *Buys:* speed only. The predictions would be the same up to approximation.
7. **Expectimax against a generic pro-behaviour model**, as an optional "practical" mode.
   - *Buys:* advice that exploits how pros actually draft.
   - *Costs:* it weakens decision 3. **Arvind's call; I'd keep minimax as the default.**
8. **Betting odds** as a benchmark (ladder step 4). They test the whole model against the market. Data availability for 2026 pro odds is the obstacle.

---

## 8. Honest overall assessment

### What works and is verified ("the code does what it claims")

- **Data handling is careful and documented.** Draft order from first-pick side, ids not names, string patches, league lineage, fearless detection matching known formats.
- **Evaluation discipline is strong.** Walk-forward everywhere, a held-out 2026 that was spent sparingly (most experiments never touched it), paired bootstraps, and cross-league slices.
- **Joint ratings are a real result.** 0.6184 → 0.5969, larger than anything the draft adds, with a league table that passes Arvind's checks and no hand-set levels.
- **The solvers are exact.** Two independent endgame solvers agree to 1e-15, the phase-2 pruning is proven and checked, and the scorer matches the model to float precision. Phase-1 search error is measured (~0.1 points), and its noise floor (~0.5 points) is stated.

### What is real but small

- **The draft signal.** +0.0055 log loss over ratings, significant overall, not significant cross-league. Real drafts move games by a few points, which matches the original expectation.

### What is shaky ("is the model right about League?")

- **Per-patch champion strength is mostly prior.** Posterior sd ≈ 0.1 vs a spread of 0.07 among well-played champion-roles. The top of the list is partly noise, and the solver selects exactly that top.
- **The tool's values are overstated ~6–10×.** Deviating from the solver hurts in reality, but much less than shown. A "+7.6 points" recommendation should be read as "probably better, by a point or so", not as 7.6.
- **The recommendations are a tier list plus denial by construction.** No interactions, so no comp planning, no counterpicks, no protecting a carry.
- **The tier list isn't confirmed.** Several famous pro staples are rated weak with good coverage. That is either a real insight (pros overvalue them, Arvind's prior) or a selection effect the model can't see. Nothing yet distinguishes the two.

### What is unproven

- Whether SoloQ data improves prediction. It's built and running, but too little data so far.
- Whether any interaction term helps once there is volume.
- Whether the tool beats pros in any outcome-measured sense. The regret slope says pros' deviations cost something, not that the tool is right in each case.

---

## 9. What's next

### Without SoloQ data (can start now), in my recommended order

1. **Arvind reviews the 16.20 tier list per role** (top and bottom 10 with coverage and sd). It's cheap, and it decides whether the remaining work is calibration (the list is right, the numbers too big) or modelling (the list is wrong).
2. **Quantify the optimizer's curse** with the posterior Monte Carlo (§5.5, §7.1). Then tune κ or a strength shrinkage on 2025 against the regret-vs-outcome slope (§7.2). This makes the tool's numbers honest, and the solver doesn't change.
3. **Next-patch check of extreme strengths** (§5.5.1): do top-rated champion-roles deliver on the next patch? This directly tests whether the tier list predicts.
4. **Close the embedding-synergy experiment.** Run the planned sd 0.15–0.25 and dim 2–4 grid (~95 s per setting). If nothing beats 0.6029, record it and move the idea to SoloQ.
5. **Phase-1 regret vs outcome on more games.** 240 is too few; cache and extend.
6. **Patch-to-patch tracking with patch-note priors** (build order 4 and 7). This is the main fix for fresh balance changes, and the rework cuts already exist to plug into it.
7. **Series-level fearless planning**: later, after the single-game values are trusted.

### With SoloQ data

1. **Wait for volume.** At ~140k matches/day, about a week gives on the order of 1,000+ games per common champion-role per patch: win-rate sd ~1.5 points, ~0.06 logits (notes "SoloQ data"). Discovery will take ~11 more days (my estimate from the log), but it doesn't block fetching.
2. **Evaluate `--soloq`** on 2025 tuning (coverage is thin in early 2025; report per-patch coverage), then 2026 with the paired bootstrap against v1. Check the learned tier-group weights for the expected order (higher elo counts more).
3. **Retry interactions on SoloQ:** lane counters, "match into all 5" (cross-role), synergy pairs and embeddings, each with a learned pro offset.
4. **Decide the SoloQ max window** (Arvind).

### Open questions from `design_notes.md`, with my status

| question | status |
|---|---|
| Fearless usage across leagues | effectively **answered** by `fearless_locks` (100% of major-league series since 2025; minor leagues mixed). Could be closed |
| Live draft input (manual vs feed) | open. The CLIs take manual input today |
| Default "equal teams" level | **moot while the model is additive** (§2.1). Revisit only with team × champion interactions |
| Role assignment at a completed draft | **decided in code**: best assignment among eligible roles (coverage ≥ 5). Could be closed |
| What the Riot API records about SoloQ pick order | **answered**: select order isn't recorded, bans are simultaneous (`soloq_ingest.py`). Could be closed |
| Player renames keep their OE id? | open (1 of 5,789 ids shows two names) |
| Embedding synergy | open, in progress |
| SoloQ max window | open, Arvind's call |

---

## 10. Where the notes, code and `CLAUDE.md` disagree

I believe the notes in every case below, unless stated.

- **`search.py` docstring** says the phase-1 choice gives up "~0.1–0.2" points and state values move "~0.8 points" between depths. The notes say 0.09–0.10 and ~0.5 (max 1.3), measured *after* the rollout-ban bug fix that cut instability from 0.85 to 0.56. The docstring predates the fix.
- **`draft_model.py` docstring** headline says v1 is "champion × role strength per patch plus presence". Presence is off by default and not in the reported v1.
- **`CLAUDE.md` status 6** quotes pros' endgame picks at median rank 25–40 and regret "~7–10× more weakly". Those are the pre-off-role numbers. With the off-role term in the tables (now the default) it's 19–35, and the slope 0.65 makes it ~6×.
- **Notes "SoloQ data"** projects discovery finishing "in about a day" and ~50 requests/min per platform. The crawl log shows ~38–40 requests/min and ~1.4 seed lists paged per minute per region, i.e. ~11 more days. Fetching (~33/min per region) isn't blocked.
- **Notes "Scorer + endgame solver" examples** list Ambessa top at −0.17. The 16.20 table fit before 2026-10-01 has −0.11, probably from a different cut or before the off-role term. Not a contradiction in substance.
- **`design_notes.md` header** says "Last updated 2026-11-26" but contains 2026-11-27 entries.
