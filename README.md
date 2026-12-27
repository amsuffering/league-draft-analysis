# How much does the draft matter in League of Legends?

Before a game of League, two teams of five take turns picking the characters they'll play
(champions) and banning others so neither team can pick them. That's the draft.

I wanted something like a chess engine for this part of the game. If my team wants Tristana,
can we afford to pick someone else first? What could the other team do to make us regret it?

I built a tool that suggests picks and bans and estimates each team's chance of winning as
the draft unfolds. You can enter moves by hand or replay a professional game alongside the
suggestions. It assumes the teams are equally good. I also built a model that knows who's
playing, so I could check how much the draft helps predict actual games.

![The draft tool showing the teams' picks and bans, win chances and suggested moves](figures/draft-tool.png)

## How it works

If the best teams keep picking a champion, that champion can look great even if it's doing
very little for them. I estimate player and champion strength together from pro games. I
give a champion a separate rating for each job it can do on a team (its role). The ratings
can change with each update to the game, called a patch.

There are too few pro games to learn much about most pairs of champions. For that I use
Solo Queue (SoloQ), the ranked games people play online. I look at who does well together
and who does well against whom, after accounting for how good each champion is on its own.
I use pro results to estimate how much of that carries over.

That gives me a way to score a finished draft. To recommend a move, I use **minimax**.
For each pick I ask what the other team could do in reply if they wanted to leave me with
the worst possible draft. I take the pick with the best outcome against that reply.
Early on, the tool looks a few moves ahead and estimates what's left for each role.
After the last ban it can solve the remaining four picks exactly, given its ratings and
the roles it allows.

[Walk through a real draft](overview.md) to see how Top Esports got Tristana and where
the percentages come from.

## Results

**Who plays matters much more.** In an [earlier comparison](overview.md#does-the-draft-improve-predictions),
knowing the side and who picked first was enough to call 53.5% of winners. Adding the
players brought that to 67.0%. Adding the draft as well brought it to 67.9%.

A pick can move a team closer to winning while still leaving it the underdog. So I also
measure **log loss**, the average penalty for the probability I gave the eventual winner.
A confident wrong call costs a lot. Lower is better. I call the reduction in log loss from
adding the draft, keeping the team ratings fixed, the **draft score**. Higher is better.

I froze the latest changes and [tested them once](draft_hunt/test2026_result.txt) on
9,832 pro games from January through October 2026. I'd used those games for earlier ideas.

| What went into the prediction | Draft score |
| --- | ---: |
| Previous draft model | 0.00823 |
| New model the tool can use to compare picks | 0.01146 |
| Also using pros' choices and play styles to forecast real games | 0.01174 |

The tool's draft model gained **0.00323**. The 95% interval was 0.00182 to 0.00471.
I estimated that range by repeatedly drawing whole series of games at random with
replacement and comparing both models on each sample. That's a paired bootstrap.

Almost all of that gain came from smaller leagues. In the top regions and international
events the gain was 0.0002, too small to tell from noise. And these tests only tell me
about drafts teams actually played. I don't get to see what would have happened if they'd
followed the suggestions.

## What I learned

- **How a team won helps.** Gold, towers and kills told me more about team strength
  than wins alone. Giving champions the same credit backfired. A champion that spends a
  lot of time collecting gold can look strong just for doing its job.
- **A pair can tell me more than a win rate.** A champion's usual SoloQ win rate did
  little for pro predictions. But the same support, Yuumi, looked good with Tristana
  and bad with Ezreal. Recent changes in win rate among highly ranked players helped too.
- **The search finds holes in the ratings.** It once put Lulu in the jungle. She'd played
  there once, so her rating was close to average. That beat her rating in her usual
  support role. I now check how often champions actually play each role.
- **I was showing too many suggestions.** I wondered why the tool would offer Camille
  before seeing her lane opponent. The search already saw the danger. The page showed
  a fixed number of options even when they fell well behind. It now shows close choices
  and labels how risky it is to pick each one blind.
- **Some effects are real and still don't help.** Kayle does much better in long games.
  This is called scaling. Teams with better scaling also did better in long pro games,
  but at draft time I don't know how long the game will last. Adding scaling barely
  changed the predictions.

## Running it

I used Python 3.12. From the repo root, you can install the dependencies and check the
endgame solver against a search that tries every move on small examples without any game data.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q tests/test_endgame.py
```

The data files are large, so I keep them out of Git. For the pro games, put the yearly
Oracle's Elixir CSVs in `data/raw/oracles_elixir/` with their original filenames.
Then run `python -m draft_analysis.data.ingest`.

I collected SoloQ games through Riot's API on a small rented server. Collection needs a
Riot API key. I don't redistribute those games. The default tool needs
`data/processed/soloq_games.parquet` and the matching final statistics in `data/soloq_stats/`.
The pro files alone won't reproduce the tool, the replay or the reported results.
The [SoloQ importer](draft_analysis/data/soloq_ingest.py) and [pair model](draft_analysis/model/soloq_stats.py) describe the input formats.

With the data in place, run these separately. The web server prints the address to open.
Some tests skip when the data or saved predictions are missing.

```bash
python -m draft_analysis.app.server
python -m draft_analysis.engine.search example
python -m pytest -q tests
```

## Where things are

Under [draft_analysis](draft_analysis/), `data/` reads the games, `ratings/` estimates
player strength and `model/` learns from drafts. The search is in `engine/`, the web
page in `app/` and the checks on the estimates in `analysis/`. The [tests](tests/)
include the older prediction benchmarks. Here's my [original brainstorm](initial.md).

## What's unfinished

I trust small differences between early picks very little. The tool also assumes anyone
can play the champions it suggests. In a series where champions can't be reused, it rules
out earlier picks but doesn't plan what to save for later games. The next test needs
games from October 31, 2026 onward.

I set the goals, made the decisions, supplied the League knowledge and judged the results.
AI agents wrote nearly all the code and ran the experiments. I used Claude and GPT-6.3
Astra, with Astra also advising, reviewing and writing documentation.

## Everything I tried

I check this record before changing the model. Add a row for each result and update the
verdict when later evidence changes it. The headings group experiments by question.
“Current” in a comparison means the starting model for that experiment. Some experiments
have scripts only on local branches. The links below point to the records that are here.

**Reading the tables**

- Gains are reductions in log loss unless marked as percentage points of win chance.
  Brackets give 95% intervals. A standard error (±) measures uncertainty in an estimate.
  A z-score counts standard errors from zero. A p-value estimates how often chance alone
  would give a result at least as extreme under the tested assumptions.
  Standard deviation (sd or σ) describes how spread out values are. A multiplier or
  slope of 1 means an advantage was as large as predicted, 0 means it disappeared.
- A **logit** is the natural log of the odds. Near an even game, 0.04 logits adds about
  one percentage point. A **prior** says how far from average a rating is likely to be
  before seeing the results. An **embedding** represents each champion by a short list
  of learned numbers. A low-rank model uses a few shared patterns to describe many pairs.
- A **walk-forward test** keeps moving the training cutoff forward, predicting each
  period from earlier games. I used 2024–25 to choose settings (“tuning”) and January
  through October 2026 for testing. The [older benchmarks](tests/test_results.py)
  use different fits from the [frozen draft test](draft_hunt/test2026_result.txt).
- For the early weekly comparisons, the first draft model (v1) scored 0.6029 against
  0.6083 without draft terms. Since December 23, 2026, `tune` also rescales overconfident
  team ratings. Compare those numbers when available. They were 0.5988 for v1, 0.5984
  with SoloQ pairs and 0.6038 without draft terms. Flags below belong to `draft_model`
  unless noted.
- To measure uncertainty over a whole window, freeze the forecast for that long.
  Weekly fits learn from the window's earlier games and hide some error. I saw an sd
  of 0.04 instead of 0.08. See [the uncertainty check](tests/test_uncertainty.py).

<details>
<summary>Player ratings</summary>

Elo updates a rating after each game based on how surprising the result was. OpenSkill
also tracks uncertainty. Joint ratings estimate players and champions together. Lane
stats compare each player with their opponent early in the game.

| tried | result | verdict |
|---|---|---|
| OpenSkill (`levels --engine openskill`) | 2026: 0.6254, Elo 0.6184. Worse rankings too (Faker #25) | dropped |
| Elo, newcomers start at their league's average (`--engine elo-league-start`) | 2026: 0.6244 | dropped |
| Two-pass Elo with league-adjusted expectations | LCKC came out above LEC, Thayger (LFL) still #8 | dropped, not in the code |
| Lane-stat ratings (`stat_ratings.py`) | The only ranking that keeps tier-2 players out of the top 10, partly by construction. Predicts same-league games worst: 0.658, Elo 0.624, joint ratings 0.613 | not used as ratings; the stats feed the joint ratings |
| One regression of lane stats on league offsets + player skill | Tier-2 leagues as strong as their tier 1 (career growth, weak transfer links) | dropped |
| **Joint ratings with lane stats** (`joint_ratings.py`) | 2026: 0.5969, wins only 0.6073, Elo 0.6184 | **in use** (2026-11-26). Lane stats needed a champion term: farm-heavy champion pools inflated ratings by up to ~200 points |
| Joint: plain random walk for skill | Tuning 0.6220 vs 0.6198: the longest-tenured player absorbs a team's success | dropped |
| Joint: teammates pulled toward each other | Tuning 0.6148 vs 0.6114, squashed league gaps | dropped |
| Joint: rank by a 95% lower bound; more lane weight or style freedom | Same order; worse prediction | dropped |

My rule is that a tier-2 player near the top 10 disqualifies a *ranking* (not a prediction input). Player rankings, if ever shown, are split by role and probably by league, because the data can't separate teammates or compare roles.

</details>

<details>
<summary>Champion ratings, matchups and pairs</summary>

These are the first versions. The December 26 tool replaced the old lane, duo and theme
tables with pairs learned from final statistics. “Bot” and “sup” are the two players
sharing the bottom lane. A counter is a champion that does well against another.

| tried | result | verdict |
|---|---|---|
| **Champion × role strength per patch** (v1) | 2026: +0.0055 [+0.0036, +0.0074] over ratings | **in use** |
| Champion prior spread at 40 patches (v1, `tune --sigma 0.08 0.12 0.15 0.25 --revert 40`) | Tuning log loss in order on 20,245 games was 0.60321, **0.60287**, 0.60308, 0.60518. Gain for 0.12 over 0.15 was +0.00021 [−0.00006, +0.00046] | Keep 0.12. Only 0.25 was clearly worse when resampling series |
| Presence: pick and ban rate (`--half-life`) | Tuning 0.6028–0.6029. Weights slightly negative: popular champions don't win more once team strength is in | left out |
| Lane counters and cross-role counters from pro games (`--lane-sd`, `--cross-sd`) | Tuning 0.6025, 2026 +0.0001 [−0.0003, +0.0006]. Median pair: 4 games | left out; learned from SoloQ instead |
| Same-team pairs from pro games (`--syn-sd`, `--syn-other-sd`) | Tuning 0.6029 at best | left out; duos learned from SoloQ instead |
| Embeddings and low-rank interactions from pro games (`synergy.py`) | Tuning 0.6028 at best. Each family either collapses to zero or overfits | closed for this fit. Later tests used more data and different targets |
| **Off-role term** (`--offrole`) | Tuning unchanged, but a role under 5% of a champion's picks costs −0.054 ± 0.023 logits (~1.5 win% points) | **in the tool's tables**, so an unseen role isn't rated average |
| Counterpick order per role, lateness per champion (`--order`, `--late-sd`) | Tuning 0.6029–0.6036. No strength moves by more than ~0.026 logits | left out. Low ratings of Jhin, Pantheon, Azir or Ryze aren't a blind-pick artifact: they underperform even with the counterpick |
| Reworks cut or loosen a champion's history (`--jump`) | Tuning 0.6029–0.6031, also flat on games just after an update | optional, off. Look again once SoloQ or patch notes carry strength across patches |
| SoloQ strength on the same patch (`--soloq`) | 1.2M games: tuning 0.6033–0.6037, weights within 1 sd of 0 | no signal; no 2026 test |
| SoloQ strength smoothed over patches (4-patch half-life, 2.9M games, `data/soloq_prior_experiment/`) | Feb–Dec 2025, on top of the current model: +0.0002 [−0.0001, +0.0004], needed 0.0005. Rare picks, where it should help most: weight +0.28 [−0.41, +0.99], and 23% of shuffled champions reach it | not adopted; no 2026 test. Look again with more pro games to learn the weight from. Aug–Dec alone gave +0.0005 [−0.0001, +0.0012], but that split was picked afterwards |
| **SoloQ lane counters + bot-sup duos** (`--pairs 1`) | 2025: +0.0007 [+0.00002, +0.0013]. 2026: +0.0012 [+0.0005, +0.0019]. Shuffled champions never reach the weight in 300 tries | adopted then, later replaced by the final-stat tables |
| SoloQ pairs matched to the patch or quarter | SoloQ gain (in units of 0.0001): all patches +16.1, same quarter +3.4, same patch +0.3 | one value over all patches |
| Champion classes: Riot's six, each pair on a team and against each other, 36 numbers | Three reviewers' tests on 2024–25: +0.0000 to +0.0001, upper ends 0.0003–0.0004, needed 0.0005. The one in the joint fit: +0.00008 ± 0.00024 | not adopted, closed. Whole-team fit from measured traits was a separate test, below |
| Tuning on rescaled ratings (the raw rating difference delivers 0.78 of its size) | σ 0.12 stays joint best (0.08: 0.5988, 0.15: 0.5992, 0.25: 0.6019). SoloQ pairs +0.0004 over 2024–25, which is half without SoloQ data. Draft slope 0.90 ± 0.06, but 1.03 in 2024 and 0.74 in 2025 with fits frozen by month, unexplained | in `tune`. The 0.5903 bar already rescaled. The rating settings were chosen on raw scores and only partly rechecked |
| All SoloQ pairs, plain or with embeddings (`data/embeddings_experiment/`) | Embeddings improved SoloQ predictions (+0.0048, lane + duo +0.0021). On 9,524 pro games in 2025 the gain over lane + duo was −0.00004 [−0.00076, +0.00068] | not adopted. Look again at the next test window |

Intervals from the Laplace approximation (the fit's curvature) on learned weights are probably ~1.3× too narrow, judging by the shuffled-champion check.

SoloQ collection: Platinum and up is fine as evidence, with higher elo counting more through learned weights. Collect everything reachable, favour recent weeks, and keep adding patches. How many patches back to use isn't decided.

</details>

<details>
<summary>Team strength, experience and recent form</summary>

I added the joint fit to the tool on December 25, 2026.
[Rules](score_hunt/RULES.md) · [Log](score_hunt/log.md) · [Confirmation](score_hunt/confirmation.txt)

Search on January 2024 to June 2025, then one run on July to December 2025 with the rule written down first (`score_hunt/RULES.md`; every setting tried is in `score_hunt/log.md`). Current model with themes and off-role term in both, weekly refits, home leagues and lane scale from earlier games only. I used up July to December 2025 for this comparison and left 2026 alone.

| step (`model/forecast.py`, `cached_walk(margins=1)`) | search, 12,945 games | confirmation, 3,799 games | verdict |
|---|---|---|---|
| Current model | 0.5951 | 0.6060 | |
| **Joint fit** + how each game was won (one number from gold, towers, kills, vision..., mix learned on 2018–23) + newcomer curve + games on the picked champion | +0.0059 [+0.0042, +0.0076] | +0.0057 [+0.0031, +0.0083] | the bulk of the gain |
| **+ second stage** (C1): newcomer curve again, team form with a 14-day half-life | +0.0082 [+0.0058, +0.0106] | **+0.0067 [+0.0029, +0.0105]** | **confirmed**. The step alone isn't: +0.0011 [−0.0009, +0.0033] |
| **+ earlier games of the same series** (C2) | +0.0110 [+0.0084, +0.0138] | **+0.0082 [+0.0036, +0.0129]** | **confirmed**. The step alone isn't: +0.0015 [−0.0009, +0.0039] |

- **It's the team side.** Joint fit, confirmation: ratings +0.0060 [+0.0033, +0.0087], draft −0.0003 [−0.0010, +0.0004]. With both teams equal, the tool's strengths hardly move (correlation 0.945, typical change 0.37 win% points).
- **Why better team strength hardly shows in the draft part:** it was controlled for already, and what the old ratings got wrong mostly averages out. They misjudged a matchup by 0.22 logits (sd), but a champion's teams on average by only 0.02 (150 champion-roles with 100+ picks). The moves go the right way: champions picked by teams the old ratings underrated lose strength (correlation −0.69; Azir mid −1.0 points, Skarner top +1.1). The draft part of a game moves by 0.05 logits, worth at most about 0.0003 even if every change were right. Search and confirmation together give +0.0002 [−0.0001, +0.0006], so the test can't tell a small improvement from none.
- **In the draft tool since 2026-12-25**, for the reason above, not because a test proved it: `strength_table.fit` uses the joint fit's team terms. The second stage is only about teams, so it isn't needed there. `SCALE` still fits: April 2024 to June 2025 gives ×1.10 and ×0.56 with the new ratings, ×1.13 and ×0.57 with the old. On 96 real 2026 drafts the best move stays the same in 62–79% of decisions, and the old best is in the new top 5 in 91–100%. The first phase's win% steps are a bit bigger: over 2 points in 22% of 246 drafts (11% before), largest step 1.54 points on average (1.43). The average step didn't change at any ban or pick, so it's spread, not a blind spot like the one at the last bans.
- The margin needs its own champion terms. With shared ones, farm-heavy champions looked strong and the gain was gone (−0.0021).
- With daily refits in both models, C1 gains +0.0062 and C2 +0.0091 on the search months. Form mostly catches up on games since the last weekly refit.
- **Next candidate, not confirmed and not in the package:** lane slope × 2, half of each game's team average taken out of the lanes, `SIGMA_SKILL` 2, margin sees 0.3 of champion strength (`la=2,kap=0.5,skill=2,dm=0.3` in `score_hunt/r1.py` on the branch `t3/find-log-loss-improvement`, like all the experiment scripts). It makes the gaps between teammates smaller. C1 gains another +0.0011 [+0.0007, +0.0014] on 2019–23 and +0.0012 [+0.0004, +0.0020] on the search months. The lane slope was chosen on the search months, the rest on 2018–23. Every step away from it did worse on 2018–23.
- **Patch notes** (wiki, 2022 on, direction and size read by rules): buffed champions do win more than the model expects, z 3.0 to 3.9, shuffled champions −2.1 to 2.2. Worth +0.0002 in log loss at most, +0.0001 inside the joint fit.
- Tried, no gain: organisation, exact five, a player's own champions, blue side over time, series effect, margin given the win, more or less drift, slope per league, full-game stats per player (the shuffled control gains as much), champions allowed to jump when changed.
- A leak in the original versions of both models remained in `data/leagues.py` at the time of this experiment. `home_leagues` picks a team's home league from the whole calendar year, later games included. 2,155 of 32,892 team-games change with the leak-free version (`score_hunt/homes.py` on the branch).

</details>

<details>
<summary>Improving the draft score</summary>

December 25–26, 2026. [Report](draft_hunt/report.md) · [Log](draft_hunt/log.md) · [Test results](draft_hunt/test2026_result.txt)

B uses information the search can evaluate for hypothetical picks. A also uses what pros
chose and how they play. In the tables, “promised” is the predicted edge and “delivered”
is the edge seen in results. `SCALE` adjusts positive and negative ratings separately.

The question was how much the draft part can gain with the team ratings held fixed (`data/draft_hunt/score.py`, 16,744 games, April 2024 to December 2025). Every setting is in `draft_hunt/log.md`. **All of these months were looked at many times, so the last versions were frozen and scored once on January to October 2026 (`draft_hunt/test2026_result.txt`, 9,832 games). Both pass:**

| | draft score 2026 | gain [95%, by series] | edges of 10–20 points: promised, delivered |
|---|---|---|---|
| previous term | 0.0082 | | 10.7, 8.7 |
| B, for the tool | 0.0115 (x1.39) | +0.0032 [+0.0018, +0.0047] | 10.7, 11.9 |
| A, for forecasts | 0.0117 (x1.43) | +0.0035 [+0.0020, +0.0051] | 10.9, 11.9 |

I ran these follow-up checks on the same games without changing the model.
- **Check for later information.** With all results, stats and drafts from July 2026 on scrambled, the forecasts of June stay the same. **Team strength.** What the new terms add doesn't go with the team rating (correlation 0.02), and what they add in the other games between the same two teams that day says little about this one (B x0.23 ± 0.22, its own draft x1.18 ± 0.18). **Robustness.** Intervals by patch, week, league and team exclude 0 too. 9 of 10 months gain.
- **Where B gained.** SoloQ pairs +0.0019, ratings from how games were won +0.0007, shifts +0.0007. Only the shifts use players' ranks, which are those of late 2026, so that part may be a bit flattered.
- **Mostly from smaller leagues.** 2026: +0.0050 there, +0.0002 ± 0.0025 in the top regions and international events (3,453 games), where the new part delivers x0.50 ± 0.28 of its size against x1.71 ± 0.21. In 2024-25 the top regions did gain (+0.0015 [0.0000, +0.0030]). Perhaps smaller leagues play more like SoloQ. One idea for the next test is to fit separate weights by league level.
- **Separate check with the tool itself** (its monthly tables and `SCALE`, roles as played, same games): 0.0123 against 0.0090 with the older term (`DRAFT_PAIRS=themes`), +0.0033 [+0.0020, +0.0047]; top regions +0.0002. `SCALE` changes neither by more than 0.0001. Its tests pass in both modes. The branch's deeper first-phase search (3 moves) isn't used: no steadier, five times slower.

The steps, on April 2024 to December 2025:

| step | draft score | verdict |
|---|---|---|
| Previous term (ratings, SoloQ lanes and duos, themes, off-role) | 0.0066 | |
| **B: every pair of the draft from SoloQ's final stats** (`model/soloq_stats.py`) instead of lanes, duos and themes, **and ratings that also see how games were won** (`model/how_won.py`) | 0.0079, +0.0013 [+0.0006, +0.0021] | built |
| B + what pros' choices say about a champion (`model/choices.py`) | 0.0084, +0.0018 [+0.0010, +0.0027] | built |
| **A: that + play styles and what changed in a champion's stats lately** (`model/styles.py`) | 0.0088, +0.0022 [+0.0013, +0.0031] | built, for forecasts only. Whether choices or styles should move a recommendation is a separate decision. I kept both out of the search |
| **B + SoloQ's latest shifts** (`model/soloq_shift.py`): how a champion did in the top lobbies of the last four weeks against its usual results | 0.0083, +0.0017 [+0.0010, +0.0026] | built, also in the tool's strengths (on since 2026-12-26). **Passed 2026** |
| **A + SoloQ's latest shifts** | **0.0091, +0.0025 [+0.0016, +0.0034]** | built, for forecasts only. **Passed 2026** |
| A + pro pairs, settledness (`draft_hunt/r78.py`) | 0.0094, +0.0028 [+0.0018, +0.0037] | not built: pro pairs add nothing where SoloQ data exists (2025: 0) |
| That + rank slope, games that look like pro games (`draft_hunt/r118.py`) | 0.0095 | not built: 0.0002, and in 2024 the slopes know later SoloQ games |
| Average of A's older version and the experiments' own ratings, with styles | 0.0098 | best measured, checked less, not built |

- **Final stats make SoloQ pairs worth it.** With wins alone a duo needs thousands of games. Gold, towers and kills say the same with less luck. A network that reads whole drafts found nothing beyond pairs on 674,000 SoloQ games, and nor did trios.
- **Pro matchups last.** SoloQ's pair values of 2025 count x0.73 ± 0.05 on pro games of 2018–23.
- **Counting a win's size as champion strength failed before** (above) because lasting style (farming, fighting) looks like strength. What works is knowing how much a lasting and a fading effect on gold says about winning: correlation 0.60 and 0.94.
- **Choices:** champions that the same few players keep coming back to do worse than their results say, champions many players just picked up do better.
- **Skill:** champions that win more at higher ranks in SoloQ (Qiyana, Nidalee, Alistar) beat their pro ratings, easy ones (Amumu, Warwick, Garen) fall short, every year since 2018. Worth 0.0002, not built.
- **What's left** is mostly how strong a champion is right now: ratings miss it by 0.08 logits (sd) per pick, because there are too few pro games. SoloQ strength, patch notes, and 40 stats say almost nothing more about it. The ratings have the right size for every role, amount of data and trend.
- **SoloQ's shifts carry over, its levels don't.** What a champion wins in SoloQ says nothing about pro play (x0.14 ± 0.21). What has just changed in the top lobbies counts x3.2 ± 0.8 in pro games of 2025, and among pro games with the same result it predicts the gold lead at 15 minutes. A month old it's worth nothing. Weak spots: only 2025 as evidence, and players' ranks are those of late 2026 (without them x1.9 ± 0.7). Reading all lobbies with a part that grows with rank, sharing between champions with alike items, and learning the pro ratings net of the shifts are all better in SoloQ or in theory and worth 0.0001 in pro games. Twice as many top lobbies would add 0.0001 to 0.0002.
- **On the tuning games (December 26):** x1.38 for forecasts, x1.26 for the tool, not x10. Champions and pairs known exactly would be worth about 0.018 to 0.025, a guess from how the misses of two games go together, so x10 (0.066) looks out of reach for a sum over champions and pairs. The strength that's missing in a given week is ordinary uncertainty from few games: no outside source found it. Daily refits instead of weekly ones add 0.0002 to the draft part.
- **`SCALE` may be a mistake.** Ratings above average deliver as much as those below in 60,510 games of 2018–23 (x0.92 ± 0.07 and x0.92 ± 0.06). The shortfall `SCALE` corrects shows in 2025 only (x0.19 ± 0.19), and in 2026 by the earlier look. Either something changed with fearless draft, or it's luck. Not changed.
- **2025 alone**, the only tuning year with monthly SoloQ tables: previous term 0.0046, B 0.0072, A 0.0079 (without the shifts 0.0065 and 0.0074).
- **Traps:** after a loss teams pick harder champions, so comparing neighbouring games of a series overstates some terms. `score.py`'s same-series check misses series that overlap with other games (951 of 3,446 pairs; `draft_hunt/series_all.py` has all). GPU sums need `torch.use_deterministic_algorithms`.

</details>

<details>
<summary>Champion scaling</summary>

December 2026. [Experiment log](scaling/log.md) · [Champion list](scaling/champion_scaling.csv)
These experiments stayed outside the tool.

I asked whether knowing when a champion is strong would help at draft time.

| question | result | verdict |
|---|---|---|
| Can scaling be measured? (win rate in SoloQ games of 35+ minutes minus games under 25, minus what an equally strong champion would show) | Yes: random halves agree 0.98, servers 0.97 to 0.99, half-years 0.80 to 0.98 (noise taken out). Without the last step every strong champion looks early, because plain strength shows x1.45 in short games and x0.45 in long ones | a lasting fact about a champion |
| Does it improve the win%? (over B, 2024–25 / 2025 alone) | Sum at pro lengths +0.00001 / +0.00002, how long this draft plays −0.00002 / −0.00003, how long games are now 0.00000 / +0.00001, all three +0.00002 [−0.00008, +0.00012] / +0.00003 [−0.00014, +0.00019]. All-early, all-late or mixed teams: nothing in SoloQ either (5 versions, \|z\| under 1.4) | no. Short and long games cancel out, and nobody knows the length beforehand (known, it would be worth 0.0022) |
| Is it true in pro games? | Yes: size x0.99 ± 0.17 of SoloQ's in 2025 by the version registered beforehand; x1.51 ± 0.22 (2018–24: x0.50 to x0.97, shuffled champions 0.00 ± 0.21) counted from the average pro game, a choice made after seeing the first. A separate crude check (plain win rates, SoloQ before July 2025, 1,409 lopsided pro games of July to December 2025): the later side won 43.0% ± 2.8 of games under 28 minutes and 59.1% ± 3.0 of those over 36. Games past 30 minutes, the quarter with the most scaling: promised 3.7 points, got 4.7 [2.2, 7.3] | can be shown as information: "if the game goes past 30 / 35 minutes", "if it ends before 28". Not "at 20 minutes" (every game gets there), and 40+ is thin |

</details>

<details>
<summary>Search, recommendations and uncertainty</summary>

Regret is the estimated win chance given up by passing over the best move. Swing measures
how much the value of a pick depends on the opponent's reply. In the blind review, I
judged picks without knowing which came from the tool. AUC measures how well a number
ranks the choices I preferred (0.5 is chance).

| question | result | verdict |
|---|---|---|
| Do high ratings deliver in later games? (`next_patch.py`) | Below 0 yes (×1.1). Above 0 only partly: ×0.75 on 2024–25, ×0.55 on 2026 | `scorer.SCALE`, a stopgap. Prediction-neutral on 2026; it makes the shown values honest |
| Why does the top fall short? (`top_causes.py`) | Not thin data, not old patches. Being counterpicked fits best but isn't significant (−0.20 [−0.57, +0.21]). Low power | no structural fix |
| Do teams that deviate from the solver lose more? (`endgame validate`) | Yes, about as much as it says: slope 3.36 [2.26, 4.44], a right model gives 2.87 [2.02, 3.79]. Champion strengths only, whole endgames | says the ratings of late picks are the right size, **nothing about the solver**: with exact values, the teams' net regret is just the draft's final value minus its value at the start. The solver rests on the brute-force tests. A few games with a penalized role caused the erroneous “6–10× weaker” finding |
| Is the table's uncertainty right? (`posterior.py`) | Full posterior draws give 1.01–1.03× the table's sd. Averaging over draws doesn't change the best move | keep the simple sd |
| What do matchups change in the endgame? | The top pick stays the same in only 20–30% of decisions, and 27% of top picks rest on under 100 pro games | shown as "little data" and a separate "maybe good" list |
| Do pros agree with the search? (2026 games, with matchups) | 60 games, 2026-12-23. First-phase picks: median rank 18 of about 21, 3.8 points of regret. First bans: rank 8, 0.3 points (1.4 with the old play-outs, mostly noise). Phase-2 bans: rank 4, 0.6 points | doesn't say who is right |
| Do high ratings deliver for champions pros have dropped? | 2024–25, the tool's own table: rare picks deliver 1.04 ± 0.22 of their rating, common ones 0.93 ± 0.07 (one standard error, a reviewer's run) | no discount. The "rare lately" label stays: pros pick rare champions when they've prepared them |
| How sure is the order of the suggestions? | True strength strays from the table by sd 0.083 [0.061, 0.101] logits in the month after the fit, as much as the table claims. So the first five suggestions are usually ties | `search.pick_confidence`: P(the best beats this one) and tied groups. Lane counters' uncertainty comes from the SoloQ fit: pro games repeat too few pairs to check it |
| Are the first-phase bans better than "ban the enemy's best champion"? (`data/ban_pilot/`, 150 games from 2025, rule fixed first) | By the model's own values, three bans together: +0.25 [+0.18, +0.33] points when both teams follow the tool, +0.87 [+0.67, +1.08] against the enemy's real picks. The simple rule is no better than not banning, because the best champion left is open to both teams. Second-phase bans: it loses 0.18 per ban, pros 0.38 | the search earns something, but less than the 0.5 points set beforehand |
| Two moves ahead or one? (same runs) | Bans and picks: +0.07 [0.00, +0.15]. Bans alone: 0.00 [−0.07, +0.07] | two stays, by the rule (cut only if the upper end was under 0.1). No more work on depth |
| Can SoloQ allow a role pros barely play? (`data/role_test/`, rule fixed first: at most 1 point fewer real teams given their real roles) | At 30% of the champion's SoloQ games: 2025 89.7 → 89.8%, 2026 91.3 → 90.7%, and 13 / 11% of the real picks that were forbidden become allowed. 20% passed on 2025 and failed on 2026 (88.3%). At 8% 2026 falls to 84.8%, because weak champions escape to roles where they're rated average. Capping them at their best proven role didn't rescue it | 30%, `scorer.SOLOQ_SHARE`. Pantheon and Zyra support are in, Annie support (12–13%) isn't |
| Why did the first phase's win% jump at every step? | One greedy play-out per move was too noisy. Judging the position directly (`search.position_value`), two moves ahead: steps along the search's own best moves 2.1 → 0.3 points, drafts about as good (−0.08 ± 0.17 and −0.30 ± 0.28 points, near-exact phase-2 value) | adopted. Averaging 16–32 play-outs still jumped and took ~90 s per draft. Learned weights for the position didn't beat the plain formula (−0.03 ± 0.06) |
| Who is right when the tool and pros disagree most about an early pick? (`analysis/blind_review.py`: 40 positions from 2026, tool before themes, answered before seeing whose pick it was) | I chose the tool 18 times, the pro 19 times and either pick 3 times (49% of 37 [33, 65]), in cases where the tool was 84–99% sure of its pick. Reasons: matchup went 15–6 to the tool, safety 8–1 to the pro. The size of the gap doesn't tell which side I take (AUC 0.6, p 0.2), nor do pick number, flex roles or how bad the worst lane matchups are. About two thirds of the average gap is champion ratings, but "simply stronger" was a reason once. With the later themes the tool still prefers its own pick over the pro's in all 37 | trust the size of early gaps less. Not a hit rate: these are the biggest disagreements of 240 games, one person's judgment, and each answer showed whose pick was whose before the next. I found early picks hard to judge. They depend heavily on the meta. No model change from 37 answers |
| Does the tool see that some champions are safer to pick blind? (I asked why Camille was offered as first pick; idea from MachineLoLing's "blindability" videos; `Scorer.swing`) | It does: the search lets the enemy answer, which cost her 2 points against the best pick. The page showed its ten best however far behind (3.6 points on average), and only out of the 20 strongest. By swing, bot and jungle are safest and top is riskiest, like in the videos, and pros pick low-swing champions before their lane opponent more often (correlation −0.43 over champion-roles of 2026). Blind picks don't do worse than the finished draft's score says: per point of extra swing −0.45 ± 0.54 points in 2024–25, +1.00 ± 0.76 in 2026 | every champion is searched (the shortlist missed the best early pick by over 0.5 points in 13% of 200), options end 2 points behind the best (`search.CLOSE`), swing is a label with limits from each fit (`server.blind_labels`), no penalty for blind picks |
| Is it better to answer a revealed enemy laner before the second bans can remove its counters? (my heuristic; pick 6 of 52 real 2026 drafts, 562 candidates, near-exact values, no results used; rule set first: change `position_value` if it undervalues matching by 0.3 points) | Yes: picks into a filled enemy lane are worth +0.36 [+0.06, +0.68] points more than the draft's other candidates, and the best pick is one in 71% of drafts (63% of candidates are). The quick estimate already sees it: it picks one in 77%, and near-exact minus quick is −0.21 [−0.47, +0.02] for them. An extra bonus makes the choice slightly worse. The enemy being able to flex makes no clear difference | no change. Averaging the PAR best champions left already discounts waiting |
| When is an early pick clearly better, not just a matter of style? (240 real 2026 drafts, first six picks, no results used) | By the tool's own numbers, almost never: its best leads the second by 0.3 points in the median and 10 options are tied with the best. It is 75% sure of its best against every other option in 1.5% of these picks | `search.clear_best`. A first version also asked for 60% pro presence. I decided against correcting for my choices or pros' choices, since pro games are what we test against |

Not worth measuring: regret against results in phase 1. For the reason in the solver row, it would mostly test the ratings again. What the search adds to a position varies by ~0.03 logits, which would take ~100,000 games to see. Which early picks are right is up to the blind review (`analysis/blind_review.py`).

</details>

<details>
<summary>How champions fit a whole team</summary>

I wanted to know how well a champion fits its team and how the teams match up as a whole. Champion traits come from SoloQ matches (`data/team_fit/`: damage by type, damage soaked, crowd control, protection, range), SoloQ says how team totals change the win rate, and one learned weight carries it to pro.

**A separate pass rule** (December 23, 2026). I asked Claude to choose the thresholds here in place of a 0.0005 gain on pro games. Pros almost never draft lopsided teams, so pro games can't show what one costs, but the tool does draft them. All three must hold:
- (a) It helps on later SoloQ games: at least 0.0002 on the last 20% by date, interval above 0.
- (b) It doesn't hurt pro predictions: 2025, walk-forward, rescaled ratings. Learned weight above 0, best estimate at least −0.0003, lower end at least −0.0010.
- (c) The tool stops drafting lopsided teams: at most 1.5× the pros' share, so 5.4%, on 1,500 teams. Lopsided = beyond the most extreme 1% of 2024 pro teams in magic share of damage (unless the enemy is easy to kill), damage soaked by the two toughest champions, or immobilizations (`lopsided.py`). None of this uses the learned term. Pros 3.6%, tool 7.4% ± 1.0 (4.1% and 15.9% if squishy enemies count too).

| try | (a) SoloQ | (b) pro 2025 | (c) lopsided |
|---|---|---|---|
| 1. bends and products of 8 team totals | +0.00075 [0.00065, 0.00086] | −0.00012 [−0.00036, +0.00011], weight +0.28 ± 0.33 | 5.5% ± 0.6: fails. No-frontline teams doubled |
| 2. the same, minus what each champion does on any team (that part is SoloQ strength, not fit) | the same model | −0.00013 [−0.00027, +0.00001], weight −0.16 ± 0.40: fails | not run at a negative weight. At SoloQ size: 4.1% ± 0.9 (434 teams) |

(± is one standard error.) Try 2 was designed after seeing try 1, and there is no third. The SoloQ size (weight 1) is about 3 standard errors away in both. Better-measured SoloQ weights don't help (try 1's term with weights up to September 2026, on 2024–25: +0.18 ± 0.15). SoloQ itself says 21% or 66% magic damage costs about 3 points against an even mix, and that one damage type hurts more against tanky teams, but only slightly.

Team against team (trait totals against each other, one-sided damage × enemy tankiness): +0.00017 [0.00012, 0.00022] on top of own-team fit in SoloQ, under its 0.0002 bar. Specific pairs across lanes (Sylas into Malphite) are under "Themes" below.

If it comes back: an own-team term fits into `endgame.lineups`, the endgame and phase-2 bans stay exact, and `data/team_fit/redraft.py` has a working first-phase shortcut. `search.pool` would need one too.

</details>

<details>
<summary>Themes and the older pair tables</summary>

These are the tables selected by `DRAFT_PAIRS=themes`. The first version passed its test.
The later refinements below were in the tool until December 26.

On December 24, 2026 I tried treating champions as themes. The themes follow from their kits (Vayne: good against tanks, weak into dive and artillery), and picks reveal a team's theme, which raises or lowers the value of every later pick. A theme says which champions to consider, not that they are good. My second idea was to find the groups from who champions win with and lose against. Work is in `data/themes/`. The table and the first two bullets were exploration, with no rule fixed beforehand. SoloQ gains are on the last 20% by date, on top of champion strength, lanes and bot-sup duos.

| approach | later SoloQ games | |
|---|---|---|
| Hand-made themes, 14 from kits (`tags.py`, Claude's draft) | +0.00051 [0.00042, 0.00059] | random tags: −0.00001 |
| 40 separate groups of similar champions | +0.00119 [0.00107, 0.00131] | |
| Every pair on its own | +0.00138 [0.00130, 0.00146] | |
| **Soft themes** (`cluster.py`): the patterns in the pair results that noise can't make, each champion with some of each | **+0.00201 [0.00187, 0.00215]** | contain about half of the tank, dive, engage, assassin and artillery tags |

- **Pros' picks agree** (`picks.py`, 85,473 picks, no results used): pros lean towards champions that SoloQ results favour against revealed enemies in other lanes (+2.4 ± 0.1; −0.4 with another game's picks) and next to revealed teammates (+1.8 ± 0.2; −0.4).
- **Pro results agree** (`soft.py`, 2024–25, one run): weight on the soft themes +0.53 ± 0.12, 2024 +0.62 ± 0.16, 2025 +0.45 ± 0.16, shuffled champions +0.12 ± 0.14. (± is one standard error.) Worth roughly 0.0005 log loss, right at the usual bar. The SoloQ games came later, so this comparison cannot establish how well the model forecasts new games.
- Stacking the same theme doesn't pay by itself: dive with dive −0.07 ± 0.04 points per pair.

- Teams of champions with *similar* results profiles do slightly worse than their pairs say (`stack.py`, SoloQ: −0.36 ± 0.05 points per sd). I generally want to stack a theme. My themes are game plans (Malphite, Yasuo and Kai'Sa share one, but sit in different groups), so this doesn't settle it.
- Champion groups for labels (`groups.py`, 12 groups): two random halves of the SoloQ games agree on them only partly (0.24, 1 = identical), no better for 6 to 20 groups. Use them as names, not in the model: soft themes predict better.

**The test** (`RULES.txt`, written first; `asof.py`, `score.py`; I approved using 2026). Tables from SoloQ games before each month, one weight learned on earlier pro games, on top of the current model:

| | games | current model | with soft themes | gain |
|---|---|---|---|---|
| Dry run, April to December 2025 | 7,767 | 0.6021 | 0.6017 | +0.0004 [0.0000, 0.0008] |
| **2026, run once** | 9,832 | 0.5903 | **0.5893** | **+0.0010 [0.0003, 0.0017]: passes** |

On 2026, teammate pairs alone give +0.0007 [0.0003, 0.0012] and enemy pairs alone +0.0005 [0.0000, 0.0010]; three shuffled controls −0.0001 to 0.0000. The weight is 0.94 to 1.16, so pro games show the full SoloQ size. The embeddings test on 2025 (table above) probably failed for lack of SoloQ data: 2 patterns against enemies stood out from noise in April 2025, 14 in October 2026. This used up 2026 for this idea: any redesign waits for the reserved games.

Added to the tool on 2026-12-24 (`soloq_themes.py`, `Scorer.themes`), replaced the same day by the improved version below. A theme value doesn't depend on roles, so search counts it for every pair and takes it out of the lane and bot-sup tables. That keeps the endgame exact. Saved blind-review keys describe the tool before themes. On 60 real 2026 drafts the best pick changed in 53% of the first six picks and 58% of the last four. The tool agrees with pros no more than before (their pick ranks 18th against 19th, and 32nd both times). Search time is still under 0.1 s for a typical pick.

**Improving the soft themes** (`data/themes_next/`, 2026-12-24, rules written first; pooled+ and lane pull are in the themes version, see the end). Gains in log loss on the last 20% of SoloQ games, which were looked at twice. Settings were chosen on the 60–80% slice with the base refit on the first 60%: about 600 settings on pair sums, 25 whole-team variants, and more in the clustering study.

| step | later SoloQ games | pro 2024–25, weight on the new part (not walk-forward, ± one standard error) | verdict |
|---|---|---|---|
| **Pooled+**: noise-aware low-rank fit (24 patterns, no hard cut) and a free value per pair (sd 0.015 against, 0.01 beside), over soft themes | +0.00058 [0.00050, 0.00066] | +0.74 ± 0.24 | recommended, same table shape |
| **Lane pull**: lane values shrink towards 1.2–1.8 × the theme value, over the step before | +0.00019 [0.00014, 0.00023] | +0.67 ± 0.51 | optional: pro games can't tell |
| Values by role, over pooled+ | +0.00022 [0.00018, 0.00027] | +0.09 ± 0.40 | not now: small, and the exact solver relies on themes not depending on roles |
| Whole team: 68 curves and products of 8 measured team totals, over pooled+ | +0.00031 [0.00024, 0.00038] | +0.43 ± 0.30 | not now: SoloQ only, the third time pro games don't confirm it. Networks on the five champions add nothing on top of the totals |
| Kit traits and co-picks as prior for the patterns, over pooled+ | +0.00009 [0.00004, 0.00014] | not run | no: under its 0.0001 bar |

- Walk-forward April to December 2025, over soft themes: pooled+ +0.00041 [−0.00005, 0.00089], which includes 0; role + lane pull +0.00062 [0.00005, 0.00119]; with the whole-team part +0.00035 [−0.00029, 0.00097]. Shuffled champions gain nothing.
- Why soft themes were beaten: the sign-flipped null puts back noise the base fit had removed, so its edge (27–31) is above the clean one (about 25), and weak patterns below the edge still carry signal.
- Clustering (`data/themes_next/clustering/`): groups add nothing to prediction. For labels, 6 groups agree 0.49 between random halves with every champion placed, against 0.37 for the method of `groups.py` at 6 groups (`stability_check.log`). Leaving out the 30% of champions without a clear home gives 0.73. Results simulated without pair effects give 0.03, so the kit traits don't create the agreement. The strongest teammate patterns pair opposites, so a game plan is a different thing from a group.

**Built, 2026-12-24**: pooled+ and lane pull, from `soloq_themes.pooled` and `lane_pull`. The first version's tables are still made (`soft=True`), to compare the two on the reserved games. Walk-forward April to December 2025, 7,767 games, tables and weights from earlier games only:

| | log loss | over the first version |
|---|---|---|
| Current model without themes | 0.6021 | |
| First version (soft themes) | 0.6017 | |
| Pooled+ | 0.6013 | +0.00044 [−0.00003, 0.00092] |
| **Pooled+ and lane pull in the themes version** | **0.6011** | **+0.00062 [0.00012, 0.00114]** |

- Lane pull over pooled+: +0.00018 [0.00003, 0.00034], its first pro result on its own. Not proof: the idea was picked after role + lane pull did well on the same months.
- Not scored on 2026, which the first version used up. The 0.5893 in `tests/test_results.py` is the first version's.
- The fit doesn't settle on one exact answer. Four times as many steps move a pair by about 0.1 win% points at most in the usual case, more with the little data of early 2025 (teammates in May 2025: correlation 0.82), with no change in what it predicts on later SoloQ games. So don't read much into 0.1 points on a single pair.
- In the tool, against the first version, on 60 real 2026 drafts (picks only): the win chance moves by 1.0 points on average and 4.0 at most, the best pick changes in 38% of the first six picks and 43% of the last four, and pros' picks rank 17th and 32nd (before: 18th and 32nd). Speed is the same. The shortlist for second bans costs 0.13 points on average and 0.4 at most over 24 states (first version, same states: 0.10 and 0.5).

**Ratings and themes fitted together, 2026-12-24** (`data/theme_ratings/`, rule written first: keep it if 2025 predictions don't get worse). Themes used to be added on top of finished ratings, so a champion that pros mostly pick into good spots got them twice. Now the theme value is one more column of the pro fit, as lanes and duos are, with every game valued by the month's own table.

- April to December 2025, 7,767 games, weekly refits for both: 0.60398 → 0.60381, +0.00018 [−0.00021, 0.00056]. Passes the rule, but isn't proof of a gain. (Daily refits give lower numbers: 0.6011 for the version before.) Not scored on 2026.
- The themes' weight rises from 0.86 to 1.09 in December 2025, and is 0.99 on all games: counting them twice had held it down.
- Ratings move by 0.2 points typically. Taliyah mid drops most (−1.0). Jhin, Galio mid and Nocturne rise most (+0.6).
- Side effect: the first phase's win% jumped by over 2 points in 26% of drafts (8% before), at the last two bans, where the search never saw the enemy answer the first pick. Looking one move further there brings it back to 8% (120 other drafts; `search.LAST_BANS`).

</details>

<details>
<summary>Plan for the reserved games</summary>

Written 2026-12-23, before anyone looked at a result from `TEST_END` on. Open them once, when I decide, with at least 5,000 games (about half a year). Fits are monthly and frozen, before the games they predict. Nothing is tuned on these games.

| question | measure | reading |
|---|---|---|
| Are predicted draft edges the right size? | Draft slope, raw strengths, ratings rescaled on earlier games. One standard error at 5,000 games: ~0.12 | 0.75 or more: fine. 0.5 to 0.75: shrink `SCALE`. Below 0.5, or an interval reaching 0: draft edges can't be trusted as they are |
| Is P(this pick beats that one) honest? | `tests/test_uncertainty.py` on these games | the interval contains the table's sd. It will be about twice as wide as on 2024–25 |
| Do rare picks deliver like common ones? | Slope of each, as in the row above | discount rare ones only if they are clearly worse (interval of the difference below 0). Low power |
| At most one new model term | Named, with its rule, before opening. Original candidate was all SoloQ pairs (10–15% chance). That idea has since had its own test | never a reason to open the games |

</details>

<details>
<summary>What I decided against building</summary>

- **Neural draft model in the tool.** Pro data gets memorized. I wanted millions of SoloQ games for this. The network tested above on 674,000 games found nothing beyond pairs.
- **Kalman-style updates** (adjusting estimates after each game). They only buy speed, and a refit takes ~15 s.
- **Expectimax** (averaging over likely pro replies). I chose minimax only.
- **Betting-odds benchmark:** no free bulk data. OddsPortal has no download, and post-draft odds are in paid feeds only.
- **Optimal builds:** item win rates are confounded, and unseen builds would need a simulator.
- **Team-specific recommendations and betting** are out of scope.

</details>

<details>
<summary>Ideas I haven’t tried</summary>

- **Patch notes:** rules that read the wiki found a real but tiny effect (above). An LLM could read sizes better, but the most it can add is small.
- **Item changes:** effect on a champion = how often it builds the item × the size of the change.
- **An asymmetric prior** instead of `SCALE`.

Parked by the review of 2026-12-23: the three above, and tracking strength from patch to patch. Two ideas touch core decisions, so I want to review results first: a second column "against typical replies" (only if a cheap test shows replies matter by 0.5 points or more), and a champion-pool overlay on the page (only if comfort holds for the same player and champion over time).

</details>

<details>
<summary>Open questions</summary>

- **Role weights.** Does giving each player one-fifth of team strength hide differences in how much each role affects the outcome? A reviewer's test on 2024–25 found no gain (−0.0003 ± 0.0005). Dropped for now.
- **Cross-role counters** such as Sylas stealing Malphite's ultimate regardless of lane (+5.8 ± 0.4 points in SoloQ): see "Themes".
- **Unusual roles.** Roles that make up 30% of a champion's SoloQ games are now allowed. Rarer flexes like Annie support need the tool to tell "unproven" from "average": how should it rate a champion in a role with almost no pro games?
- **Fearless series.** When is it worth saving a champion for a later game? With equal teams, almost never: locks hit both sides, and unlocking the best locked champion moves the next game by 0.15 points on average (a reviewer's estimate). Dropped unless teams get their own champion pools.
- Which live feed could supplement manual draft entry?
- Does Oracle's Elixir keep a player's id through a rename? If not, that player restarts at the default rating. About 1% of player slots have no id and fall back to the name.

</details>

## Data and legal note

Pro game data comes from Oracle's Elixir. Riot Games does not endorse this project.
League of Legends is a trademark of Riot Games.
