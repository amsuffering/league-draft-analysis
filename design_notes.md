# Design notes: what was tried and decided

Only what the code can't show. How things work is in the module docstrings, data rules and current results are in `tests/`, and thresholds are explained at their constants. Add a row for each new result, and replace a row when a later result overturns it.

For the longer experiment write-ups that predate this summary, run `git show 178114a:design_notes.md` and search for the experiment.

**Reading the numbers.** Log loss: lower is better. "Tuning" is 2024–25 with weekly refits, where draft model v1 scores **0.6029** and no draft terms 0.6083. "2026" is the test year (current numbers: `tests/test_results.py`). Gains are in log loss, [95% interval]. Flags belong to `draft_model` unless noted.

## Player ratings

| tried | result | verdict |
|---|---|---|
| OpenSkill (`levels --engine openskill`) | 2026: 0.6254, Elo 0.6184. Worse rankings too (Faker #25) | dropped |
| Elo, newcomers start at their league's average (`--engine elo-league-start`) | 2026: 0.6244 | dropped |
| Two-pass Elo with league-adjusted expectations | LCKC came out above LEC, Thayger (LFL) still #8 | dropped, not in the code |
| Lane-stat ratings (`stat_ratings.py`) | The only ranking that keeps tier-2 players out of the top 10, partly by construction. Predicts same-league games worst: 0.658, Elo 0.624, joint ratings 0.613 | not used as ratings; the stats feed the joint ratings |
| One regression of lane stats on league offsets + player skill | Tier-2 leagues as strong as their tier 1 (career growth, weak transfer links) | dropped |
| **Joint ratings with lane stats** (`joint_ratings.py`) | 2026: 0.5969, wins only 0.6073, Elo 0.6184 | **in use** (Arvind, 2026-11-26). Lane stats needed a champion term: farm-heavy champion pools inflated ratings by up to ~200 points |
| Joint: plain random walk for skill | Tuning 0.6220 vs 0.6198: the longest-tenured player absorbs a team's success | dropped |
| Joint: teammates pulled toward each other | Tuning 0.6148 vs 0.6114, squashed league gaps | dropped |
| Joint: rank by a 95% lower bound; more lane weight or style freedom | Same order; worse prediction | dropped |

Rules from Arvind: a tier-2 player near the top 10 disqualifies a *ranking* (not a prediction input). Player rankings, if ever shown, are split by role and probably by league, because the data can't separate teammates or compare roles.

## Draft model

| tried | result | verdict |
|---|---|---|
| **Champion × role strength per patch** (v1) | 2026: +0.0055 [+0.0036, +0.0074] over ratings | **in use** |
| Champion prior spread at 40 patches (v1, `tune --sigma 0.08 0.12 0.15 0.25 --revert 40`) | Tuning log loss in order on 20,245 games was 0.60321, **0.60287**, 0.60308, 0.60518. Gain for 0.12 over 0.15 was +0.00021 [−0.00006, +0.00046] | Keep 0.12. Only 0.25 was clearly worse when resampling series |
| Presence: pick and ban rate (`--half-life`) | Tuning 0.6028–0.6029. Weights slightly negative: popular champions don't win more once team strength is in | left out |
| Lane counters and cross-role counters from pro games (`--lane-sd`, `--cross-sd`) | Tuning 0.6025, 2026 +0.0001 [−0.0003, +0.0006]. Median pair: 4 games | left out; learned from SoloQ instead |
| Same-team pairs from pro games (`--syn-sd`, `--syn-other-sd`) | Tuning 0.6029 at best | left out; duos learned from SoloQ instead |
| Embeddings and low-rank interactions from pro games (`synergy.py`) | Tuning 0.6028 at best. Each family either collapses to zero or overfits | closed: pro data has no interaction signal beyond single champions |
| **Off-role term** (`--offrole`) | Tuning unchanged, but a role under 5% of a champion's picks costs −0.054 ± 0.023 logits (~1.5 win% points) | **in the tool's tables** (Arvind), so an unseen role isn't rated average |
| Counterpick order per role, lateness per champion (`--order`, `--late-sd`) | Tuning 0.6029–0.6036. No strength moves by more than ~0.026 logits | left out. Low ratings of Jhin, Pantheon, Azir or Ryze aren't a blind-pick artifact: they underperform even with the counterpick |
| Reworks cut or loosen a champion's history (`--jump`) | Tuning 0.6029–0.6031, also flat on games just after an update | optional, off. Look again once SoloQ or patch notes carry strength across patches |
| SoloQ strength on the same patch (`--soloq`) | 1.2M games: tuning 0.6033–0.6037, weights within 1 sd of 0 | no signal; 2026 not spent |
| SoloQ strength smoothed over patches (4-patch half-life, 2.9M games, `data/soloq_prior_experiment/`) | Feb–Dec 2025, on top of the current model: +0.0002 [−0.0001, +0.0004], needed 0.0005. Rare picks, where it should help most: weight +0.28 [−0.41, +0.99], and 23% of shuffled champions reach it | not adopted; 2026 not spent. Look again with more pro games to learn the weight from. Aug–Dec alone gave +0.0005 [−0.0001, +0.0012], but that split was picked afterwards |
| **SoloQ lane counters + bot-sup duos** (`--pairs 1`) | 2025: +0.0007 [+0.00002, +0.0013]. 2026: +0.0012 [+0.0005, +0.0019]. Shuffled champions never reach the weight in 300 tries | **in use**, the current bar |
| SoloQ pairs matched to the patch or quarter | SoloQ gain (×1e-4): all patches +16.1, same quarter +3.4, same patch +0.3 | one value over all patches |
| All SoloQ pairs, plain or with embeddings (`data/embeddings_experiment/`) | Embeddings improved SoloQ predictions (+48e-4, lane + duo +21e-4). On 9,524 pro games in 2025 the gain over lane + duo was −0.00004 [−0.00076, +0.00068] | not adopted. Look again at the next test window |

Intervals from the Laplace approximation (the fit's curvature) on learned weights are probably ~1.3× too narrow, judging by the shuffled-champion check.

SoloQ collection (Arvind): Platinum and up is fine as evidence, with higher elo counting more through learned weights. Collect everything reachable, favour recent weeks, and keep adding patches. How many patches back to use isn't decided.

## Draft tool

| question | result | verdict |
|---|---|---|
| Do high ratings deliver in later games? (`next_patch.py`) | Below 0 yes (×1.1). Above 0 only partly: ×0.75 on 2024–25, ×0.55 on 2026 | `scorer.SCALE`, a stopgap. Prediction-neutral on 2026; it makes the shown values honest |
| Why does the top fall short? (`top_causes.py`) | Not thin data, not old patches. Being counterpicked fits best but isn't significant (−0.20 [−0.57, +0.21]). Low power | no structural fix |
| Do teams that deviate from the solver lose more? (`endgame validate`) | Yes, about as much as it says: slope 3.36 [2.26, 4.44], a right model gives 2.87 [2.02, 3.79]. Champion strengths only, whole endgames | A few games with a penalized role caused the erroneous “6–10× weaker” finding |
| Is the table's uncertainty right? (`posterior.py`) | Full posterior draws give 1.01–1.03× the table's sd. Averaging over draws doesn't change the best move | keep the simple sd |
| What do matchups change in the endgame? | The top pick stays the same in only 20–30% of decisions, and 27% of top picks rest on under 100 pro games | shown as "low: maybe" and a separate "maybe good" list |
| Do pros agree with the search? (2026 games, with matchups) | 60 games, 2026-12-23. First-phase picks: median rank 18 of about 21, 3.8 points of regret. First bans: rank 8, 0.3 points (1.4 with the old play-outs, mostly noise). Phase-2 bans: rank 4, 0.6 points | doesn't say who is right |
| Do high ratings deliver for champions pros have dropped? | Unproven: 1.41 [−0.64, 3.40] of the rating (996 picks), 0.90 [0.39, 1.33] for common ones | "rare lately" label |
| Why did the first phase's win% jump at every step? | One greedy play-out per move was too noisy. Judging the position directly (`search.position_value`), two moves ahead: steps along the search's own best moves 2.1 → 0.3 points, drafts about as good (−0.08 ± 0.17 and −0.30 ± 0.28 points, near-exact phase-2 value) | adopted. Averaging 16–32 play-outs still jumped and took ~90 s per draft. Learned weights for the position didn't beat the plain formula (−0.03 ± 0.06) |

Not measured: regret against results in phase 1 (needs far more games).

## Decided not to build for now

- **Neural draft model:** only with millions of SoloQ games. Pro data gets memorized.
- **Kalman-style online updates:** they only buy speed, and a refit takes ~15 s.
- **Expectimax against typical pro behaviour:** declined by Arvind. Minimax only.
- **Betting-odds benchmark:** no free bulk data. OddsPortal has no download, and post-draft odds are in paid feeds only.
- **Optimal builds:** item win rates are confounded, and unseen builds would need a simulator.
- **Team-aware evaluation, betting:** out of scope. Cloud budget, if ever needed: up to ~$100/month.

## Ideas not tried

- **Patch notes:** an LLM extracts structured changes (champion, ability, size, buff or nerf) as a prior on the strength change. Test: does it beat "no change" on a patch's first days?
- **Item changes:** effect on a champion = how often it builds the item × the size of the change.
- **An asymmetric prior** instead of `SCALE`.
- **"P(this pick really beats that one)"** per recommendation, from the posterior draws.

## Open questions

- **Role weights.** Does giving each player one-fifth of team strength hide differences in how much each role affects the outcome?
- **Cross-role counters.** How can the model capture interactions like Sylas stealing Malphite's ultimate regardless of lane? The all-pairs experiment above left the value of individual counters unresolved.
- **Unusual roles.** Could SoloQ play justify a labeled suggestion like Nasus jungle when pro games provide little evidence? Only pro picks currently determine role eligibility.
- **Fearless series.** When is it worth saving a champion for a later game? Estimating that value requires modeling future drafts, the chance of reaching each game and which champions earlier drafts lock out.
- Which live feed could supplement manual draft entry?
- Does Oracle's Elixir keep a player's id through a rename? If not, that player restarts at the default rating. About 1% of player slots have no id and fall back to the name.
