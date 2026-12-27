> An AI agent wrote this log while testing whether champions getting stronger in longer games helps predict winners. See the [short version](../README.md#results).
> The experimental scripts referenced in this work are on local branches outside this GitHub repo.

# Champion scaling: log (branch t3/champion-scaling-measure-and-test)

Scaling: how a champion's strength changes with game time. ± is one standard error, "points" are win% points, log loss as in experiments.md.
Run from the worktree's root with MAIN/.venv/bin/python and a `timeout`. Results of the scripts are kept in `data/scaling/log/` (not in git).

## Before starting
| # | what | result |
|---|---|---|
| 1 | B, the draft term the tool uses now, rebuilt with the package (`bar.py`) and read from the draft hunt's file | 0.00832 for all 16,744 games, 0.00718 for the 10,042 of 2025, both ways (largest difference per game 0.0002 logits). As in `draft_hunt/report.md`, so comparisons with it are fair |

## Part 1: the measure (SoloQ only, all 2,921,841 games of 15+ minutes)
| # | setting | result | verdict |
|---|---|---|---|
| 2 | `curves.py`: win rate by length class (15-20, 20-25, ..., 40+) per champion and role, one regression with all ten champions; strength by patch and by lobby rank taken out first; one prior over whole curves, learned from the data | two patterns explain nearly everything: strong in short games, strong in long ones | base of everything else |
| 3 | first version: slope per 10 minutes, no correction | correlation with overall strength -0.54: strong champions all look early | wrong, see 4 |
| 4 | how plain strength shows by length (`curves.fade`): a champion's changes from patch to patch, learned on one half of the games, read on the other | x1.47, 1.44, 1.06, 0.71, 0.47, 0.35 of its average size (± 0.05 to 0.14). Pro team ratings do the same, more strongly (x2.3 in games under 22 minutes, x0.2 to 0.3 in games over 40; 2018-25, no scaling in it) | the trap in the task: late games are those the better side failed to finish |
| 5 | curves counted against the role's average pick (before: against all champions, so junglers all looked early) | | fixed a bug of 3 |
| 6 | **the measure** (`measure.py`): win rate in games of 35+ minutes minus games under 25, minus what an equally strong champion would show (row 4) | correlation with strength 0.03. Comparing champions with each other gives the same correction (-0.94 per point of strength) as patch changes (-1.01) | in use |
| 7 | made-up world with known truth (`simulate.py`, 3 sizes of unseen team differences, 6 kinds of champion) | equally strong all game: 0.0 (late minus early alone: -1.4 to -1.6); early only -1.3 to -1.6; late only +1.5 to +1.8; strong in the middle -0.7 | right sign and 0 where it should be. A mid-game champion reads as slightly early |
| 8 | stability (`stability.py`), correlation with the noise taken out (plain) | random halves 0.98 (0.83); EUW, KR, NA 0.97 to 0.99 (0.83 to 0.85); half-years next to each other 0.98, 0.89, 0.95, first to last 0.81 (0.70); low and high lobbies 0.91 | a fact about the champion that changes slowly |
| 9 | without surrenders and leavers | correlation 1.03 (noise taken out) but x1.4 as large; without games under 16 minutes 1.15, x1.1 | same order; surrenders make scaling look smaller |
| 10 | second measure without any game length (`early.py`): how far behind the team is at 10-14 minutes for a champion of that strength | correlation with the measure 0.79, noise taken out 0.82 (sup 0.91, jng 0.69). Apart: Irelia, Kassadin, Nasus, Kai'Sa, Gwen jng are less early (or later) by it; Pantheon, Shaco, Galio, Rengar, Qiyana, Ornn earlier | they agree; the measure can't see a mid-game peak, the second can't see minute 40 |

## Part 2: rules, written before any scaling idea was scored on pro games
Seen of pro results so far: row 1 and the last sentence of row 4. Nothing with a champion's scaling in it.

**What scaling can add.** The straight sum is in the champion ratings already. If a side's edge from scaling grows by E per minute, knowing that a game will last m minutes more than usual is worth E x m.
E has a spread of about 0.035 logits per minute over drafts. Drafts and patches move the expected length by about a minute, so a perfectly true term would be worth about 0.0001 to 0.0002 in log loss. I expect the bar of 0.0005 to be out of reach
unless the sum itself says something the ratings miss.

**Tables.** For a month of 2025: curves, fade and length effects from SoloQ games that began at least 3 hours before its first day. The fade is averaged with the made-up world's (sd 0.25), because early tables have few games. For months of 2024 there is no
SoloQ data, so every idea is 0 there and the forecast is B's.
Edge at a length = the sum over blue's champions minus red's of (curve minus strength x fade).

**Ideas.**
1. *Sum at pro lengths.* The edge averaged over the lengths pro games had in the two years before the month. (SoloQ strength at the lengths pro games have; the straight sum.) Weight starts at 0 ± 1.
2. *How long this draft will play.* Every champion has an effect on game length in SoloQ; the ten together say how many minutes longer or shorter than usual. Idea = the edge at those lengths minus the edge at usual ones. Starts at 1 ± 1.
3. *How long games are now.* Pro length of the 60 days before the month against the two years before. Same formula. Starts at 1 ± 1.
4. *Make-up of a team*, SoloQ first: (a) square of the team's total scaling (all early or all late), (b) spread of the five, (c) its latest champion, (d) its earliest champion, (e) difference between the teams times its own size (the two teams set against each other
   beyond the sum). Each blue minus red.
   Goes on to pro games only if in SoloQ, on top of champions (free, one number each in the test games) and all pairs, it has |z| > 3 on October to December 2025 (tables from before October) and the same sign on July to September (tables from before July). It then enters with SoloQ's size
   and a weight that starts at 1 ± 1. Idea 2 is also run in SoloQ, where its size should come out as 1, but goes on anyway.
5. All that got here together.

**Weights.** As in `model/choices.py`: learned every month on all earlier pro games since 2018 (their walk-forward forecasts), next to the sizes of ratings, pairs and shifts with their usual priors. The month's own table is read back on the older games, so nothing from after the month is used.

**Score.** `data/draft_hunt/score.py`, April 2024 to December 2025, against B. Gain over B with a paired bootstrap by series, for all games and for 2025.
**Pass:** gain over B on all games of at least 0.0005 with a 95% interval above 0, and `score.py`'s other checks (better teams, same series, promised and delivered) not against it.
**Controls** for anything with a gain above 0.0002: scaling values shuffled between the champions of a role (20 times), by month and by league, and results after a month scrambled.

**Would the numbers be true?** (information on the page, no pass rule for the model)
- On pro games by length class: result = team rating, ratings, pairs, side (each with its own size per class) + lambda x (edge at that class). lambda = 1: as much as SoloQ says. 2025 with the month's own tables; 2018-24 with the table of the end of 2025 read back,
  which knows later SoloQ games: a fair check of "is it true", not of a forecast.
- The same for games that reach 25, 30 and 35 minutes.
- Win rate of the later-scaling side in short and long games, by how much later it is, against what the formula says; and its gold at 15 minutes.
- Can be shown if lambda is above 0 with its interval in both periods; at SoloQ's size only if 1 is in the interval, otherwise at the learned size.

## Part 2: results
| # | setting | result | verdict |
|---|---|---|---|
| 11 | monthly tables of 2025 (`tables.py`) | scaling as known in January 2025 correlates 0.68 with that of the end of the year, March 0.90, June 0.96. Length effects sd 0.44 minutes per pick (Bel'Veth jng -1.2, Teemo sup +1.4) | |
| 12 | **the edge on SoloQ games the tables hadn't seen** (`soloq_test.py`) | Jul-Sep, by class: x1.10, 1.02, 0.76, 0.90, 1.11, 1.00; Oct-Dec x1.01, 1.07, 0.94, 0.97, 0.89, 0.92 (± 0.03 to 0.08) | in SoloQ it's as true as it says |
| 13 | idea 2 in SoloQ: how long this draft plays | the length itself comes true (x1.08, x1.11), but the edge at that length counts only +0.15 ± 0.16 and +0.21 ± 0.15 instead of 1. A draft that plays longer is mostly a slower game, in which strengths come later too | worth 0.000003 in SoloQ. Goes on, as written |
| 14 | idea 4, make-up, 5 versions | z on Jul-Sep / Oct-Dec: total squared -0.8/+0.8, spread +0.9/-0.8, latest +1.3/-0.1, earliest -0.2/0.0, difference x size +0.3/+0.8 | **none passes** (needed 3). All early, all late or mixed: no difference beyond the sum. Not tried on pro games |
| 15 | **the ideas on pro games** (`pro_test.py`): gain over B, all 16,744 games / 2025's 10,042 | 1. sum at pro lengths +0.00001 [0.00000, +0.00003] / +0.00002 [-0.00001, +0.00004], weight +0.08 ± 0.09 by December. 2. length of this draft -0.00002 [-0.00005, +0.00002] / -0.00003 [-0.00009, +0.00003], +0.10 ± 0.31. 3. length of games now 0.00000 [-0.00003, +0.00004] / +0.00001 [-0.00005, +0.00006], +0.45 ± 0.39. 5. all three +0.00002 [-0.00008, +0.00012] / +0.00003 [-0.00014, +0.00019] | **none passes**: 0.0005 is far outside every interval. With better teams the same numbers; the same-series and promised-delivered checks don't move. No gain above 0.0002, so no controls were needed |
| 16 | **would the numbers be true?** (`truth.py`, as registered): size of the edge at the length a pro game had, 1 = as much as SoloQ says | 2025 (own month's tables) **x0.99 ± 0.17**; 2018-23 x0.38 ± 0.06, 2024 x0.71 ± 0.17 (end-of-2025 table read back). Games that reach 30 minutes: 2025 x0.79 ± 0.18, 35 minutes x1.02 ± 0.21. But by class it's lopsided: too small in short games (2025, 25-30: x1.37 ± 0.64), too big at 30-35 (x0.59 ± 0.29) | true. By the rule it can be shown, at SoloQ's size going by 2025 |
| 17 | the same without results: gold lead per 10 points of later scaling | 2025: -131 ± 14 at 10 minutes, -268 ± 26 at 15, -392 ± 42 at 20, -368 ± 60 at 25; 2018-24 -98, -213, -372, -482 | the later side is behind early in pro games too |
| 18 | **edge counted from the average pro game** (`truth2.py`). Chosen after seeing 16: the champion ratings already hold what a champion is worth over the lengths pro games have, so in pro the sides break even at about 32 minutes, not at SoloQ's 28 | by year 2018 to 2025: x0.66, 0.56, 0.77, 0.56, 0.50, 0.76, 0.97, **1.51 ± 0.22** (others ± 0.16 to 0.21). 2025 by quarter x1.18, 1.06, 2.07, 2.31; top regions x1.10 ± 0.43, others x1.64 ± 0.25; 40 shuffles of the champions 0.00 ± 0.21, largest 0.58 | true in every year and part. In 2025 rather more than SoloQ says: SoloQ's surrenders make scaling look smaller (row 9) |
| 19 | the formula for a page, equal teams: F x draft edge + the edge past t minutes; F from 2018-24, scored on games of 2025 that lasted that long | past 30 (5,818 games): F 0.85, scaling gains +0.0015 [+0.0003, +0.0027], size x1.22 ± 0.29; quarter with the most: promised 3.7 points, got 4.7 [2.2, 7.3]. Past 35 (2,544): F 0.74, +0.0039 [+0.0013, +0.0065], x1.42 ± 0.30, promised 5.4, got 8.3 [4.4, 12.2]. Past 25: +0.0002 [-0.0002, +0.0005]. Ending before 28 (2,218): F 1.22, +0.0036 [+0.0015, +0.0055], x1.92 ± 0.43 | honest from 30 minutes on and for games that end early. Nearly every pro game reaches 20 (10,011 of 10,042), so "at 20 minutes" says nothing; past 40 there are only 890 games |
| 20 | if every game's length were known beforehand | scaling would be worth 0.0022 [0.0013, 0.0031] on 2025 | why it doesn't help the win%: nobody knows the length, and the short and the long games cancel out |
| 21 | the list with every pair of the draft taken out (`with_pairs.py`) | correlation 0.998, typical change 0.2 points, largest 1.0 (Taliyah jng) | it's the champion, not its partners or opponents |

**Count.** Part 1: 8 variants of the measure and its checks, none chosen by looking at champion names. Part 2: 6 ideas in SoloQ, 4 runs on pro games, no other settings tried. "Would it be true": the registered version and one more (row 18).
Nothing from 2026 pro games was read for a result; the champion list (`data/scaling/champion_scaling.csv`, not in the repo) uses SoloQ games of 2026, the pro tests only SoloQ games from before their month (or before 2026, where it says read back).
