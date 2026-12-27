> An AI agent wrote this log while testing ways to predict results with the actual players. See the [short version](../README.md#results).
> The experimental scripts referenced in this work are on local branches outside this GitHub repo.

# Log of the log loss hunt (branch t3/find-log-loss-improvement)

Search games: January 2024 to June 2025, weekly refits, ratings rescaled on earlier months (`draft_model.rescale_ratings`), so scores start in
April 2024: 12,945 games. Current model (v1 + SoloQ pairs) there: **0.59555**. Gain = current minus new, [95% interval by series].
July to December 2025 is untouched until the one confirmation. Nothing here reads a game from 2026 (`common.load_games` stops at 2025-12-31).

**Mishap, 2026-12-24 22:09.** I stopped a run of mine with `pkill -x python`, which matches every Python process by name. It also killed the live
page (localhost:8765) that had to stay up. Restored about 4 minutes later with its own launch command (frozen copy of f75718d). Any other Python process
running at that moment would have been killed too; I know of none. Since then only by recorded PID.

| # | setting | gain | notes |
|---|---|---|---|
| 0 | daily instead of weekly refits (cached runs of the current model) | +0.00296 [+0.00159, +0.00443] | reference only: never mix schedules |
| 1 | margin of victory as a second observation, champion strength shared (`m_all_1_1`) | -0.00206 [-0.00459, +0.00034] | champion style (farm, kills) leaks into the draft part: slope 0.50 |
| 2 | the same, margin has its own champion terms (`m_all_1_1_oc0.1_dm0`) | **+0.00320 [+0.00182, +0.00465]** | first lead |
| 3 | margin 0.3 win weight (`m_all_0.3_1`) | +0.00131 [-0.00067, +0.00342] | the win is the only source for champions: draft part shrinks |
| 4 | margin given the win, no double counting (`cond=1`) | +0.00146 [-0.00026, +0.00326] | weight 1.5: +0.00053 [-0.00167, +0.00280]. Worse than the plain margin |
| 5 | margin + one effect per series, sd 0.7 | +0.00238 [+0.00099, +0.00381] | worse than without; overconfidence isn't from series clustering |
| 6 | margin, skill sd 1.5 and return time 40 months | -0.00090 [-0.00247, +0.00075] | lasting skill differences matter |
| 7 | margin, lane stats at half weight | +0.00226 [+0.00067, +0.00387] | keep lanes at 1 |
| 8 | same-series surprise as a second stage on the current model (`series.py`) | +0.00270 [+0.00141, +0.00393] | same-series information, reported separately. Shuffled +0.0003 [-0.0004, +0.0010] |
| 9 | 15 unseen features, one at a time, second stage (`feats.py`) | rookies +0.00251 [+0.00122, +0.00390], never played the champion +0.00102 [-0.00004, +0.00211], experience +0.00050 | the other 12 within ±0.0007 with 0 inside or worse: rest, roster changes, form, head-to-head, off-role... All together +0.00234 |
| 10 | newcomer curve inside the joint fit, current model (`nw=1`) | +0.00027 [-0.00031, +0.00084] | the fit looks back, so it hardly needs it |
| 11 | margin + newcomer curve inside the fit (`s=all,mw=1,oc=0.1,nw=1`) | **+0.00516 [+0.00360, +0.00679]** | best so far |
| 12 | second stage on the current model (`stack.py`; weights from 2018 on, every past month): newcomer curve | +0.00310 [+0.00163, +0.00486] | rookies +0.00247, never on champion +0.00107, log career +0.00110; rating x {newcomers, cross-league, later game, playoffs}, cubed rating, back after 60 days: all within ±0.0002. Whole stage vs current +0.0024 to +0.0028 |

`B` = margin (all stats, weight 1, own champion terms sd 0.1) + newcomer curve + champion familiarity, all inside the joint fit.

| # | setting | gain over the current model | notes |
|---|---|---|---|
| 13 | **B** | **+0.00557 [+0.00393, +0.00725]** | team side +0.00521 [+0.00356, +0.00692]; draft side alone +0.00002 on the old ratings, +0.00036 on the new ones |
| 14 | B, skill sd 3.5 | +0.00495 [+0.00297, +0.00694] | |
| 15 | B, return time 300 months (now 120) | +0.00562 [+0.00398, +0.00731] | same as B |
| 16 | B, margin also sees 0.3 of champion strength (`dm=0.3`) | +0.00567 [+0.00403, +0.00738] | +0.0001 over B |
| 17 | B + organisation effect per year, sd 0.4 | +0.00522 [+0.00332, +0.00712] | no |
| 18 | B + effect of the exact five, sd 0.4 | +0.00404 [+0.00212, +0.00597] | no |
| 19 | B + blue side advantage per half year, sd 0.2 | +0.00542 [+0.00372, +0.00714] | no |
| 20 | B, margin weight 1.5 | +0.00556 [+0.00364, +0.00753] | flat |

Same-series information (later games of a series only; the earlier games are over before the draft), on the current model, `series2.py`:

| # | setting | gain, all games | later games only |
|---|---|---|---|
| 21 | surprise of the results so far | +0.00256 [+0.00140, +0.00371] | +0.00555 |
| 22 | surprise of the size of the wins | +0.00327 [+0.00187, +0.00464] | +0.00711 |
| 23 | both | +0.00362 [+0.00218, +0.00506] | +0.00787 |
| 24 | both and how far to trust the pre-series rating | +0.00405 [+0.00242, +0.00564] | +0.00879 [+0.00517, +0.01235] |

| # | setting | gain over the current model | notes |
|---|---|---|---|
| 25 | B, own champion sd 0.2 | +0.00554 [+0.00392, +0.00722] | flat |
| 26 | B + a player's own edge on a champion, sd 0.2 (`pch`) | +0.00388 [+0.00187, +0.00593] | no: every extra free effect makes it worse |
| 27 | B + second stage: career bins, weights from 2018 on | +0.00663 [+0.00461, +0.00887] | +0.00106 [-0.00014, +0.00225] over B. 23 other features on top of B: only newcomer counts help (+0.0009 to +0.0013) |
| 28 | B + same-series second stage (results, sizes, trust) | +0.00889 | +0.00332 [+0.00200, +0.00463] over B, later games +0.00721 [+0.00432, +0.01012]. Same-series information |
| 29 | B + home league level per half year, sd 0.4 (`lgy`) | +0.00585 [+0.00415, +0.00765] | +0.0003 over B, not taken: small |
| 30 | B, champion spread 0.16 (now 0.12) | +0.00471 [+0.00299, +0.00641] | worse |
| 31 | B, champion return time 100 patches (now 40) | +0.00554 [+0.00382, +0.00733] | flat |
| 32 | B, margin weights learned against B's own 2018-2023 forecasts | +0.00555 [+0.00383, +0.00730] | flat, keep the simpler one |
| 33 | B + fast ratings updated game by game (`quick.py`), 6 versions in the second stage | team, step 0.1: +0.00076 [+0.00011, +0.00140]; per player -0.0002 to +0.0002 | recent team form carries something |
| 34 | B + team form (`form.py`), 7 versions | half-life 14 days +0.00059 [-0.00028, +0.00129]; the others +0.00003 to +0.00052 | |
| 35 | **C1 = B + newcomer curve and 14-day team form as a second stage** (`stage2.py`) | **+0.00786 [+0.00548, +0.01036]** | +0.00229 [+0.00099, +0.00356] over B |
| 36 | **C2 = C1 + same-series stage** | **+0.01071 [+0.00802, +0.01347]** | same-series information: +0.00285 [+0.00153, +0.00416] over C1, later games +0.00597 |

Stopped before a result: B with each game's rating shrunk by its own uncertainty (`unc.py`, over 14 minutes).

| # | setting | gain over the current model | notes |
|---|---|---|---|
| 37 | B, rookie spread 1.2 (now 1.8) | +0.00532 [+0.00349, +0.00718] | flat |
| 38 | B, extra drift in the first 6 months of a career, sd 0.4 | +0.00553 [+0.00387, +0.00721] | flat |
| 39 | B, extra drift over the winter break, sd 0.4 | +0.00553 [+0.00385, +0.00726] | flat |
| 40 | B with final stats only, no 10-25 minute stats | +0.00507 [+0.00341, +0.00665] | a little worse |
| 41 | C1 and C2 with the second stage's inputs frozen at the start of each week | +0.00713 [+0.00508, +0.00937], +0.01018 [+0.00764, +0.01279] | fresher inputs explain little |
| 42 | control: margins swapped between games with the same winner, stat set and half year | -0.00690 [-0.00908, -0.00475] | no gain from shuffled margins |

**Attacks on C1 and C2 (an Astra review, each number reproduced or checked here).** A bug in my confirmation script (rescaling learned on months without the second
stage), lane stats scaled with later games, inactive theme tables, bootstrap groups: all fixed before any confirmation. 646 games with a player without an id gain 0.052
each: amateur newcomers in Japan's 2025 open events (won 39%, the current model expected 47%). Not a leak (their career counts use only earlier games), but unusual, so the
rule requires the gain without them: B +0.00426 [+0.00276, +0.00583], C1 +0.00556 [+0.00344, +0.00779], C2 +0.00854 [+0.00598, +0.01122]. Left as is: 8 games start while a
game of the week before is still running (both models see its result). Whole-week resampling and leaving out the three best leagues don't change the conclusion.

| # | setting | gain over the current model | notes |
|---|---|---|---|
| 43 | control: career and champion counts swapped between games of the same month | +0.00331 [+0.00192, +0.00473] | what margins give alone (row 2): shuffled counts add nothing |
| 44 | B, champion spread 0.09 | +0.00578 [+0.00413, +0.00741] | +0.0002 over B, draft slope 1.01 ± 0.08 instead of 0.85. Found after the rule was committed, so not in C1 or C2 |
| 45 | B, win weight 0.7 | +0.00561 [+0.00384, +0.00734] | flat |

The package (`ratings/margins.py`, `ratings/experience.py`, `joint_ratings.Model`, `model/forecast.py`) gives the same forecasts as this test bench: joint fit within
1e-8 logits (`same.py`), C1 and C2 within 1e-12 (`same2.py`).

**Final search result**, strict settings (`final.py`: full current model with themes and off-role term, leak-free home leagues and lane scale in both), current model 0.59512:

| | gain | |
|---|---|---|
| B, joint fit only | +0.00588 [+0.00419, +0.00756] | team side +0.00549 [+0.00381, +0.00714], draft side +0.00040 [+0.00000, +0.00080] |
| **C1** | **+0.00815 [+0.00583, +0.01056]** | whole weeks resampled: [+0.00483, +0.01204]. First games of a series +0.0131, later ones +0.0028 |
| **C2** | **+0.01096 [+0.00838, +0.01381]** | whole weeks: [+0.00745, +0.01522] |

## Confirmation: July to December 2025, run once (2026-12-24 23:16), rule in `RULES.md`, full output in `confirmation.txt`

Full current model 0.60595 on 3,799 games. **C1 +0.00673 [+0.00290, +0.01046]: confirmed, major. C2 +0.00824 [+0.00362, +0.01293]: confirmed, major.**
With every player's id known (3,739 games): C1 +0.00604 [+0.00231, +0.00981], C2 +0.00751 [+0.00299, +0.01217]. Whole weeks resampled: C1 [+0.00310, +0.01028], C2 [+0.00470, +0.01211].
- Joint fit alone (B): +0.00566 [+0.00312, +0.00827]. Team side +0.00596 [+0.00326, +0.00873], **draft side -0.00030 [-0.00103, +0.00044]: not confirmed**.
- The steps after B aren't confirmed one by one: C1 over B +0.00107 [-0.00094, +0.00326], C2 over C1 +0.00151 [-0.00094, +0.00394].
- Weak spots: games without 15-minute stats (LPL, 300) -0.00533 [-0.01259, +0.00200] for B, and December (-0.0017 on 134 games).
July to December 2025 is spent. From here on, only January 2024 to June 2025.

## After the confirmation: search months only (from 23:20)

| # | setting | gain over the current model | notes |
|---|---|---|---|
| 46 | B, C1, C2 against the current model, **both refitted daily** (`daily.py`) | +0.00524 [+0.00351, +0.00691], +0.00621 [+0.00385, +0.00850], +0.00913 [+0.00659, +0.01175] | smaller than with weekly refits, still there |
| 47 | B, champion spread 0.09, margin sees 0.3 of champion strength | +0.00591 [+0.00426, +0.00753] | draft slope 1.00 |
| 48 | the same, spread 0.07 (without `dm`) | +0.00555 [+0.00382, +0.00730] | |
| 49 | B, spread 0.09, league level per half year | +0.00607 [+0.00429, +0.00780] | |
| 50 | B, spread 0.09, return time 20 patches | +0.00542 [+0.00369, +0.00710] | worse |

LPL and other games without 15-minute stats, the weak spot of the confirmation (-0.0053), gain in the search months: B +0.00399 [+0.00017, +0.00798] on 1,266 games. Probably noise.

**What's left on top of C1** (`left.py`, 11 groups of terms: slope and side per league, side per half year, slope by month, by game of the series, early in a league's
year, draft slope in later games, draft x mismatch, form x league size, bent ratings, winner's side): all between -0.0006 and +0.0002, except the rating slope per
game of the series, +0.00055 [-0.00003, +0.00107], which C2 already covers.

**Patch notes** (`wiki_patches.py`, `patches.py`, `notes.py`): 95 patch pages from the wiki, January 2022 on, one plain page at a time with 3 s pauses. (My first request went to
`api.php`, which the site's robots.txt closes. Not used again.) Each "increased to A from B" line counts log(A/B), signed, hotfixes and bug fixes left out. Four definitions, fixed before
any result. Second stage on B, 40,053 games:

| # | sum over the picks | weight | shuffled champions (8 tries), z | gain over B |
|---|---|---|---|---|
| 51 | this patch only | +0.060 ± 0.019 (z 3.2) | -2.1 to 0.9 | +0.00019 [-0.00001, +0.00039] |
| 52 | earlier patches too, fading 0.7 per patch | +0.041 ± 0.014 (z 3.0) | -1.5 to 1.7 | +0.00006 |
| 53 | fading like the champion chain | +0.018 ± 0.005 (z 3.5) | -1.3 to 1.7 | +0.00005 |
| 54 | direction only, fading 0.7 | +0.025 ± 0.007 (z 3.9) | -1.0 to 2.2 | +0.00020 [-0.00010, +0.00049] |

Same size in 2022-23 and in the search months. A real signal, worth almost nothing in log loss. Inside the joint fit (spread 0.09, `dm=0.3`, row 47 is the reference):

| # | setting | gain over the current model | notes |
|---|---|---|---|
| 55 | direction, fading 0.7 | +0.00599 [+0.00434, +0.00760] | +0.0001 over row 47 |
| 56 | sizes, fading like the chain | +0.00577 | |
| 57 | this patch + direction | +0.00602 [+0.00436, +0.00762] | +0.0001 |
| 58 | row 55 with other champions' notes | +0.00584 | control |
| 59 | changed champions may jump, sd 0.06 | +0.00546 | worse |
| 60 | 55 and 59 | +0.00559 | worse |

**Individual evidence from the whole game** (`indiv.py`: final stats against the direct opponent, minus the team average, weights learned before 2024 on skills from a fit without lane stats):

| # | setting | gain over the current model | notes |
|---|---|---|---|
| 61 | B + weight 1 | +0.00487 [+0.00257, +0.00715] | worse |
| 62 | B + weight 1, lasting style offset sd 3 | +0.00594 [+0.00408, +0.00791] | |
| 63 | B + weight 0.4 | +0.00580 | |
| 64 | B + weight 0.5, style 3 | +0.00606 [+0.00428, +0.00786] | |
| 65 | **control: weight 1, values shuffled between games** | +0.00580 [+0.00396, +0.00768] | the same gain, so no information in the stats: any pull of teammates towards each other helps a little |

**The scale of margin and lanes** (`linear.py`, `lanecal.py`, `lanecor.py`). The margin is linear in the pre-game forecast with constant noise, but real win odds grow only 0.67-0.71 as fast:

| # | setting | gain over the current model | notes |
|---|---|---|---|
| 66 | B, margin slope x 1.6 | +0.00201 | rating slope 0.92 |
| 67 | the same, margin weight 0.5 | +0.00247 | |
| 68 | margin slope x 1.6, lane slope x 1.5 | +0.00446 | |
| 69 | everything on the scale of real odds (margin and lane slope x 1.55, prior spreads x 0.65) | +0.00608 [+0.00421, +0.00794] | rating slope 1.02: no rescaling needed. Over B +0.00051 [-0.00015, +0.00118] |
| 70 | the same with champion spread 0.09 | +0.00611 [+0.00422, +0.00804] | |
| 71 | 69 with prior spreads x 0.5 | +0.00509 | |
| 72 | margin and lane slope x 1.3, spreads x 0.65 | +0.00575 | |
| 73 | B, lane slope x 0.7 | +0.00342 | |
| 74 | B, lane slope x 1.5 | +0.00737 [+0.00549, +0.00911] | |
| 75 | **B, lane slope x 2 (`la=2`)** | **+0.00784 [+0.00574, +0.00980]** | |
| 76 | B, lane slope x 3 | +0.00715 [+0.00466, +0.00944] | |
| 77 | 69 with lane slope x 2.3 | +0.00707 | |
| 78 | 69 with lane slope x 3.2 | +0.00700 | |
| 79 | current model, lane slope x 1.5 | +0.00147 [+0.00082, +0.00214] | |
| 80 | current model, lane slope x 2.2 | +0.00101 | |
| 81 | B, margin counts only beyond the game's lanes | +0.00207 | the "clean" version is much worse: teams with a lasting lane lead are punished for it |
| 82 | the same, lanes share noise | +0.00161 | |
| 83 | B, lanes share noise (kappa 0.215, measured before 2024) | +0.00602 [+0.00429, +0.00769] | |
| 84 | lane slope x 2, half of the team average taken out of the lanes | +0.00816 [+0.00599, +0.01029] | |
| 85 | lane slope x 2, only gaps within a team | +0.00787 [+0.00554, +0.01022] | lanes say nothing about the team that the margin doesn't |

Lane leads per unit of predicted skill gap, out of sample over 2018-2023: 0.91 ± 0.01 of the fit's own slope, so the slope isn't wrong as a measurement. Doubling it helps because it halves
the gaps between teammates and pins them down harder. A choice made on the search months, so it needs its own check.

| # | setting | gain over the current model | notes |
|---|---|---|---|
| 86 | lane slope x 2, lane weight 0.5 | +0.00800 [+0.00591, +0.00998] | flat |
| 87 | lane slope x 2, lane style sd 0.5 | +0.00754 | |
| 88 | lane slope x 2, champion spread 0.09 | +0.00797 [+0.00588, +0.00996] | draft slope 1.05 |
| 89 | **row 75 on 2018-2023, which played no part in choosing it** (`old.py`): over B | **+0.00177 [+0.00136, +0.00221]**, 58,149 games | each of the six years positive (+0.0006 to +0.0024) |
| 90 | row 75 + second stages (`stage2.py`) | C1 +0.00867 [+0.00610, +0.01115], C2 +0.01156 [+0.00888, +0.01444] | C1 without it: +0.00786, C2 +0.01071 |

**Strict settings, search months** (`final2.py`), confirmed version against the same with lane slope x 2: joint fit +0.00210 [+0.00107, +0.00313], C1 +0.00063 [-0.00007, +0.00131], C2 +0.00068 [+0.00008, +0.00127].
C1 on 2019-2023 (`c1_old.py`): +0.00039 [+0.00009, +0.00070]. The second stage already covers most of what the lane slope brings.

**Second stage on 2019-2023** (`stage_old.py`, on row 75, 50,766 games, weights from earlier months): C1 over the joint fit +0.00091 [+0.00041, +0.00140], of it the form +0.00073 [+0.00034, +0.00113] and the newcomer curve
+0.00018 [-0.00011, +0.00047]. 14 variants: form half-life 7 days +0.00027, 30 days -0.00026, 60 days -0.00046, 7 and 45 days +0.00020, prior of 1 or 8 games +0.00005 and -0.00007, form of the results -0.00012, players' form -0.00002, team and
players -0.00001, champion familiarity +0.00001, rating slope per league -0.00165, rating x later game +0.00035, draft slope +0.00004, bent rating -0.00001. On the search months (`c1_new.py`): 7 days +0.00012
[-0.00011, +0.00035], 4 days +0.00039 [-0.00003, +0.00083]. The shorter the better: form stands in for the games since the last weekly refit.

**Other settings on 2018-2023, one at a time against row 75** (`scan.py`, 58,149 games, joint fit):

| # | setting | gain |
|---|---|---|
| 91 | champion spread 0.09 | -0.00014 [-0.00036, +0.00007]: the lead of rows 44 and 47 doesn't hold |
| 92 | margin sees 0.3 of champion strength | +0.00010 [+0.00003, +0.00017] |
| 93 | league level per half year | -0.00017 [-0.00038, +0.00005]: the lead of rows 29 and 49 doesn't hold |
| 94 | half of the team average taken out of the lanes (`kap=0.5`) | +0.00046 [+0.00019, +0.00073] |
| 95 | skill spread 2 (now 2.5) | +0.00030 [+0.00015, +0.00044] |
| 96 | rookie spread 1.2 | -0.00001 |
| 97 | drift at a league change 0.6 | -0.00007 |
| 98 | return time 60 months | -0.00104 |
| 99 | lane slope x 2.6 | -0.00006 |
| 100 | lane weight 0.5 | +0.00024 [+0.00006, +0.00043] |
| 101 | margin weight 1.6 | -0.00020 |
| 102 | margin's own champion spread 0.2 | +0.00001 |

**Best combination, picked on those years and then checked once on the search months: `la=2,kap=0.5,skill=2,dm=0.3`** (row 103).
2018-2023, joint fit: +0.00066 [+0.00031, +0.00099] over row 75, C1 the same. Search months: C1 +0.00907 [+0.00651, +0.01153] over the current model, **+0.00121 [+0.00041, +0.00201] over the confirmed C1**.
Not confirmed: that needs new games.

**Around row 103 on 2018-2023** (joint fit, gain over it): skill spread 1.5 -0.00023, only gaps within a team -0.00034, lane slope x 3 -0.00006, win weight 0.6 -0.00016, margin slope x 1.3 -0.00041,
lane style 2 -0.00069, league spread 0.6 -0.00035, margin weight 0.7 -0.00018 (rows 104-111). All worse, so the search stops here.

**Checks of the package:** `python -m draft_analysis.model.forecast` gives 0.5956, 0.5900, 0.5877, 0.5849 (pinned in `tests/test_forecast.py`). With `strength_table.MARGINS = True` the table, the first-pick search,
the phase-2 ban search and the endgame all run (`tool.py`, `tool2.py`, fits on games before 2026). 277 champion-roles: correlation 0.945 with the current strengths, typical change 0.37 win% points, largest 1.1.

**Count:** 111 numbered rows, mostly settings of the joint fit, and about 85 second-stage features and variants: roughly 200 things tried, about 105 of them before the confirmation. Two went to the confirmation.
