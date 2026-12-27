> An AI agent wrote this report while looking for better ways to score drafts. See the [short version](../README.md#results). The [2026 test](test2026_result.txt) described below as pending has since run once. Both versions passed.
> The experimental scripts referenced in this work are on local branches outside this GitHub repo.

# Draft hunt: final report (December 26, 2026)

**The draft score went from 0.0066 to 0.0091 (x1.38) for forecasts and to 0.0083 (x1.26) for the draft tool. The target, x10, wasn't reached.** These numbers come from April 2024 to December 2025, months that were looked at many times. The 2026 test is frozen and hasn't been run.

Draft score: how much knowing the draft lowers log loss (the penalty for confident wrong forecasts) when team strength is held fixed.

| | current term | A, for forecasts | B, for the draft tool |
|---|---|---|---|
| draft score, 16,744 games | 0.0066 | **0.0091, x1.38** | **0.0083, x1.26** |
| 2025 alone | 0.0046 | 0.0079 | 0.0072 |
| check 1: gain, 95% interval | | +0.0025 [+0.0016, +0.0034] | +0.0017 [+0.0010, +0.0026] |
| check 2: gain on top of better team forecasts | | +0.0025 [+0.0016, +0.0035] | +0.0018 [+0.0010, +0.0026] |
| check 3: size of the edges within a series (1 = right), 951 pairs of games | 0.90 ± 0.19 | 1.17 ± 0.20 | 1.11 ± 0.20 |
| the same with all 3,446 pairs | 0.94 ± 0.10 | 1.02 ± 0.10 | 1.02 ± 0.10 |
| check 4: edges of 10 to 20 points, promised and delivered | 10.5, 8.7 | 10.6, 11.3 | 10.6, 10.7 |

The highest number in any experiment was 0.0098 (x1.48). It isn't built, because what it adds comes from 2024, before there was SoloQ data.

## What was found
1. **Champion pairs from SoloQ, read from how games were won** (gold, towers and kills, not only the result). They count in pro play at full size. Strong together: Tristana + Yuumi (+5.7 points), Lucian + Yuumi (+4.5). Bad together: Ezreal + Yuumi (-4.6), Jhin + Lulu (-3.1). Bad matchups: Malphite into Sylas (-3.6), Smolder into Yuumi (-3), Braum into Smolder (-2.6).
2. **Champion ratings that also see how clearly games were won**, so a few pro games say more.
3. **What has just changed in SoloQ's top lobbies** (the "shift"). How strong a champion is in SoloQ says nothing about pro play. What moved there in the last four weeks does. End of 2025: up Sylas jungle, Akali mid, Sion top, Caitlyn; down Xin Zhao jungle, Yuumi, Braum, Corki.
4. **Who has been playing a champion** (A only): champions the same few players keep returning to are overrated, champions many players have just picked up are underrated.

What's missing is mostly how strong each champion is right now: about 2 points of error per pick, because there are too few pro games. Champions and pairs known exactly would be worth about 0.018 to 0.025 (a rough estimate). So x10 looks out of reach this way.

## The 2026 test

**1. Frozen version: commit `7cd109e` (`7cd109e50bf17ce2ef4269bd5b6b7ac87bc68088`)** (package code from `57383e2`). Later commits only touch notes and experiments: `git diff 7cd109e HEAD -- draft_analysis tests draft_hunt/test2026.py draft_hunt/series_all.py` is empty. From the root of this worktree, once:

    timeout 7000 .venv/bin/python -u draft_hunt/test2026.py run

- **Time:** never measured. The rehearsal (`dry`) took 15 minutes, and two of its fits are saved and get reused, so I expect 10 to 20 minutes. The script's own text says 40.
- **Scores** only games from 2026-01-01 to before `TEST_END` (2026-10-31): 9,832 games, the last on October 30. The 119 later games are in the same file and get loaded, but nothing is scored on them, and no forecast learns from their results. One small exception that was there before: lane stats are scaled by their spread over all years, for all three terms alike.
- **Reads** from this worktree's `data/`: `processed/games.parquet`, the SoloQ tables, the team, player and style stats, `draft_hunt/score.py` and `current.npz`. These aren't in git and the main checkout doesn't have all of them, so **don't delete the worktree or replace its `games.parquet` before the test.**
- **Writes** only to `data/hunt2/test2026/5338f0808cf8/`: `current_2026-10-31.npz`, one `W_2026-10-31_...npz` and `terms_2026-10-31.npz`.
- **Protection:** it refuses to run unless `dry` went through with exactly the same code and data. I computed that key again after the last tests, and it still matches. Any change to the package needs a new `dry`.
- **Pass rule**, for A and B separately: the 95% interval of the gain is above 0, the gain on top of better team forecasts is above 0, and neither the same-series check nor the edges of 10 to 20 points speak clearly against it. The last lines printed say whether each passes.
- **Expected gain:** about +0.0026 (A) and +0.0020 (B), interval about ±0.0013. If the gains are real, A passes about 9 times in 10 and B 4 in 5. A positive gain whose interval includes 0 means "not shown", not "wrong".

**2. Rank tags from late 2026.** The shift needs to know which SoloQ lobbies were top lobbies, and the crawler noted players' ranks in November and December 2026, not when the games were played.
- For the test this means a bit of hindsight: which lobbies count, and partly which games were collected, depends on ranks up to 11 months later. No pro result is in the tags. They're closer in time to the 2026 games than to those of 2025.
- Only the shift uses ranks among the new parts. It brings about 0.0003 of A's 0.0025 and 0.0004 of B's 0.0017.
- Without any ranks, about half of the shift's gain is left (+0.00017 ± 0.00014 instead of +0.00033 ± 0.00013 on A). Without the shift at all, A gained +0.0022 (x1.33) and B +0.0013 (x1.20).
- So a pass can't come from the tags alone, but the test can't say how much of the shift would survive with ranks taken at the time. In live use from now on they're current.

**3. Inputs for 2026 all exist.** I listed them today; none has to be made during the run.

| input | months | uses SoloQ games |
|---|---|---|
| pairs, `soloq_stats/pairs_n2949442/` | every month, January to October 2026 | that began at least 3 hours before the month |
| shifts, `soloq_stats/shifts_n2949442/` | the same | the same |
| lanes, duos and themes of the current term, `soloq_pairs/`, `soloq_themes/` | the same | that began before the month, without the 3 hours |
| final stats from the server, `team_` and `lane_n2949442.npy` | December 7, 2024 to December 12, 2026 | only through the tables above |

A pro game uses the table of its own month, so it's always later than the SoloQ games behind it. The one gap is in the current term's own tables: SoloQ games still running at midnight on the first of a month. Pro ratings are refitted weekly, from games that began before that Monday, and the choices of A daily in the same way. So in 2024-25, 8 forecasts and 32 of the choices used a game that was still running; leaving them out changes no gain by more than 0.00002.
Checks: scrambling all results from July 2025 on and rebuilding from the raw files left A's 16,446 earlier forecasts unchanged (to 0.0000002 logits), and a second agent rebuilt the 12 shift tables of 2025 on its own. Both checks were on 2025. The 2026 tables come from the same code but weren't checked separately.

**4. Things tried and what went wrong:** the next two sections.

## What could make it wrong
- **Many tries on the same games:** 185 rows in the log, several hundred settings of mine (well over 100 on the shifts) and several hundred from the second agent, Astra (five rounds of ideas, four reviews). The intervals above don't account for that.
- The shift rests on 2025 alone.
- In the last quarter of 2025 neither gained (A -0.0004, 740 games). It looks like noise.
- B in the test isn't exactly the tool: the tool has its own `SCALE` and one more weight for games from before there was SoloQ data.
- `current.npz` isn't exactly today's code (0.0064 instead of 0.0066). The 2026 test uses today's code for all three, where A gains +0.0026 and B +0.0019.
- `score.py`'s same-series check leaves out series that overlap with others (951 of 3,446 pairs). 69 games of 2026 have no known first pick and count as blue.

## What went wrong
- **Riot API:** my first test script used Python's default client name, got a 403 and went on to the other three hosts instead of stopping. After one allowed test call, the collector stopped at any 401 or 403, and none came. The Clash collector got about 19 "too many requests" answers, the later `sea` collector 2, from two starts too close together.
- **`sea` collector:** its first version asked players whose lists no longer held games of 2025. It was stopped today at 4,941 games, which were never used.
- **Limits:** Codex reached 100% of its 5-hour limit once, because I read an old usage file. Two of Astra's tasks failed. That broke the rule to leave 10%.
- **This computer:** for about 2 minutes 20 processes ran instead of at most 14, and one test used all cores for a few minutes.
- **Wrong results, corrected:** one same-series analysis (row 148) was scaled wrong and treated 2,092 missing team ids as one team. I also told the "Draft model backend" thread that the shift's gain grows in line with the number of top lobbies; it flattens (row 179).
- **My own old caches** in `data/strength/` of this worktree were deleted and one was refitted. The 2026 test doesn't use them.
- **Server:** I only read there. `/tmp/draft_hunt` is deleted, nothing of mine runs, and the crawler was active at 05:31 UTC (December 27) with no "too many requests". Ubuntu's automatic updates restarted it once, on December 26 at 06:11 UTC; that wasn't me.
- **The live page** went down on December 25 at 22:26 when its own 12-hour limit ran out. I didn't restart it.

## What was built
Branch `t3/improve-draft-analysis`, not merged or pushed. All 153 tests pass.
- `model/soloq_stats.py` (pairs), `model/how_won.py` (ratings), `model/soloq_shift.py` (shifts): in forecasts, and in the tool with `DRAFT_PAIRS=stats`. All are sums over champions and pairs, so the endgame stays exact.
- `model/choices.py` and `model/styles.py`: forecasts only.
- Main commits: `7fba150`, `ff90250`, `5705d25`, `9f15f8d`, `57383e2`, and `7cd109e` (frozen test).
- Both collectors have stopped and their player ids are deleted. No agent or process of mine is left.

## Best leads left
- **Play styles for the tool:** the style parts that are sums over champions and pairs, about +0.0003 on B.
- **`SCALE` in `engine/scorer.py`:** ratings above average count for less there (0.75 against 1.13). 60,510 games of 2018-23 don't support that; only 2025 does. Arvind's decision.
- **Daily instead of weekly refits:** +0.0002 on the draft part. The project's own 2026 test already does that.
- **Sharing shifts between champions with alike items:** +0.0001. Twice as many top lobbies: 0.0001 to 0.0002.

## For design_notes.md
Already in the notes on this branch, in the section "Draft hunt". The short version:

> The draft hunt (December 2026) raised the draft score from 0.0066 to 0.0091 for forecasts (x1.38) and 0.0083 for the tool (x1.26) on April 2024 to December 2025; not confirmed on 2026. What worked: SoloQ pairs read from final stats, ratings that see how games were won, four-week shifts in SoloQ's top lobbies, and for forecasts who plays a champion and play styles. What didn't: SoloQ strength levels, trios, networks on whole drafts, patch notes. What's missing is ordinary uncertainty about champion strength from too few pro games; champions and pairs known exactly would be worth about 0.018 to 0.025.
