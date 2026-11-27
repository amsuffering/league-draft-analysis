# Prompt: SoloQ data

Paste this into a fresh session. Read `CLAUDE.md` and the "Draft model v1" and "Matchup (counter) terms" parts of `design_notes.md` first.

---

Collect **high-elo ranked solo queue games** from the Riot API, then use them as **priors for the draft model's champion terms** (champion strength per role and patch, and matchup/synergy pairs). Judge success the usual way: does 2026 pro walk-forward log loss improve on the draft model v1 bar?

## Setup (check first)

- The draft model code is on branch `claude/sleepy-bhaskara-7c1b61` (commit 9f63b72, on top of `joint-ratings`). It may not be merged yet. If `draft_analysis/draft_model.py` is missing, bring it in from that branch.
- `data/`, `.venv/` and `.env` are gitignored and live only in `/home/arvind/projects/league_draft_analysis/`. In a git worktree, symlink `data` to that checkout's `data/`, use that checkout's `.venv/bin/python`, and read the API key from that checkout's `.env`.
- **The Riot API key is in `.env`.** Load it from the environment or the file. Never print it, log it, commit it, or put it in a URL that gets logged. Check its exact variable name without echoing the value (e.g. `cut -d= -f1 .env`).
- The key may be a personal or development key with tight rate limits (development keys: 20 requests/s and 100 per 2 min, and they expire every 24 h). Read the `X-App-Rate-Limit` / `X-Method-Rate-Limit` response headers and respect `Retry-After` on 429s. Ask the user which kind of key it is if that matters for planning.

## Where things stand

- **The bar:** draft model v1, 2026 walk-forward log loss **0.5914** (accuracy 67.6%, Brier 0.2038; cross-league 0.5631). Ratings alone: 0.5969. Reproduce with `python -m draft_analysis.draft_model test --sigma 0.12 --revert 40` (walk-forward runs are cached in `data/walk_forward/`; uncached daily runs take ~8 min).
- **v1:** the joint ratings model (`joint_ratings.Model`) has champion × role strength per patch in its win equation, as an Ornstein–Uhlenbeck chain over patch order (stationary sd 0.12 logits, time constant 40 patches; `champions.ChampionStates`). Everything is fit jointly by MAP with Newton + conjugate gradient. Extra linear draft terms go in through `Model(extra=[(matrix, prior_sd), ...])`.
- **Pro data has run out at pairwise terms.** Lane and cross-role counter terms (`champions.matchup_pairs`) gave no significant gain (2026: +0.0001 [−0.0003, +0.0006]): the median pair has 4 pro games. Presence (pick/ban rates) and reworks (`champion_updates.csv`) were also neutral. SoloQ is meant to fix the thin-data problem.
- **Why SoloQ helps:** many more games per patch, so it can tell us champion strength (especially for rarely picked champions and early in a patch) and give matchup and synergy evidence in volume.
- **Why SoloQ differs from pro:** coordination, skill level and meta differ (Azir/Kalista-type champions are pro-strong and SoloQ-weak). Design note: shared strength + a **learned per-source offset**, expected to be fairly stable across patches. All weights are learned, including how much SoloQ counts.

## The plan

1. **Collector** (new module, e.g. `draft_analysis/soloq.py`): league-v4 (challenger/grandmaster/master lists per platform) → PUUIDs (entries carry them; otherwise account-v1/summoner-v4) → match-v5 match IDs by PUUID (queue 420 = ranked solo) → match details.
   - Platforms: start with KR, EUW1, NA1 (match-v5 routes through regional hosts: asia, europe, americas). Add others only if useful.
   - Store each match once (raw JSON, compressed, under `data/raw/soloq/`), de-duplicated by match ID. It must be **resumable**: a crawl runs for hours or days at development-key limits, so it can't live inside one ≤10-minute command. Run it detached (`nohup` or similar, logging to a file), and keep every command you wait on under 10 minutes.
   - Record the player's tier/LP at crawl time if it's cheap (an elo weight later).
   - Skip timelines at first (they double the requests). Lane stats at 15 min can come later if wanted.
2. **Ingest** to a parquet shaped like `games.parquet`: one row per game with patch (`gameVersion` → "16.10" style, as a string), date, champions by role (`teamPosition`), bans, win, platform, average elo. SoloQ has no meaningful pick order, and bans are simultaneous. Check data quality: remakes, missing roles, role swaps.
3. **Use it in the model**, simplest first:
   - (a) Champion strength: SoloQ win-rate evidence per champion × role × patch feeding the same chains, with a learned pro offset per champion-role (static or slowly drifting) and a learned weight for SoloQ games. One option: add SoloQ games as extra rows of the win equation with no player terms (an elo/region intercept instead), sharing the champion-patch states plus the offset.
   - (b) Then matchup and synergy pairs (lane counters, bot–support and jungle–mid duos) with SoloQ evidence, judged the same way.
   - Keep leakage in mind: a test game may only use SoloQ games played before it. The walk-forward must cut SoloQ rows by date too.
4. **Evaluate like the bar:** tune on 2024–25 only (weekly refits fine), test on 2026 with daily refits, monthly recalibration, a paired bootstrap by series against v1, and cross-league results. Note that the Riot API only serves recent matches (roughly the last two years), so SoloQ coverage of early 2024 may be thin. Report coverage per patch.
5. **Sanity-check** champion tables and offsets with the user (strong League knowledge; their view is that pros don't always draft well, so high-presence champions can be weak).

## Constraints

- Wrap every command in `timeout` and keep it under ~10 minutes. Never wait on a process with `pgrep -f`/`pkill -f` patterns that also match the waiting command.
- Technical terms are fine; explain each briefly the first time.
- Record what you try and the results in `design_notes.md`. Commit only when asked, with **no Co-Authored-By or other Claude attribution lines** in commit messages.
- The API application promised: data only for statistical modelling, outputs aggregated at the champion level, no individual player data shown or shared, raw match data not redistributed. Keep to that.
