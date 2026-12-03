# League Draft Analysis

Predict the win probability of a League of Legends **pro draft** (picks/bans), then build a chess-engine-like live draft analyzer that recommends picks and bans. Personal project, built for fun and to work well. `design_notes.md` is the living design doc (decisions, results, open questions). Read it before changing direction, and update it when a decision or result changes.

## Core decisions (don't re-litigate without the user)

- **Draft evaluation is player-invariant.** Draft X vs. draft Y gets the same win probability regardless of who plays it. Team/player strength goes into *training* to absorb "good teams pick X" effects, then gets set equal at evaluation. Player ratings exist to serve this, not as a goal of their own.
- **Architecture = "tablebase + search".** A fast, batched scorer for completed drafts (roles as input, reports data coverage), plus search over incomplete drafts. The endgame (after phase-2 bans: R4, B4+B5, R5) is small enough to solve exactly. Target concept is minimax; any pick-prediction model is only for pruning and is never team-specific.
- **Fearless draft:** champions locked out by fearless count as extra bans. The single-game scorer doesn't change.
- **All weights are learned.** Human choices are model structure only.

## Status

1. Done: pro data ingest (Oracle's Elixir 2016–2026, 100,298 games).
2. Done: ratings + side baseline. **The bar to beat is 2026 walk-forward log loss 0.5969** (accuracy 67.0%, Brier 0.2063; cross-league 0.5655) with joint ratings + lane stats (`joint_ratings.py`) + blue side + first pick. Player Elo K=48 got 0.6184.
3. Done (2026-11-26): cross-league player ratings. Joint ratings with lane stats feed the draft model (user's decision). Lane stats carry a champion × role × year term so ratings don't absorb champion pools. League levels pass the sanity checks. Individual rankings are within role only, with ~±160-point uncertainty from splitting credit between teammates, which this data can't resolve (design_notes "Joint ratings").
4. **In progress: the draft model.** v1 (2026-11-26, `draft_model.py`): champion × role × patch strength chains fit jointly with the ratings. **New bar: 2026 log loss 0.5914** (accuracy 67.6%, cross-league 0.5631), +0.0055 over ratings alone (bootstrap 95% [0.0036, 0.0074]). Presence (pick and ban rates, fearless-aware) tried: no gain, weights slightly negative. Lane and cross-role counter terms tried: no significant gain (pro data too thin per pair). Low-rank interactions (embedding synergy, same-team and cross-team low rank, `synergy.py --kind`) tried 2026-11-27: no gain on 2024–25, code kept for SoloQ. Champion table not yet sanity-checked; pick-order bias noted. Reworks (wiki list, chain cuts) built, prediction-neutral, off by default (`--jump 0` turns them on).
5. **In progress (2026-11-26): SoloQ data.** Collector (`soloq.py`, Platinum+ in KR/EUW1/NA1) **runs on the cloud server since 2026-12-03** (see "SoloQ server"; never also run it locally: one API key), ingest, and per-tier-group SoloQ strength features with learned weights (`--soloq`) are built. Not yet evaluated: waiting for data. The API only reaches back ~2 years, and each player's list holds only their last ~1,000 games (design_notes "SoloQ data").
6. Done (2026-11-26): scorer + endgame solver on v1.
   - Strength table per patch with Laplace sd and recency-weighted coverage. Batched scorer: 12M drafts/s with roles, 2.75M/s with best assignment. Search values strength − 1·sd. A role counts only with coverage ≥ 5. Table strength includes a learned off-role term (a pick in a role under 5% of the champion's pro picks: −0.054 logits).
   - Exact minimax for S4, F4+F5, S5: a general solver plus an additive fast path that agree to 1e-15.
   - On 2026, pros' endgame picks rank a median 25–40th, with ~4 points of regret per pick. Regret predicts losses with a slope of ~0.5, which is exactly what the model itself predicts (posterior predictive check, item 8): the old "7–10× too weak" reading was wrong. The champion tier list hasn't been checked with the user yet (design_notes "Scorer + endgame solver").
7. Done (2026-11-27): early-draft search (`search.py`).
   - Phase-2 bans solved exactly; checked against wider candidate sets, gap 0.
   - Phase 1: a 2-deep search with greedy rollouts to the exact endgame. Its choice gives up ~0.1 points vs exact where checkable; phase-1 values are noisy at ~0.5 points.
   - On 240 sampled 2026 games pros' bans cost ~0.4–0.7 points and picks ~4 points each by the model's count.
8. Done (2026-11-27): posterior draws (`posterior.py`). 64 draws per monthly 2026 fit from the full Laplace posterior over all parameters. The table's sd is within ~2% of the coupled sd, and cross-champion correlations are ~0. Outcomes simulated from the model reproduce the observed regret-outcome slope (0.65 vs 0.66 with ratings), so that test doesn't show the model overstating drafts. It is also too weak to rule out ×0.5. Additive draft + posterior means ⇒ best-on-average = κ 0 minimax (design_notes "Posterior draws").
9. Done (2026-11-27): next-patch check (`next_patch.py`, ~1 min). In games after each monthly fit, low strengths deliver as predicted (×1.16 [0.81, 1.50] below 0), but **high strengths deliver only about half** (×0.52 [0.11, 0.92] above +0.08; the solver's top-5-per-role picks ×0.70). The top of the tier list, which the solver recommends, is inflated ~2×. It replicates on 2024–25 (top 0.73 [0.47, 0.99], top-5 0.76, below 0 1.13; monthly 2024–25 fits now cached, `--period tune`). Causes tested in item 11. Any fix must be tuned on 2024–25 (design_notes "Next-patch check").
10. Done (2026-11-27): strength recalibration (`scorer.SCALE`, default in every Scorer). Table strength ×1.13 below 0 and ×0.75 above, learned on 2024–25 next-month games. Prediction-neutral on 2026 (+0.0002), and the endgame top move changes in 10% of decisions. It's a stopgap until the cause is known; the consistency checks use `scale=(1, 1)` (design_notes "Strength recalibration").
11. Done (2026-11-27): causes of the shortfall (`top_causes.py`, 2024–25). Prior shape: not supported (high-coverage strong picks under-deliver most, 0.70). Stale strength: no trend with patches past the fit. Lane counterpicks: right direction (counterpicked 0.63 vs 0.83) but not significant. No structural fix indicated, so SCALE stays (design_notes "Causes of the top-end shortfall").
12. Later: patch-to-patch strength tracking, patch-note priors, series-level fearless planning.

## Layout and commands

Python 3.12 venv in `.venv/` (`pip install -r requirements.txt`). Run modules from the project root. Packages follow the pipeline: `data/` (download, ingest, league metadata, SoloQ crawl), `ratings/` (player ratings and the baseline), `model/` (the draft model), `engine/` (strength tables, scorer, solvers: the tool), `analysis/` (diagnostics of the model and tool). `paths.py` holds the data directories.

| module | what it does | run |
|---|---|---|
| `draft_analysis/data/download.py` | Oracle's Elixir CSVs → `data/raw/oracles_elixir/` (Google Drive often quota-blocks this; the user downloads in the browser instead) | `.venv/bin/python -m draft_analysis.data.download` |
| `draft_analysis/data/ingest.py` | raw CSVs → `data/processed/games.parquet`, one row per game with the full draft | `.venv/bin/python -m draft_analysis.data.ingest` (~1 min) |
| `draft_analysis/data/leagues.py` | home league per team-year, renamed-league lineage, tier-1 detection | library |
| `draft_analysis/data/soloq.py` | Riot API crawler: Platinum+ ranked solo matches → `data/raw/soloq/{platform}.sqlite` (raw JSON, resumable). Key from `.env` `RIOT_API_KEY` (personal key, 100 req / 2 min per region). Runs detached for days | `nohup .venv/bin/python -m draft_analysis.data.soloq crawl >> data/raw/soloq/crawl.log 2>&1 &`, then `... soloq status` / `... soloq stop` (never `pkill -f`) |
| `draft_analysis/data/soloq_ingest.py` | crawled matches → `data/processed/soloq_games.parquet` (incremental) | `.venv/bin/python -m draft_analysis.data.soloq_ingest` |
| `draft_analysis/ratings/elo.py` | Elo / OpenSkill player ratings, game by game, no look-ahead | library |
| `draft_analysis/ratings/baseline.py` | walk-forward ratings + side baseline, the number every model must beat | `.venv/bin/python -m draft_analysis.ratings.baseline` (~2.5 min) |
| `draft_analysis/ratings/transfers.py` | league gaps from players who moved between leagues | `.venv/bin/python -m draft_analysis.ratings.transfers` |
| `draft_analysis/ratings/levels.py` | league levels + global player rankings from Elo | `.venv/bin/python -m draft_analysis.ratings.levels` (~35 s) |
| `draft_analysis/ratings/stat_ratings.py` | player ratings from lane stats at 15 min | `.venv/bin/python -m draft_analysis.ratings.stat_ratings` (~10 s) |
| `draft_analysis/ratings/joint_ratings.py` | joint player ratings (all games at once, lane stats with champion terms), daily walk-forward test, league levels, within-role rankings with uncertainty | `.venv/bin/python -m draft_analysis.ratings.joint_ratings [--no-lanes]` (~8 min / ~3 min, 8 processes) |
| `draft_analysis/model/draft_model.py` | draft model v1: champion × role × patch strength fit jointly with the joint ratings (`champions.py`); tune on 2024–25, test on 2026 with paired bootstrap, champion tables. Walk-forward runs cached in `data/walk_forward/` | `.venv/bin/python -m draft_analysis.model.draft_model tune\|test\|champions --sigma 0.12 --revert 40` (~1 min per tuning setting, ~8 min per uncached daily run) |
| `draft_analysis/engine/strength_table.py` | v1 fit before a cut → champion × role strength, sd, coverage for one patch; fits and tables cached in `data/strength/` | `.venv/bin/python -m draft_analysis.engine.strength_table [--cut 2026-06-01] [--patch 16.20] [--role jng]` (~15 s) |
| `draft_analysis/engine/scorer.py` | batched completed-draft scorer (with or without roles), lower-bound search values, role eligibility | library |
| `draft_analysis/engine/endgame.py` | exact endgame minimax (general + additive fast path), live-draft CLI, 2026 validation | `.venv/bin/python -m draft_analysis.engine.endgame recommend --first-pick red --blue "A,B,C" --red "D,E,F" --bans "..." [--fearless "..."] [--patch]` (~1 s); `... endgame validate` (~6 min) |
| `draft_analysis/engine/search.py` | whole-draft recommendations: exact phase-2 ban search, shallow search with greedy rollouts in phase 1, validation, walkthrough of a real draft | `.venv/bin/python -m draft_analysis.engine.search recommend --first-pick red --blue-bans "A,B" --red-bans "C" --blue-picks "" --red-picks "" [--fearless] [--patch]` (~1–5 s); `... search validate -n 240` (~4 min); `... search example [-n ROW]` |
| `draft_analysis/analysis/posterior.py` | full-Laplace posterior draws per fit cut (perturbation sampling, batched CG) → `data/strength/draws_<cut>.npz`; table draws; sd check; posterior predictive check of the endgame regret–outcome slope | `.venv/bin/python -m draft_analysis.analysis.posterior sample --cuts 2026-01-01 ...` (~2.5 min per cut, ≤3 cuts per command); `... posterior check [--cut --patch]`; `... posterior ppc` (~5 min, first run computes the regrets) |
| `draft_analysis/analysis/next_patch.py` | do table strengths deliver in the month after each 2026 fit? Coefficient per strength bucket, rating diff + side as offset, bootstrap by series | `.venv/bin/python -m draft_analysis.analysis.next_patch [--period tune]` (~1 min; tune = 2024–25) |
| `draft_analysis/analysis/top_causes.py` | which cause explains the top-end shortfall: positive/negative coefficients split by coverage, patches past the fit, lane counterpick (2024–25) | `.venv/bin/python -m draft_analysis.analysis.top_causes` (~1 min) |

`data/` is gitignored and fully rebuildable from the raw CSVs plus these scripts. `games.parquet` columns: game info (league, season, date, patch, playoffs, game_in_series), teams + ids, `blue_win`, `first_pick_side`, `{blue,red}_ban1..5` and `{blue,red}_pick1..5` in each team's own draft order, and `{blue,red}_{top,jng,mid,bot,sup}_{champion,player,player_id}`.

## SoloQ server (Hetzner, since 2026-12-03)

- CPX22 (2 vCPU, 4 GB) + 100 GB volume, Ubuntu 26.04, IP 5.222.38.78. SSH alias `league-crawler` in `~/.ssh/config` (key `~/.ssh/league_crawler`, root, key-only login; fail2ban and automatic updates on). Firewall: inbound SSH only.
- Repo copy at `/opt/league`, a plain folder (no git), owned by user `crawler`, its own `.venv` (Python 3.14, only requests/numpy/pandas/pyarrow) and `.env`. `/opt/league/data` → the 100 GB volume `/mnt/HC_Volume_107728252/data`.
- `league-crawl.service`: the crawler. Restarts on crash and boot, stays stopped after a clean exit (e.g. API key rejected). Log: `data/raw/soloq/crawl.log`. `league-ingest.timer`: `soloq_ingest` daily at 06:00 UTC, log `data/processed/soloq_ingest.log`.
- Commands (run from the project root):

  | task | command |
  |---|---|
  | one-line health check (also runs once a day from `~/.bashrc` on the first interactive shell) | `./server_status.sh` |
  | status | `ssh league-crawler 'systemctl status league-crawl --no-pager; tail -3 /opt/league/data/raw/soloq/crawl.log'` |
  | stop / start | `ssh league-crawler systemctl stop league-crawl` (`start`), not `soloq stop` |
  | push code changes | `git ls-files \| rsync -a --files-from=- ./ league-crawler:/opt/league/ && ssh league-crawler 'chown -R crawler:crawler /opt/league && systemctl restart league-crawl'` |
  | pull the parquet | `rsync -a league-crawler:/opt/league/data/processed/soloq_games.parquet data/processed/` |
  | ingest now | `ssh league-crawler systemctl start league-ingest` |

- The raw match JSON stays on the server (Riot API terms: champion-level aggregates, no redistribution). There is no local copy: the local databases were deleted on 2026-12-03, and the server volume has no backup.

## Data gotchas (all verified, don't rediscover)

- **First pick is separate from side since 2026** (red had it in ~30% of 2026 games, 70%+ in LCK/LPL). Rebuild the draft order from `first_pick_side`, not side. Standard order relative to the first-pick team F and the other team S: bans F S F S F S, picks F S S F F S, bans S F S F, picks S F F S.
- **Blue side wins ~53% every year. First pick has ~0 effect** once side is known.
- `season` (Oracle's Elixir's `year`) is the competition season: fall qualifiers count toward the next year. **Use `date` for anything time-based.**
- **Patch must be read as a string** ("13.10" ≠ "13.01").
- `MISSING` player names (one shared fake id) are stored as empty.
- Ingest drops self-contradictory games: remakes, pick lists from another game, champions both banned and picked.
- About 8% of games lack pick order (mostly 2016 and 2023), but champions per role are always present.
- **Key players by Oracle's Elixir player id** (stable through renames; 128 names are shared by different people). Fall back to name only when the id is missing.
- Academy teams have their own team ids (T1 ≠ T1 Esports Academy).
- **League renames** (`leagues.LEAGUE_LINEAGE`): EU LCS→LEC, NA LCS→LCS, LTA N→LCS, LTA S→CBLOL, CK→LCKC, LMS→PCS, OPL→LCO, LSPL→LDL, SLO→LVP SL. PCS/VCS/LJL kept their names but became tier 2 under LCP in 2025. LCP itself is new in 2025. LCP changes format again in 2027.
- **Tier 1** = a league whose teams played at Worlds/MSI/First Stand. EWC counts as an international event for comparing leagues, but not for deciding tier, because it invites tier-2 teams (LFL).

## Modeling rules

- **Always split by time.** Train on the past, test on the future; refit monthly in the test period (`baseline.walk_forward`). Never use random splits. Tune hyperparameters on 2024–25 only, and leave 2026 untouched as the test set.
- Report log loss (primary), accuracy, Brier score and calibration. Also report the subset of games between teams from different leagues: that's where rating mistakes show up.
- Anything fit on all data (e.g. `levels.fit_league_levels`) leaks into predictions. Fine for rankings, not for evaluation, unless it's refit walk-forward.
- Expect small effects. Most drafts land near 50/50, a single pick moves a few percent, and the value is in ranking picks.

## Working with this user

- They have one undergraduate ML class and strong League knowledge. **Technical terms are fine, but explain each one briefly the first time it appears** in a conversation or document (e.g. "log loss — the average penalty for predicted probabilities, lower is better"). After that, use it freely. Skip explaining the game. Use the user's league/player knowledge as a sanity check: when a result contradicts it, assume the system is wrong until shown otherwise.
- **Keep every command under ~10 minutes and always wrap it in `timeout`.** Never wait on a process with `pgrep -f`/`pkill -f` patterns that also match the waiting command itself (a 13-minute hang happened this way). Prefer cached intermediates over re-rating 100k games repeatedly.
- Commit only when asked. Match the existing code style: small modules, a docstring explaining *why*, no speculative features.
