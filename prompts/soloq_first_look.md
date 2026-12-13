# Prompt: SoloQ priors, first look

Paste this into a fresh session. Read `CLAUDE.md` first, then the "SoloQ data" entry under Modeling in `design_notes.md`.

---

Run the **first evaluation of the SoloQ strength features** (`draft_model --soloq`, built 2026-11-26, never evaluated). The question: do SoloQ win rates per champion × role × patch improve pro win prediction on top of draft model v1? The server crawl passed ~1.2M matches on 2026-12-09, about the level judged enough for a first look. It isn't enough for a conclusive answer, so a null result here means "not yet", not "closed".

## Where things stand

- **The bar:** draft model v1, 2026 walk-forward log loss **0.5914** (`--sigma 0.12 --revert 40`). Ratings alone: 0.5969.
- **The feature** (`champions.soloq_strength`): for each pro pick, the logit of that champion-role's SoloQ win rate on the pro game's patch, per tier group (master+, diamond, emerald, platinum). It is shrunk toward 50% with `--soloq` pseudo-games and uses only SoloQ games from before the pro game's day. Each team's sum enters the win equation as blue minus red, one column per group, with one learned weight per group (prior sd 1). The v1 champion-patch chains stay and hold the pro-specific part.
- **Coverage on 2026-12-04, at 376k games:** the median pro pick had 111 master+ SoloQ games behind it (diamond 64, emerald 39, platinum 18; 2025 picks slightly fewer than 2026). Win-rate noise is about 2/√n logits, so ~0.19 at 111 games, against real champion differences of ~±0.1. The prediction was that coverage scales roughly with total games, so ~1.3M gives a median of ~400 master+ games (noise ~0.1). Measure it, don't assume it.
- SoloQ coverage starts in Dec 2024, so the 2024–25 tuning period is effectively 2025.

## Steps

1. **Fresh data.** Run `./server.sh ingest`, wait for it to finish (`ssh league-crawler systemctl is-active league-ingest` returns `inactive`; read `/opt/league/data/processed/soloq_ingest.log`), then `./server.sh pull`. Report the game count and the per-patch, per-tier table from the ingest log.
2. **Coverage behind pro picks.** For every pro pick from 2025 on, count the SoloQ games of that champion-role on that patch and tier group from before the pro game's day, the same as-of rule as the feature. Report the median, the 25th percentile and the share with ≥ 400 games, per tier group, for 2025 and 2026 separately, plus all tiers pooled. Do this as a quick script, not a new module. Compare with the 2026-12-04 numbers above.
3. **Tune on 2024–25** (weekly refits; time one setting first, since the feature gets slower with more SoloQ data):
   `timeout 600 .venv/bin/python -m draft_analysis.model.draft_model tune --sigma 0.12 --revert 40 --soloq 0 30 100 300`
   Report each setting's log loss, and the learned weight per tier group with its posterior sd for the best setting (`champions` mode prints the weights; the sd comes from `Model.posterior_sd`).
4. **Test on 2026, once,** only if the tuning rule below passes:
   `timeout 600 .venv/bin/python -m draft_analysis.model.draft_model test --sigma 0.12 --revert 40 --soloq <best> --bar 0.12 40 0`
   The comparison is against v1 (`--bar`), not ratings alone. Report log loss, accuracy, Brier score, calibration, the cross-league subset and the paired bootstrap. An uncached daily run takes ~8+ minutes: if it won't fit in 10, split it or run it detached with a log, and don't wait on it with `pgrep -f`.
5. **Sanity check with the user:** per role, the champions whose strength moved most once SoloQ is included (`champions` mode with and without `--soloq`). The user's League knowledge is the check. Pro-only champions (Azir/Kalista types) should keep a pro offset rather than inherit their SoloQ weakness.
6. **Write it up** under the "SoloQ data" entry in `design_notes.md`: data size, coverage, tuning grid, weights, the test result, and whether the decision rules passed. Update the CLAUDE.md Status line if the bar changes.

## Decision rules (fixed before running; don't change them after seeing results)

- **Tuning → test:** go to the 2026 test only if the best `--soloq` setting beats `--soloq 0` on 2024–25 log loss by **≥ 0.0005** (about a tenth of v1's whole draft gain). Otherwise stop after step 3, write it up as "no signal at this coverage", and skip the test, so the 2026 set stays unspent for a later, better-covered run.
- **Keep:** SoloQ becomes part of the bar only if the 2026 paired-bootstrap 95% interval for the gain over v1 **excludes 0**. Run the test with exactly one setting, chosen on 2024–25. Don't try other settings on 2026 after seeing the result.
- **Tier weights:** if every group's weight is within 2 posterior sd of 0, report that. Don't drop or merge groups on your own. Pooling tiers into one column (master+ and diamond together would reach good coverage sooner) changes the model's structure, so ask the user first.
- Whatever the outcome, record the coverage next to it. The next run is planned at ~1,600 master+ games per median pro pick (noise ~0.05).

## Constraints

- Every command under `timeout` and ~10 minutes (a project hook enforces this for Python runs). Walk-forward results are cached in `data/walk_forward/`, keyed on the SoloQ row count, so pulling new data means refitting.
- Don't touch the crawler or push code to the server. Only `ingest` and `pull`.
- Riot API terms: champion-level aggregates only. No player names or ids in output, notes or commits.
- Technical terms are fine; explain each briefly the first time. Commit only when asked, with no Co-Authored-By or other Claude attribution lines.
