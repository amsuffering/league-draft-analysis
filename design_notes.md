# League Draft Analysis — Design Notes

_Last updated: 2026-10-30. Living document from the initial brainstorm. Original idea: `initial.md`._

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
- **Ingested so far:** Oracle's Elixir 2023–2026 → `data/processed/games.parquet`, one row per game (41,168 games). Draft order = each team's picks/bans in order + `first_pick_side`. ~92% of games have full pick order (most gaps are in 2023); the rest still have champions per role.
- Oracle's Elixir quirks:
  - `year` is the competition season (fall qualifiers count toward the next year) — stored as `season`. Use `date` for anything time-based.
  - Patch must be read as a string ("13.10" ≠ "13.01").
  - `MISSING` player placeholder (one shared fake id) → stored as empty.
  - A few self-contradictory games (remakes, pick lists from another game, banned-and-picked) are dropped at ingest.
  - Anonymous Google Drive downloads hit a "too many downloads" quota; download in the browser and put files in `data/raw/oracles_elixir/`.

## Modeling

- **Team/player strength:** player-level ratings; team strength = average of its 5 players. Handles roster changes. Rookies start at a league-tier prior. Can be fit jointly with champion terms in one regression.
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

## Environment

- Ryzen 7 7800X3D (8c/16t), 15 GB RAM visible to WSL, RTX 4070 Super 12 GB, ~870 GB free disk.
- Python 3.12; PyTorch not installed yet.
- Local compute is sufficient for the foreseeable future. Cloud budget up to ~$100/month if ever needed.
- Learning path: scikit-learn logistic regression first; PyTorch later for embeddings/neural scorers.
