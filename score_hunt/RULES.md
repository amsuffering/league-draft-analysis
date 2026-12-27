> An AI agent wrote these rules before testing the new team forecasts on later games. See the [short version](../README.md#results).
> The experimental scripts referenced in this work are on local branches outside this GitHub repo.

# Confirmation, written before any score on July to December 2025

**Games:** all pro games from 2025-07-01 to 2025-12-31 in the data. Weekly refits for both models, plus one at each new month's theme table.
Earlier work has looked at these months (themes were judged on April to December 2025), but nothing from this hunt has been scored on them.

**Current model:** joint ratings with lane stats + champion strengths + SoloQ lanes and duos + themes (newest version) + off-role term.
Both models: home leagues and the scale of the lane stats from earlier games only, team ratings rescaled on earlier months
(`draft_model.rescale_ratings`, all months since January 2024).

**Candidates (two):**
- **C1, the one that decides.** The current model plus, in the joint fit: how each game was won (weights learned on 2018-2023), the newcomer
  curve, familiarity with the champion. Then a second stage learned on the model's own earlier forecasts: newcomer curve and 14-day team form.
  It uses nothing from the same series, except where a series crosses midnight or a refit (about 1% of games, also true of the current model).
- **C2 = C1 + what happened earlier in the same series** (results and size of the wins). Reported separately, as same-series information.

**Rule for each:** gain = log loss of the current model minus the candidate's, 95% interval from 2,000 resamples of whole series.
- Confirmed: the interval excludes 0, on all games **and** on games where every player has an id (in the search months, amateur games without ids
  carried an outsized share of the gain).
- Major: confirmed, and the gain on all games is at least 0.003.
One run. No setting changes afterwards, whatever it shows. Team side and draft side are reported separately.
Settings: `final.py` (NEW), `stage2.py`, `blocks.py`, `margins.py` as committed with this file.
