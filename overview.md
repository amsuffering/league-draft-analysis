# League Draft Analysis

> **This walkthrough uses the December 23, 2026 model.** Its examples predate the changes on December 25 and 26. The original calculations below use lane matchups and bottom-lane duos. The [replay commands](#running-the-example) use the later themes version, which gives different picks and percentages. See the [README](README.md#results) for the December 26 results.

*Original data through November 21, 2026 · Patch 16.23*

On October 30, 2026 at Worlds, Top Esports (TES) faced Bilibili Gaming (BLG) on patch 16.20. The same ten champions give two different answers depending on what we want to know.

| Question | TES win probability |
| --- | ---: |
| How good was the finished draft if the teams were equally strong? | **58.8%** |
| How likely was TES to win, given the actual players and the draft? | **40.9%** |

The draft assistant uses the first probability to compare picks. The second lets us test whether knowing the draft helps predict real games. Across 9,832 test games, it did, though team strength mattered much more.

## Could TES afford to wait for Tristana?

BLG was **red and picked first**. TES was **blue and picked last**. Before the last ban, TES had Syndra, Lulu and Renekton. BLG had Renata Glasc, Ambessa and Kalista.

This was game 3 of Fearless, so the 20 champions from games 1 and 2 were unavailable. The replay uses ratings fit before October 1. Each row gives **the moving team's** win probability under the best replies the search can find. The next row starts from the actual move.

| Turn | Actual move | Best move under the model |
| --- | --- | --- |
| BLG last ban | Xin Zhao, 45.4% | Tristana, 49.0% |
| TES fourth pick | Pantheon, 46.3% | Nidalee or Tristana, 54.6% |
| BLG fourth pick | Yone, 48.8% | Ornn, 53.7% |
| BLG fifth pick | Maokai, 41.2% | Ornn, 48.8% |
| TES fifth pick | Tristana, 58.8% | Tristana, 58.8% |

**TES could wait if they took Nidalee.** Either order leads to the same ten champions under best play. Taking Pantheon appeared to cost TES $54.6 - 46.3 = 8.3$ percentage points. How did they end up at 58.8%?

The search assumes BLG answers Pantheon with Ornn and Zed. TES still gets Tristana fifth in that line, at 46.3%. BLG picked Yone and Maokai, a much better matchup for TES. TES won, but we never saw the game against Ornn and Zed.

### Which games can we replay?

Oracle's Elixir records the winner and all ten champions in their final roles for **100,421 pro games** since 2016. In **17,103 games (17.0%)**, all ten pick-order fields are blank. We might know Tristana played bot without knowing whether she was picked fourth or fifth. Those games can train the scorer, but we can't replay their decisions. Only 104 of the incomplete records are from 2025 onward.

## Why logistic regression?

A game has a binary outcome. We want a probability for that outcome and a way to combine contributions from both teams, ten champions and their matchups. **Logistic regression** lets us add those contributions into a score and maps every possible score to a probability between 0 and 1.

Write $P_B$ for the probability that blue wins and $z_B$ for blue's total advantage, measured in logits. The regression uses the **logistic function** to convert the score to a probability. Solving for the score gives the **logit**.

$$
P_B = \frac{1}{1+e^{-z_B}}
\qquad\Longleftrightarrow\qquad
z_B = \operatorname{logit}(P_B)
= \ln\!\left(\frac{P_B}{1-P_B}\right)
$$

The fraction inside the logarithm gives blue's **odds** of winning. At 75% the odds are $0.75/0.25 = 3$ to 1, so the score is $\ln(3) \approx 1.10$ logits. At 50% the score is zero.

![The logistic curve. Going from 0 to 1 to 2 logits takes blue from 50% to 73.1% to 88.1%.](figures/blue-win.svg)

Write $\Delta z$ for a change in blue's score. Adding $\Delta z$ logits multiplies the odds by $e^{\Delta z}$. The probability change depends on where you start. A bonus of $+0.04$ logits takes **50.00% → 51.00%** near the middle of the curve and **90.00% → 90.35%** near the top.

### Reconstructing the 58.8%

Start from even odds. Each row adds one part of the scorer's answer to the row above it. The ratings are for the champions in their final roles, with the assistant's adjustments.

| Term added for TES (blue) | Logits added | Running total | Blue win chance |
| --- | ---: | ---: | ---: |
| Blue side | +0.1419 | +0.1419 | 50.00% → 53.54% |
| Five TES ratings minus five BLG ratings | −0.1506 | −0.0088 | 53.54% → 49.78% |
| Five head-to-head role matchups | +0.2983 | +0.2895 | 49.78% → 57.19% |
| Tristana–Lulu minus Kalista–Renata | +0.0668 | +0.3564 | 57.19% → **58.82%** |

Individual champion ratings favor BLG enough to erase blue's side advantage. The matchups swing it back. The order of addition affects the intermediate percentages. The final score stays the same. Totals use unrounded inputs.

## Separating player skill from champion strength

If strong teams favor one mid champion, that champion can win often even when the pick adds little. This is **confounding**. Team strength influences both the pick and the outcome. The project estimates player and champion ratings together so the model can attribute a win to either source of advantage.

*Since December 25, 2026, the draft tool's fit judges teams by more than the result: how each game was won (gold, towers, kills and so on, [margins](draft_analysis/ratings/margins.py)) and how experienced the players are ([experience](draft_analysis/ratings/experience.py)). A champion picked by teams that are better than their results now gets less of the credit. The worked example and the 2026 results below predate this.*

### The win equation during training

For one game, let $s_{\mathrm{blue}}$ be the fitted blue-side advantage, $\Delta_{\mathrm{team}}$ the difference in team skill and $D_{\mathrm{draft}}$ the draft advantage. All three are in logits from blue's perspective.

$$
z_B = s_{\mathrm{blue}} + \Delta_{\mathrm{team}} + D_{\mathrm{draft}}
$$

Let $r$ index the five roles. Write $S_{\mathrm{blue},r}$ and $S_{\mathrm{red},r}$ for the players' skill ratings that month. With all five players known on each side, the team term is

$$
\Delta_{\mathrm{team}} =
\frac{1}{5}\sum_{r=1}^{5}\left(S_{\mathrm{blue},r}-S_{\mathrm{red},r}\right).
$$

**Each role gets the same weight.** A 0.20 increase in either the jungler's or the support's skill adds $0.20/5 = 0.04$ logits to their team's score, enough to move an even game from 50% to 51%. This is a modeling assumption. The fit has no separate parameter for how much influence a role has on the result.

Champion ratings enter $D_{\mathrm{draft}}$ as a **sum** of blue's five ratings minus red's five, plus matchup and duo effects. A champion's rating already measures its contribution to the whole game. Gragas top and Gragas jungle have separate ratings on each patch.

After fitting, the draft assistant sets $\Delta_{\mathrm{team}}=0$. That lets it use player information to learn the ratings while giving the same draft advice for any two rosters.

### What makes one set of ratings fit better than another?

For game $i$, let $P_{B,i}$ be its predicted blue win probability. Define $P_{\mathrm{winner},i}$ as the probability the model assigned to the team that actually won.

$$
P_{\mathrm{winner},i} =
\begin{cases}
P_{B,i} & \text{if blue won},\\
1-P_{B,i} & \text{if red won}.
\end{cases}
$$

A game's contribution to the fit is $-\ln(P_{\mathrm{winner},i})$. Smaller is better. A 90% prediction costs 0.105 when right and 2.303 when wrong. The model minimizes the sum of these costs together with penalties for implausible ratings and for mispredicting lane performance.

Teammates share every win and loss. Gold, XP and CS differences against the opposing player at 15 minutes help separate their contributions. The fit allows for champions that tend to win lane and players whose lane leads translate poorly into wins. International games and player transfers help put leagues on the same scale.

## What if a champion barely gets played?

A **prior** describes plausible ratings before we see results. A champion's first rating $C_0$ in a role has a normal prior with mean $\mu$, standard deviation $\sigma$ and variance $\sigma^2$.

$$
C_0 \sim \mathcal{N}(\mu,\sigma^2),\qquad \mu=0,\qquad \sigma=0.12
$$

![Normal prior for one champion in one role. The interval from −0.12 to +0.12 logits contains 68.3% of the prior probability.](figures/champion-prior.svg)

In an otherwise even game, the shaded range $\mu \pm \sigma$ corresponds to **47.0% to 53.0%**.

### Why is the mean zero?

We assume no pick starts favored, so all champions in a role share a prior mean. Let $C_{\mathrm{blue}}$ and $C_{\mathrm{red}}$ be the two mid champions' ratings. Their common mean cancels in the win equation.

$$
(C_{\mathrm{blue}}-\mu)-(C_{\mathrm{red}}-\mu)=C_{\mathrm{blue}}-C_{\mathrm{red}}
$$

Games reveal relative strength, so we can choose the reference point. **With $\mu=0$, a rating of $+0.10$ means a $+0.10$ logit edge over a pick at the prior mean.** The fitted ratings needn't average to zero.

### Where did the spread of 0.12 come from?

**We chose the spread by predicting later games.** A smaller $\sigma$ pulls ratings harder toward zero. The prior adds $(C_0-\mu)^2/(2\sigma^2)$ to the training cost. For $C_0=+0.12$, that penalty is 1.125 at $\sigma=0.08$, 0.50 at $\sigma=0.12$ and 0.32 at $\sigma=0.15$. Fitting ratings with this penalty is **maximum a posteriori** (MAP) estimation.

To check that choice, we [compared four spreads](draft_analysis/model/draft_model.py) at the model's **40-patch decay time**. We used the original model without SoloQ pairs. Each week we fit it on earlier games and predicted that week's results. **Log loss** averages the prediction penalty over 20,245 pro games in 2024–25. Lower is better.

| Prior spread $\sigma$ (logits) | 0.08 | 0.12 | 0.15 | 0.25 |
| --- | ---: | ---: | ---: | ---: |
| Log loss | 0.60321 | **0.60287** | 0.60308 | 0.60518 |

**$\sigma=0.12$ had the lowest log loss**, beating 0.15 by 0.00021. We drew 2,000 samples of series with replacement. The middle 95% of the gains over 0.15 ranged from −0.00006 to +0.00046, so either spread could come out ahead. Only 0.25 was clearly worse than 0.12.

### How much carries over to a new patch?

Let $C_t$ be the rating on patch $t$, $k$ the number of patches ahead and $\tau=40$ the decay time in patches. The fraction carried forward is $\rho_k = e^{-k/\tau}$. With $\mu=0$, the model uses

$$
C_{t+k}\mid C_t \sim
\mathcal{N}\!\left(\rho_k C_t,\ \sigma^2(1-\rho_k^2)\right).
$$

The forecast mean shrinks toward zero and the variance approaches $\sigma^2$. After 40 patches without new results, $+0.10$ falls to $0.10e^{-1}\approx+0.037$ logits, or **52.50% → 50.92%** on an otherwise even draft. The rating halves after $40\ln 2 \approx 28$ patches.

For the Worlds replay, the October 1 fit used games through patch 16.18 to forecast ratings for 16.20.

## What SoloQ adds

A typical opposing champion pair has only four pro games in the data. The project also has 2.9 million ranked games at Platinum and above from Korea, EU West and North America. A separate logistic regression uses them to estimate **interactions**, the extra contribution of playing two champions together or against each other after accounting for their individual strengths.

The December 23 model included one counter per opposing pair **in the same role** and one bot–support duo per team. Sylas top into Malphite top gets a specific term. Sylas jungle into Malphite top gets none. A flex pick can therefore change which interactions the scorer sees.

### Where the Tristana–Kalista number comes from

The October 1 fit used 2,394,485 earlier SoloQ games. In **1,818** of them Tristana faced Kalista bot. Tristana's team won **1,022 (56.2%)**. How much of that belongs to this particular matchup?

The regression fits all games together. It accounts for side, each champion's strength in its role, changes by patch, quarter and rank, and the other matchups and duos. It pools each interaction across patches. Let $m_{\mathrm{TK}}$ be Tristana's extra advantage against Kalista. The model puts a zero-centered normal prior on lane interactions with standard deviation $\sigma_{\mathrm{lane}}=0.08$ logits, chosen on October–December 2025 SoloQ games.

For these 1,818 games, let $z_{\mathrm{other},i}$ be the sum of every other fitted term from **Tristana's** perspective in game $i$. At a candidate matchup value $m$, sum the predicted win probabilities to get the expected number of Tristana wins, $W_{\mathrm{expected}}(m)$.

$$
W_{\mathrm{expected}}(m) =
\sum_{i=1}^{1818}\frac{1}{1+e^{-(z_{\mathrm{other},i}+m)}}.
$$

Holding the other fitted terms fixed, setting $m=0$ gives 939.6 expected wins (51.7%). The fitted value gives 1,000.7 (55.0%). Why stop short of 1,022? At the minimum of the penalized loss, the improvement from increasing the coefficient just balances the prior's penalty. Setting the derivative to zero gives

$$
1022 - W_{\mathrm{expected}}(m_{\mathrm{TK}})
= \frac{m_{\mathrm{TK}}}{\sigma_{\mathrm{lane}}^2}.
$$

Substituting the fitted count gives $m_{\mathrm{TK}}\approx 0.08^2(1022-1000.7)\approx 0.1363$ logits. The expected count itself depends on the coefficient, so the regression solves for both together.

### How much transfers to pro play?

The pro fit learns one weight $w_{\mathrm{pairs}}$ for the sum of the SoloQ counters and duos. In the October replay it was 0.9466. Tristana's term contributed $w_{\mathrm{pairs}}m_{\mathrm{TK}}\approx 0.9466\times0.1363\approx 0.1290$ logits. With every other term held fixed, adding this matchup moves TES from **55.66% to 58.82%**.

### What changed on December 26, 2026

*The worked example and the two sections around this one describe an older version, so today's tool gives somewhat different numbers.* Three things are new:

- **All pairs come from SoloQ's final stats** ([soloq_stats.py](draft_analysis/model/soloq_stats.py)), not only from who won. Gold, towers and kills show the same effect with less luck, so a pair needs far fewer games. This covers every lane, duo, enemy and teammate, and replaces the older lane, duo and theme tables below.
- **Champion ratings also see how clearly pro games were won** ([how_won.py](draft_analysis/model/how_won.py)). The tool averages them with the ratings from results alone.
- **Recent shifts in SoloQ's top lobbies count** ([soloq_shift.py](draft_analysis/model/soloq_shift.py)): whether a champion wins more or less there in the last four weeks than it usually does.

On January to October 2026, scored once, the draft became worth 0.0115 in log loss instead of 0.0082, with the team ratings held fixed (gain 0.0032, 95% interval 0.0018 to 0.0047). Most of that is in smaller leagues. In the top regions there was no clear gain or loss.

### Themes: the rest of the draft

*The older version, used until December 26, 2026. The new pair tables have the same kinds of pairs.*

Lanes and bot-sup duos cover 5 of the 25 enemy pairs and 1 of the 10 pairs of teammates on each side. A **theme** covers the others: who a champion does well with and against, whatever their roles. Sylas into Malphite, for example.

Most pairs have too few games to judge on their own. Champions that beat, lose to and win with the same others can be judged together. So the [theme model](draft_analysis/model/soloq_themes.py) takes the SoloQ results that champion strength, lanes and duos leave unexplained, and looks for patterns across all pairs at once. Each champion has some of every pattern, so there are no fixed groups. The model also tracks how unsure it is about each champion's part, and shrinks weak patterns towards zero instead of dropping them.

Themes also help with rare lane matchups. When a matchup has few SoloQ games, the tool used to assume that it is close to even. Now it leans towards what the two champions' themes suggest. The more games the matchup has, the less this matters.

The pro games then set one weight for the whole term, in the same fit as the champion ratings. That way a champion that pros mostly pick into good spots doesn't get those spots counted in its rating too. Across 2026 the weight runs from 1.03 to 1.13, so pro results support the full SoloQ size. The search adds the themes with every teammate and enemy to a champion's value.

## How the assistant chooses a move

In **minimax**, each team chooses its best move assuming the opponent finds the strongest reply. Either side can have first pick, so the symbols below refer to pick order.

| Symbol | Meaning | In the Worlds draft |
| --- | --- | --- |
| $L_4$ | Fourth pick by the team that picks last | TES, blue |
| $F_{45}$ | Fourth and fifth picks by the team that picks first | BLG, red |
| $L_5$ | Final pick by the team that picks last | TES, blue |

With earlier moves fixed, $P_B(L_4,F_{45},L_5)$ is blue's win probability for the finished draft. Let $V_{\mathrm{TES}}(L_4)$ be the value TES can secure with fourth pick $L_4$.

$$
V_{\mathrm{TES}}(L_4)=
\min_{F_{45}}\max_{L_5}P_B(L_4,F_{45},L_5).
$$

Read from the inside out. For each legal BLG pair, find TES's best remaining pick. BLG chooses the pair that minimizes TES's chance after that reply. TES wants the fourth pick with the highest such value. When red picks last, use red's win probability $1-P_B$ instead.

| TES fourth pick | BLG's best pair | TES's best last pick | TES win chance |
| --- | --- | --- | ---: |
| Nidalee | Ornn and Zed | Tristana | **54.6%** |
| Tristana | Ornn and Zed | Nidalee | **54.6%** |
| Pantheon | Ornn and Zed | Tristana | 46.3% |

All three lines end with Tristana bot against Kalista. Only the TES jungler changes. Switching from Pantheon to Nidalee adds 0.1866 logits from the individual ratings and 0.1473 from the matchup against Ambessa. Adding those terms in turn takes TES from **46.3% → 50.9% → 54.6%**.

### How far ahead does the search look?

| Phase | Search | How to read the result |
| --- | --- | --- |
| First bans and first six picks | Now tries every available champion and up to 12 replies. | Rough. Ignore small gaps. |
| Second bans | Searches to the end using about 40 champions. | Widening the pool changed the score by 0.06 percentage points on average over 40 positions. |
| Last four picks | Solves for the best replies over all legal champions and eligible roles. | Exact under the model's assumptions. |

Early in the draft, the search stops after two moves (three at the last two bans of the first phase) or at the second bans, whichever comes first. It scores the picks so far, values each open role at the average of its four best remaining options and accounts for who gets to pick them first.

After all ten picks, the last-pick team can respond to the opponent's role assignments. Fearless lockouts count as extra bans. The search values only the current game.

## Which roles and ratings can the search use?

### Why the tool once put Lulu in the jungle

One jungle game left Lulu's rating there near zero. That beat her below-average support rating, so the search moved her into jungle and recommended another support. Searching thousands of possibilities gives even a single poorly estimated role a chance to dominate the advice.

The assistant now checks **coverage**, a weighted count of pro games for a champion in a role. A game $k$ patches away has weight $\rho_k^2=e^{-2k/40}$, the square of the fraction of the rating carried forward. A game on the target patch counts as 1. A game 14 patches back counts as about 0.5.

Normally a role needs at least 5 games by this count and at least 5% of that champion's total coverage. A role also counts if it makes up at least 30% of the champion's SoloQ games over the previous 90 days. If no role qualifies, the tool keeps the most played role. A champion with no pro picks can fill any role. Two labels flag recommendations without changing their rank.

- **little data** means coverage below 100. This applied to 27% of top suggestions in the final pick phase.
- **rare lately** means pros picked the champion in that role, or banned it, in fewer than 3% of games over the previous 90 days. Bans of a champion with several roles are split between them like its picks.

### Why does the assistant adjust the ratings?

The tool first adds a learned adjustment for how often the champion plays the role in pro games. It then rescales the resulting rating $C_{\mathrm{table}}$ according to its sign. Write $C_{\mathrm{search}}$ for the rating used to compare moves.

$$
C_{\mathrm{search}} =
\begin{cases}
0.75\,C_{\mathrm{table}} & C_{\mathrm{table}}>0,\\
1.13\,C_{\mathrm{table}} & C_{\mathrm{table}}\leq 0.
\end{cases}
$$

In the October replay, Tristana bot went from +0.1117 to +0.0837 logits. Her contribution alone would move an even game to 52.79% before adjustment and 52.09% afterward. Pantheon jungle went from −0.1517 to −0.1714 logits, or 46.22% → 45.73% on the same basis.

**How did we get those multipliers?** A check on later games found that highly rated champions delivered less than forecast. The project then fit a regression on 2024–25 games using tables built before each month. Holding team strength and side fixed, it estimated one multiplier for positive ratings and one for negative ratings, shared by both teams. A multiplier of 1 would leave the ratings alone.

**How convincing is the correction?** Resampling the 2024–25 series gave a 95% interval from −0.82 to +0.05 for the difference between the multipliers. Zero falls inside that interval, so the data are compatible with one common multiplier. The project had already seen the pattern in 2026 before choosing the correction, so 2026 cannot independently confirm it.

In that earlier 2026 analysis, the adjustment reduced the average prediction penalty by about 0.0002, with a 95% interval from −0.00005 to +0.0005. The adjustment remains provisional and applies only to the draft tool. The benchmark below uses unscaled ratings.

## Predicting the actual game

The project chose settings on 2024–25 games and evaluated the prediction models on **9,832 games from January 1 through October 30, 2026**. Games from October 31 onward are reserved. In **walk-forward testing**, each day's player and champion ratings use earlier days' games. The SoloQ interactions use games before the start of the month.

### Why TES gets 40.9% with the actual players

The full prediction model uses a second logistic regression to **recalibrate** the scores, adjusting their scale to match observed win rates. Each month it learns three coefficients from earlier predictions and results. They are a blue-side intercept $\alpha_{\mathrm{side}}$, a multiplier $\beta_{\mathrm{scale}}$ for team plus draft strength, and a first-pick weight $\gamma_{\mathrm{first}}$. The input $I_{\mathrm{first}}$ is $+1$ for blue first pick, $-1$ for red and $0$ if unknown.

$$
z_B =
\alpha_{\mathrm{side}} + \beta_{\mathrm{scale}}(\Delta_{\mathrm{team}} + D_{\mathrm{draft}})
+ \gamma_{\mathrm{first}} I_{\mathrm{first}}
$$

For TES, the daily fit gave $\Delta_{\mathrm{team}}=-0.8501$ and $D_{\mathrm{draft}}=+0.1999$ logits. BLG had first pick. Substituting the October coefficients gives

$$
z_B \approx
0.1346 + 0.7897(-0.8501 + 0.1999) + (-0.0112)(-1)
\approx -0.3677.
$$

With just side and first pick, TES starts at **53.64%**. Adding team strength takes it to **37.15%**. Adding the draft raises it to **40.91%**. The model favored BLG overall.

The replay's 58.82% uses the assistant's October 1 table, adjusted ratings and equal teams. The forecast uses the raw draft term updated through the previous day and scales it together with the team difference. Simply adding player ratings to the replay score would mix the two calculations.

### Does the draft improve predictions?

**Log loss** is the average cost assigned to the observed winners. With $N$ games and the winner probabilities defined earlier, lower is better.

$$
\mathrm{LogLoss} = -\frac{1}{N}\sum_{i=1}^{N}\ln(P_{\mathrm{winner},i})
$$

Always predicting 50% costs $-\ln(0.5)\approx 0.6931$. **Accuracy** counts the fraction of winners called correctly, giving the same credit to a correct 51% prediction as to a correct 99% prediction.

| Inputs beyond side and first pick | Log loss | Accuracy |
| --- | ---: | ---: |
| None | 0.6909 | 53.5% |
| Champion ratings and SoloQ pairs | 0.6848 | 55.4% |
| Team strength | 0.5970 | 67.0% |
| Team strength and champion ratings | 0.5914 | 67.6% |
| Team strength, champion ratings and SoloQ pairs | 0.5903 | 67.9% |
| The same with themes (first version) | **0.5893** | **67.9%** |

The tool has since moved on to the ratings of December 26, 2026, described above with their own result on these games. The next proper test uses games from October 31, 2026 on.

## How reliable are the results?

### How much do the gains depend on the test games?

A **paired bootstrap** compares both models on the same random sample of games. To keep related games together, the benchmark groups games between the same teams on the same calendar day. This approximates a series, though a series crossing midnight can span two groups. Each sample draws 4,548 groups with replacement, so a group can appear more than once.

Each of 2,000 samples gives one gain, the simpler model's log loss minus the more detailed model's. Positive values favor the extra information. The middle 95% of those gains form the intervals below. Differences use the unrounded scores.

| Change | Log loss improvement | 95% bootstrap interval |
| --- | ---: | ---: |
| Add champion ratings to team strength | +0.00554 | +0.00366 to +0.00737 |
| Then add SoloQ matchups and duos | +0.00119 | +0.00047 to +0.00193 |
| Then add themes | +0.00096 | +0.00034 to +0.00167 |

All three intervals lie above zero. The largest improvement still came from knowing who played. Adding team strength to side and first pick alone reduced log loss by about 0.094.

### Do the percentages mean what they say?

**Calibration** measures whether events given a particular probability happen that often. Sort the full model's predictions by blue's win probability and divide them into ten groups of 983 or 984 games. In each group, subtract the mean prediction from the fraction of games blue actually won.

![Calibration gaps for ten groups of predictions. The biggest gap is in the group with a 63.7% average prediction, where blue won 60.2%.](figures/calibration.svg)

At an average prediction of 78.2%, blue won 772 of 983 games (78.5%). The largest gap went the other way. At 63.7%, blue won 60.2%, a shortfall of 3.47 percentage points using unrounded values.

This measures the full model on drafts that teams actually played. It cannot tell us how often TES would have won had they taken Tristana fourth.

## How much should you trust a recommendation?

**Does the search compute what it claims?** Tests compare second bans and the last four picks against a slower solver that tries every option on small champion pools. Other tests check the scorer's unadjusted values against the fitted model and recompute prediction results from saved runs.

**Do teams lose more often when they pass up the top picks?** A pick's **regret** is the best available win probability minus the win probability of the actual choice, both from the picking team's perspective. In the replay TES gave up 8.3 points on Pantheon and zero on Tristana. BLG gave up 4.9 on Yone and 7.6 on Maokai. From TES's perspective those changes explain the whole swing, $54.6-8.3+4.9+7.6=58.8$.

An earlier check used champion strengths alone. In 5,281 games in 2026, the teams' total regrets over the last four picks differed by more than two percentage points. The team with the larger total won 46.2% of the time. Adding SoloQ pairs left the top pick unchanged in only 20–30% of decisions. Both checks predate the fix for Fearless series crossing midnight. The current advice still needs its own check.

**What might the model miss?** It rates Azir and Ryze mid, Pantheon jungle, and Jhin and Corki bot among the weakest picks in their roles. It has no direct measure of player comfort. Themes capture engage, poke and similar traits only through pairs of champions, not across the whole composition. The source of the disagreement with pros remains open.

### What else has been tested?

Pick and ban rates added little once the model knew team strength. Accounting for pick order barely moved the ratings, even for champions often picked blind.

Using SoloQ to estimate a champion's individual strength across patches improved log loss by 0.00019 on 9,524 pro games in 2025. The 95% interval ran from −0.00006 to +0.00044, below the 0.0005 minimum set in advance. The project kept individual champion ratings based on pro games. The [experiment notes](README.md#everything-i-tried) record the other experiments and their results.

## Running the example

With the [data](README.md#running-it) and the original game ordering, run these from the project root. `DRAFT_PAIRS=themes` selects the version just before December 26. It includes interactions across lanes and the December 25 team ratings. It does not restore the December 23 model used in the calculations above.

Here are the last five decisions from the replay with themes. Each percentage belongs to the team making the move.

| Turn | Actual move | Best move under the model |
| --- | --- | --- |
| BLG last ban | Xin Zhao, 43.8% | Tristana, 47.5% |
| TES fourth pick | Pantheon, 45.8% | Poppy or Tristana, 56.2% |
| BLG fourth pick | Yone, 44.5% | Dr. Mundo or Xerath, 54.2% |
| BLG fifth pick | Maokai, 34.9% | Ornn, 44.5% |
| TES fifth pick | Tristana, 65.1% | Tristana, 65.1% |

```bash
DRAFT_PAIRS=themes .venv/bin/python -m draft_analysis.engine.search example -n 100297
```

To compare TES's fourth picks directly, enter each team's picks and bans in its own order. The cutoff keeps the same training games as the replay. Include the champions locked out by games 1 and 2 so the search has the same choices.

```bash
DRAFT_PAIRS=themes .venv/bin/python -m draft_analysis.engine.search recommend \
    --first-pick red --patch 16.20 --cut 2026-10-01 \
    --blue-bans "Olaf,Cassiopeia,Lee Sin,Ahri,Sylas" \
    --red-bans "Akali,Rumble,Nocturne,Yunara,Xin Zhao" \
    --blue-picks "Syndra,Lulu,Renekton" \
    --red-picks "Renata Glasc,Ambessa,Kalista" \
    --fearless "Aatrox,Alistar,Ashe,Ezreal,Gnar,Jarvan IV,Jayce,Jhin,K'Sante,\
LeBlanc,Locke,Lucian,Milio,Nautilus,Orianna,Qiyana,Seraphine,Vi,Viktor,Wukong"
```

Poppy and Tristana tie at **56.239%**. TES can still wait for Tristana. This time BLG's best reply to either pick is Dr. Mundo and Xerath, and TES takes the other champion last. The `then` column shows BLG's two replies and TES's last pick. The `strength` column is the champion rating before rescaling. The `win%` column scores the complete line after rescaling and adding the matchups.

### Where to check the calculations

| Question | Source in this checkout |
| --- | --- |
| Which games have a complete pick order? | [Data checks](tests/test_rules.py) count the ten pick slots separately from final roles. |
| How are skill and champion ratings estimated? | [Joint ratings](draft_analysis/ratings/joint_ratings.py) builds the win equation and the penalties for skill and rating changes. |
| Where does the 0.1363 come from? | [SoloQ pairs](draft_analysis/model/soloq_pairs.py) fits the matchup. The October table stores Kalista against Tristana, so the sign flips for TES. |
| How did the December 23 model get 58.8%? | [Strength table](draft_analysis/engine/strength_table.py) forecasts ratings. [Scorer](draft_analysis/engine/scorer.py) adjusts them and adds the pair terms. |
| Why do positive and negative ratings get different weights? | [Next-patch check](draft_analysis/analysis/next_patch.py) compares the table's predictions with later games. |
| Why do two moves tie? | [Endgame search](draft_analysis/engine/endgame.py) finds the best remaining picks and assigns roles. |
| How are the prediction results checked? | [Results tests](tests/test_results.py) recompute log loss and the paired comparisons when the saved predictions are present. |
