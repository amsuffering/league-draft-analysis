# How much does the draft matter in League of Legends?

Before a game of League, two teams of five take turns picking the characters they'll play
(champions) and banning others so neither team can pick them. That's the draft.

I built a tool that suggests picks and bans and estimates each team's chance of winning as
the draft unfolds. If my team wants Tristana, can we afford to pick someone else first? What
could the other team do to make us regret it? The tool assumes the teams are equally good. I
also built a model that knows who's playing, to see how much the draft helps predict real games.

**The short answer:** the draft matters, but who's playing matters far more. Knowing the
players was enough to call 67.0% of games, and adding the draft made it 67.9%. My newest draft
model doesn't call more winners than my previous one, but its win chances are more accurate in
smaller leagues. In the top leagues I can't show that they are.

![The draft tool showing the teams' picks and bans, win chances and suggested moves](figures/draft-tool.png)

You can step through that draft yourself. From the repo root, this needs Python and nothing else:

```bash
python3 -m draft_analysis.app.demo    # then open http://localhost:8765
```

## Why I built it

I had two goals, and a perfect draft tool wasn't one of them.

**Understand machine learning by using it.** I wanted a better grasp of the ideas and of how
they get applied, on a subject I already know well. So I spent a lot of this project asking
what a result meant, and whether it made sense for League.

**See how far AI models can take an abstract idea.** I started with a
[loose brainstorm](initial.md) and wanted to find out how well they could turn it into something
concrete. AI agents wrote nearly all the code and ran the experiments. I used Claude and GPT-6.3
Astra, with Astra also advising, reviewing and writing documentation. I set the goals, made the
decisions, supplied the League knowledge and judged the results.

Some of the changes came from questions like these:

| What I asked | What it led to |
| --- | --- |
| Why suggest Camille before we know her lane opponent? | The search had already counted the risk, but the page listed ten options however far behind they were. It now shows only the close ones and labels how risky each is to pick blind. |
| If a champion wins 53% of its games, is that the champion, or the enemies it gets picked into? | Good matchups were being counted twice. Champion ratings and matchups are now learned together. Predictions didn't measurably improve, but the old way was wrong. |
| Why does this team have no marksman? | A champion in a role it's almost never played in was rated about average. Unusual roles now start with a penalty. |
| Does it know that some champions get stronger in long games? | It didn't. The effect is real in pro games, but at draft time nobody knows how long the game will last. Adding it barely changed the predictions, so I left it out. |

## How it works

If the best teams keep picking a champion, that champion can look great even if it's doing
very little for them. I estimate player and champion strength together from pro games. I
give a champion a separate rating for each job it can do on a team (its role). The ratings
can change with each update to the game, called a patch.

There are too few pro games to learn much about most pairs of champions. For that I use
Solo Queue (SoloQ), the ranked games people play online. I look at who does well together
and who does well against whom, after accounting for how good each champion is on its own.
I use pro results to estimate how much of that carries over.

That gives me a way to score a finished draft. To recommend a move, I use **minimax**.
For each pick I ask what the other team could do in reply if they wanted to leave me with
the worst possible draft. I take the pick with the best outcome against that reply.
Early on, the tool looks a few moves ahead and estimates what's left for each role.
After the last ban it can solve the remaining four picks exactly, given its ratings and
the roles it allows.

[Walk through a real draft](overview.md) to see how Top Esports got Tristana and where
the percentages come from.

## Results

The percentages above come from an [earlier comparison](overview.md#does-the-draft-improve-predictions).
Knowing only the side and who picked first called 53.5% of winners.

A pick can move a team closer to winning while still leaving it the underdog. So I also
measure **log loss**, the average penalty for the probability I gave the eventual winner.
A confident wrong call costs a lot. Lower is better. I call the reduction in log loss from
adding the draft, keeping the team ratings fixed, the **draft score**. Higher is better.

I froze the latest changes and [tested them once](draft_hunt/test2026_result.txt) on
9,832 pro games from January through October 2026. I'd used those games for earlier ideas.

| What went into the prediction | Draft score |
| --- | ---: |
| Previous draft model | 0.00823 |
| New model the tool can use to compare picks | 0.01146 |
| Also using pros' choices and play styles to forecast real games | 0.01174 |

The tool's draft model gained **0.00323**. The 95% interval was 0.00182 to 0.00471.
I estimated that range by repeatedly drawing whole series of games at random with
replacement and comparing both models on each sample. That's a paired bootstrap.
The new model still calls about the same share of winners, 68.1% against 68.2%. What improved
is how close its percentages are to what happens.

Almost all of that gain came from smaller leagues. In the top regions and international
events the gain was 0.0002, too small to tell from noise. And these tests only tell me
about drafts teams actually played. I don't get to see what would have happened if they'd
followed the suggestions.

The saved forecasts are in the repo, so you can recompute these draft scores with
[recheck.py](draft_hunt/recheck.py). That checks the arithmetic. Making the forecasts again
takes the full data. One known flaw: a player's home league is worked out from the whole year,
including later games. It affects the old and new models alike.

## What I learned

- **How a team won helps.** Gold, towers and kills told me more about team strength
  than wins alone. Giving champions the same credit backfired. A champion that spends a
  lot of time collecting gold can look strong just for doing its job.
- **A pair can tell me more than a win rate.** A champion's usual SoloQ win rate did
  little for pro predictions. But the same support, Yuumi, looked good with Tristana
  and bad with Ezreal. Recent changes in win rate among highly ranked players helped too.
- **The search finds holes in the ratings.** It once put Lulu in the jungle. She'd played
  there once, so her rating was close to average. That beat her rating in her usual
  support role. I now check how often champions actually play each role.

Most ideas didn't help. [Everything I tried](experiments.md) lists those too.

## Running it

The demo above has one saved draft. For the rest I used Python 3.12. Without any game data,
you can check the endgame solver against a search that tries every move on small examples, and
recompute the 2026 result.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q tests/test_endgame.py
python draft_hunt/recheck.py
```

The data files are large, so I keep them out of Git. For the pro games, put the yearly
Oracle's Elixir CSVs in `data/raw/oracles_elixir/` with their original filenames.
Then run `python -m draft_analysis.data.ingest`.

I collected SoloQ games through Riot's API on a small rented server. Collection needs a
Riot API key. I don't redistribute those games. The default tool needs
`data/processed/soloq_games.parquet` and the matching final statistics in `data/soloq_stats/`.
The pro files alone won't reproduce the tool, the replay or the reported results.
The [SoloQ importer](draft_analysis/data/soloq_ingest.py) and [pair model](draft_analysis/model/soloq_stats.py) describe the input formats.

With the data in place, run these separately. The web server prints the address to open.
Some tests skip when the data or saved predictions are missing.

```bash
python -m draft_analysis.app.server
python -m draft_analysis.engine.search example
python -m pytest -q tests
```

## Where things are

Under [draft_analysis](draft_analysis/), `data/` reads the games, `ratings/` estimates
player strength and `model/` learns from drafts. The search is in `engine/`, the web
page in `app/` and the checks on the estimates in `analysis/`. The [tests](tests/)
include the older prediction benchmarks. [experiments.md](experiments.md) is the full record,
and the `log.md` files are the AI agents' own notes.

## What's unfinished

I trust small differences between early picks very little. The tool also assumes anyone
can play the champions it suggests. In a series where champions can't be reused, it rules
out earlier picks but doesn't plan what to save for later games. The next test needs
games from October 31, 2026 onward.

## Data and legal note

Pro game data comes from [Oracle's Elixir](https://oracleselixir.com/tools/downloads), collected and
released by Tim Sevenhuysen. Champion portraits come from Riot's Data Dragon.

This is a free fan project. League Draft Analysis isn't endorsed by Riot Games and doesn't reflect the views or opinions of Riot Games or anyone officially involved in producing or managing Riot Games properties. Riot Games, and all associated properties are trademarks or registered trademarks of Riot Games, Inc.
