"""What a champion's games look like, and what has changed in them lately: 195 numbers per draft for the second stage (choices.py).

Why: ratings and pairs only know who won. Pros' final stats also say how a champion is played: who dies a lot, who needs the farm, who
is ahead at 15 minutes, who does the vision. Two things in them say something about games to come that ratings and pairs miss:

- Styles: a champion-role's average stats of the past year against the role's average, and how the five of a team go together (summaries).
  Nothing in particular stands out: teams without a champion that is weak at something do a little better than their ratings, and so on
  through many small effects.
- Changes: how far a champion's stats of the last weeks are from what was expected of the champion, the player and the opponent. They
  move before the results do.

Each number gets one shrunken weight, learned on the results of earlier months. Found by an agent in a search of about 130 settings
(draft_hunt/log.md row 84), written again here with the same gain (row 129): about 0.0004 on 2024 and on 2025, 0.0001 on 2020-23. Expect
less than on 2024-25, where it was picked.

Who plays in the game that is forecast never matters. Its players' past games count towards what was expected of their champions then.
Everything is from games that were over before the week began (Monday).
"""
import numpy as np
import pandas as pd

from draft_analysis.data.ingest import ROLES
from draft_analysis.paths import RAW_OE_DIR, versioned
from draft_analysis.ratings.margins import team_stats

FINAL = ["kills", "deaths", "assists", "damagetochampions", "damagetakenperminute", "damagemitigatedperminute", "damagetotowers", "wardskilled", "visionscore",
         "earnedgold", "total cs", "monsterkills"]
AT_15 = ["golddiffat15", "xpdiffat15", "csdiffat15", "killsat15", "assistsat15", "deathsat15"]
TEAM = ["towers", "dragons", "barons", "inhibitors", "win_speed"]  # for the changes, the same for all five
SIGN, ROLE = np.repeat([1.0, -1.0], 5), np.tile(np.arange(5), 2)
SLOTS = [f"{s}_{r}" for s in ("blue", "red") for r in ROLES]
DAY = np.timedelta64(1, "D")
FINISHED = np.timedelta64(3, "h")  # a game that began less than this before the week may still have been going on
# Half-lives in days and pseudo-picks. Judgment, by the agent that found it; one half-life of 120 days gives half the gain of the three.
STYLE_DAYS, STYLE_SHRINK = 365, 30
CHANGE_DAYS, CHANGE_SHRINK = (35, 120, 365), 50
# What was expected of a champion, its opponent and the player: step per pick (shared by a week's picks) and half-life. Judgment.
CHAMPION, OPPONENT, PLAYER = (0.014, 1200), (0.004, 900), (0.012, 500)


def player_stats(games):
    """games x 10 picks (blue top to sup, then red) x stats, nan where Oracle's Elixir has none. Final stats as log per 30 minutes."""
    path = versioned("style_stats").with_suffix(".parquet")
    if not path.exists():
        cols = ["gameid", "side", "position", "gamelength", *FINAL, *AT_15]
        raw = pd.concat(pd.read_csv(p, usecols=cols, low_memory=False) for p in sorted(RAW_OE_DIR.glob("*_LoL_esports_match_data_from_OraclesElixir.csv")))
        path.parent.mkdir(parents=True, exist_ok=True)
        raw[raw.position.isin(ROLES)].drop_duplicates(["gameid", "side", "position"]).to_parquet(path, index=False)
    t = pd.read_parquet(path)
    minutes = np.maximum(10, t.gamelength / 60)
    for c in FINAL:
        t[c] = np.log1p(t[c] * (1 if c.endswith("perminute") else 30 / minutes))
    game = pd.Index(games.game_id).get_indexer(t.gameid)
    t, game = t[game >= 0], game[game >= 0]
    out = np.full((len(games), 10, len(FINAL + AT_15)), np.nan)
    out[game, t.side.map({"Blue": 0, "Red": 5}).to_numpy() + pd.Index(ROLES).get_indexer(t.position)] = t[FINAL + AT_15]
    return out


def _add(table, at, x):
    """table[at] += x, for places that come up more than once."""
    for k in range(x.shape[1]):
        table[:, k] += np.bincount(at, x[:, k], minlength=len(table))


def _unit(x, normal):
    return np.clip((x - x[normal].mean(0)) / np.maximum(1e-6, x[normal].std(0)), -6, 6)


class Past:
    """The games in weekly steps. edge: what was expected of the teams in each game, in logits (blue's)."""

    def __init__(self, games, edge):
        names, champion = np.unique(games[[f"{s}_champion" for s in SLOTS]].to_numpy(str), return_inverse=True)
        self.spot, self.S = champion.reshape(-1, 10) * 5 + ROLE, 5 * len(names)  # champion-role of every pick
        people = np.stack([games[f"{s}_player_id"].fillna(games[f"{s}_player"]).to_numpy() for s in SLOTS], 1)
        self.player = pd.factorize(people.ravel())[0].reshape(-1, 10)  # -1: unknown
        self.edge = np.tanh(edge / 2)[:, None] * SIGN
        date, week, year = games.date.to_numpy(), games.date.dt.to_period("W").to_numpy(), games.date.dt.year.to_numpy()
        starts = np.r_[0, np.flatnonzero(week[1:] != week[:-1]) + 1, len(games)]
        self.weeks, before, last = [], 0, date[0]  # (games that finished since the last week began, the week's games, days since then)
        for a, b in zip(starts[:-1], starts[1:]):
            over = max(before, int(np.searchsorted(date, date[a] - FINISHED)))
            self.weeks.append((slice(before, over), slice(a, b), (date[a] - last) / DAY))
            before, last = over, date[a]
        self.first, self.second = year == year[0], year == year[0] + 1  # the years that set the scales: too early for any forecast

    def scaled(self, x):
        """Per role, in sds of the first year."""
        x = x.reshape(-1, 5, x.shape[2])
        ref = x[np.repeat(self.first, 2)]
        return np.clip((x - np.nanmean(ref, 0)) / np.maximum(np.nanstd(ref, 0), 0.01), -4, 4).reshape(-1, 10, x.shape[2])

    def styles(self, x):
        """games x 10 x stats: a champion-role's average of the past year against the role's average, for teams as strong."""
        K, out = x.shape[2], np.zeros(x.shape)
        champion, role = np.zeros((3, self.S, K)), np.zeros((3, 5, K))
        square = (self.edge[self.first] ** 2).mean()
        for past, now, days in self.weeks:
            champion *= 0.5 ** (days / STYLE_DAYS)
            role *= 0.5 ** (days / STYLE_DAYS)
            known, value, at = np.isfinite(x[past]).reshape(-1, K) * 1.0, np.nan_to_num(x[past]).reshape(-1, K), self.spot[past].ravel()
            edge = self.edge[past].reshape(-1, 1)
            for table, v in zip(champion, (value, known, edge * known)):
                _add(table, at, v)
            for table, v in zip(role, (value, known, edge * value)):
                _add(table, at % 5, v)
            mean, slope = role[0] / (role[1] + 1), role[2] / (role[1] * square + 10)
            every = np.arange(self.S) % 5
            out[now] = ((champion[0] - mean[every] * champion[1] - slope[every] * champion[2]) / (champion[1] + STYLE_SHRINK))[self.spot[now]]
        return out

    def changes(self, x):
        """games x (CHANGE_DAYS x stats), blue minus red: what the last weeks' picks of a champion-role did beyond what was expected."""
        K, n = x.shape[2], len(x)
        e = self.edge[:, :, None]
        x = x - e * np.nanmean((x * e)[self.first], 0) / (e[self.first] ** 2).mean()
        champion, opponent, player = np.zeros((self.S, K)), np.zeros((self.S, K)), np.zeros((self.player.max() + 2, K))  # last player: unknown
        role, role_n = np.zeros((5, K)), np.zeros((5, K))
        total, count, out = np.zeros((len(CHANGE_DAYS), self.S, K)), np.zeros((len(CHANGE_DAYS), self.S, K)), np.zeros((n, len(CHANGE_DAYS), K))
        for past, now, days in self.weeks:
            known, value, at = np.isfinite(x[past]).reshape(-1, K) * 1.0, np.nan_to_num(x[past]).reshape(-1, K), self.spot[past].ravel()
            tables = ((champion, at, CHAMPION), (opponent, np.roll(self.spot[past], 5, 1).ravel(), OPPONENT), (player, self.player[past].ravel() % len(player), PLAYER))
            for table, _, (_, half) in tables:
                table *= 0.5 ** (days / half)
            fade = 0.5 ** (days / np.array(CHANGE_DAYS))[:, None, None]
            total *= fade
            count *= fade
            surprise = (value - (role / (role_n + 10))[at % 5] - sum(table[i] for table, i, _ in tables)) * known
            for table, i, (step, _) in tables:
                _add(table, i, surprise * (step / (1 + step * np.bincount(i, minlength=len(table))[i]))[:, None])  # a week's picks share the step
            player[-1] = 0
            role, role_n = 0.93 * role, 0.93 * role_n
            _add(role, at % 5, value)
            _add(role_n, at % 5, known)
            for t, c in zip(total, count):
                _add(t, at, surprise)
                _add(c, at, known)
            out[now] = np.einsum("hgsk,s->ghk", (total / (count + CHANGE_SHRINK))[:, self.spot[now]], SIGN)
        return _unit(out.reshape(n, -1), self.second)

    def summaries(self, x):
        """How the five of each team go together, blue minus red: sum, products of two and of three, products of two times the enemy's sum,
        lowest, highest, spread."""
        x = np.clip(x / np.maximum(x[self.second].std((0, 1)), 0.01), -4, 4).reshape(len(x), 2, 5, -1)
        s, squares, cubes = x.sum(2), (x ** 2).sum(2), (x ** 3).sum(2)
        two = (s ** 2 - squares) / 2
        three = (s ** 3 - 3 * s * squares + 2 * cubes) / 6
        parts = (s, two, three, two * s[:, ::-1], x.min(2), x.max(2), squares - s ** 2 / 5)
        return _unit(np.concatenate([p[:, 0] - p[:, 1] for p in parts], 1), self.second)


def style_columns(games, edge):
    """games x 195, blue minus red. edge: what was expected of the teams, in logits. The first two years only set the scales."""
    past, x = Past(games, edge), player_stats(games)
    team = team_stats(games)[TEAM].to_numpy(float)[:, None] * SIGN[None, :, None]
    return np.c_[past.summaries(past.styles(past.scaled(x))), past.changes(past.scaled(np.concatenate([x, team], 2)))]
