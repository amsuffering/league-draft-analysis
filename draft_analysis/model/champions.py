"""Champion x role strength per patch: index structures for the win equation's draft terms.

Each champion-role (Gragas top and Gragas jungle are separate) gets one strength value per patch it was
played on. Consecutive values are linked by an Ornstein-Uhlenbeck chain over patch order (see Model), so a
patch with few games borrows from its neighbours, the way a player-month borrows from other months.

Patch order: patches are strings ("13.10" comes after "13.09", not between "13.1" and "13.2"), so they're
ranked numerically by (season, patch). Patches are ranked globally, so a gap of k ranks between two
appearances of a champion-role means k patches went by. The few games without a patch (mostly LSPL
2016-17) take the patch of the game played just before them.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from draft_analysis.data.ingest import ROLES


UPDATES = Path(__file__).with_name("champion_updates.csv")


def patch_key(patch):
    return tuple(int(x) for x in patch.split("."))


def patch_order(games):
    return sorted(games.patch.dropna().unique(), key=patch_key)


def patch_ranks(games):
    """Position of each game's patch in the global patch order. `games` must be sorted by date."""
    rank = games.patch.map({p: i for i, p in enumerate(patch_order(games))})
    return rank.ffill().bfill().astype(int).to_numpy()


def champion_updates(games):
    """Reworks from the League wiki's Champion_update page (champion_updates.csv, curated 2026-11-26), as
    (champion, kind, rank of the first patch in the data at or after the update). kind "new": gameplay and
    visual updates (and Aurelion Sol's comprehensive update), essentially a new champion. "changed": gameplay or
    class-scale updates, which can replace an ability (Mel) without a new kit. Wiki patches V25.x/V26.x are
    Oracle's Elixir's 15.x/16.x. Visual- and sound-only updates aren't listed."""
    u = pd.read_csv(UPDATES, dtype={"patch": str})
    keys = [patch_key(p) for p in patch_order(games)]
    u["rank"] = [int(np.searchsorted(np.array(keys, dtype="i,i"), np.array([patch_key(p)], dtype="i,i"))[0]) for p in u.patch]
    return u[u["rank"] < len(keys)]


class ChampionStates:
    """W: games x states, +1 for each blue champion-role-patch, -1 for each red, so W @ strength is the
    draft's contribution to the blue-minus-red logit. Chains: consecutive patches of one champion-role."""

    def __init__(self, games, reworks=True):
        patch = patch_ranks(games)
        rows, keys, signs = [], [], []
        for side, sign in (("blue", 1.0), ("red", -1.0)):
            for r in ROLES:
                rows.append(np.arange(len(games)))
                keys.append(games[f"{side}_{r}_champion"].to_numpy() + "|" + r)
                signs.append(np.full(len(games), sign))
        rows, keys, signs = np.concatenate(rows), np.concatenate(keys), np.concatenate(signs)
        slots = pd.DataFrame({"game": rows, "champ_role": keys, "patch": patch[rows], "sign": signs})
        states = slots[["champ_role", "patch"]].drop_duplicates().sort_values(["champ_role", "patch"], ignore_index=True)
        col = pd.MultiIndex.from_frame(states).get_indexer(pd.MultiIndex.from_frame(slots[["champ_role", "patch"]]))
        self.states, self.S = states, len(states)
        self.W = sp.csr_matrix((slots.sign, (slots.game, col)), shape=(len(games), self.S))
        cr = states.champ_role.to_numpy()
        i = np.where(cr[1:] == cr[:-1])[0]
        # A rework between two consecutive patches of a champion-role: "new" cuts the chain (the champion starts
        # over), "changed" flags the step so the model can allow a bigger jump there.
        champ = pd.Series(cr).str.rsplit("|", n=1).str[0].to_numpy()
        pr = states.patch.to_numpy()
        changed = np.zeros(len(i), bool)
        if reworks:
            new = np.zeros(len(i), bool)
            for c, kind, rank in champion_updates(games)[["champion", "kind", "rank"]].itertuples(index=False):
                hit = (champ[i] == c) & (pr[i] < rank) & (pr[i + 1] >= rank)
                (new if kind == "new" else changed)[hit] = True
            i, changed = i[~new], changed[~new]
        self.tr_from, self.tr_to, self.tr_changed = i, i + 1, changed
        self.tr_patches = (pr[i + 1] - pr[i]).astype(float)
        self.first = np.setdiff1d(np.arange(self.S), i + 1)
        self.game_patch = patch


PRESENCE_SHRINK = 10  # pseudo-games of 0 picks/bans, so a champion's first few games don't set extreme rates


SERIES_GAP = np.timedelta64(6, "h")  # 99.9% of a series' games start within 4 h of the one before


def fearless_locks(games):
    """For each game, the champions locked out by fearless draft: everything played earlier in its series.

    Oracle's Elixir has no fearless flag, so a series counts as fearless when no champion is played twice across its
    games. That's 0-3% of 2024 LCK/LPL/LEC series and ~100% of most leagues from 2025. A series is the same two teams
    with rising game numbers, each game within SERIES_GAP of the last. Not "the same day": 2% of 2026's later games
    start after midnight, which used to split their series and drop the locks. Only a game's own locks come from
    earlier games. Whether its series is fearless looks at all of it.
    """
    a, b = games.blue_team_id.fillna("").to_numpy(), games.red_team_id.fillna("").to_numpy()
    pair, number, date = np.where(a < b, a + b, b + a), games.game_in_series.to_numpy(), games.date.to_numpy()
    played = games[[f"{s}_{r}_champion" for s in ("blue", "red") for r in ROLES]].to_numpy()
    locks = [frozenset()] * len(games)
    order = np.lexsort((date, pair))
    p, n, d = pair[order], number[order], date[order]
    same = (p[1:] == p[:-1]) & (n[1:] > n[:-1]) & (d[1:] - d[:-1] < SERIES_GAP)
    for rows in np.split(order, np.flatnonzero(~same) + 1):
        if len(rows) < 2 or len(set(played[rows].ravel())) < played[rows].size:
            continue
        seen = set()
        for g in rows:
            locks[g] = frozenset(seen)
            seen |= set(played[g])
    return locks


def presence(games, half_life_days):
    """Pick rate (per champion-role) and ban rate (per champion) of each picked champion, from earlier days only.

    Rates are recency-weighted over all leagues: picks or bans / games the champion was available in. A champion
    counts as available from its first appearance in any draft, except in games where fearless locked it out
    (otherwise a champion used in game 1 of every fearless series would look unpopular). Returns two arrays,
    games x 10 slots (blue top..sup, red top..sup): pick rate and ban rate.
    """
    slots = [f"{s}_{r}_champion" for s in ("blue", "red") for r in ROLES]
    ban_cols = [f"{s}_ban{i}" for s in ("blue", "red") for i in range(1, 6)]
    names = pd.Index(sorted(set(games[slots].stack()) | set(games[ban_cols].stack().dropna())))
    C = len(names)
    pick_ix = np.stack([names.get_indexer(games[c]) for c in slots], 1)
    ban_ix = np.stack([names.get_indexer(games[c]) for c in ban_cols], 1)  # -1 = no ban
    role_ix = np.tile(np.arange(5), 2)
    locks = fearless_locks(games)
    day = games.date.dt.floor("D").to_numpy()
    starts = np.r_[0, np.where(day[1:] != day[:-1])[0] + 1, len(games)]

    avail, picks, bans = np.zeros(C), np.zeros((C, 5)), np.zeros(C)
    seen = np.zeros(C, bool)
    pick_rate, ban_rate = np.zeros((len(games), 10)), np.zeros((len(games), 10))
    last = day[0]
    for a, b in zip(starts[:-1], starts[1:]):
        decay = 0.5 ** ((day[a] - last) / np.timedelta64(1, "D") / half_life_days)
        avail *= decay
        picks *= decay
        bans *= decay
        last = day[a]
        den = avail + PRESENCE_SHRINK
        pick_rate[a:b] = picks[pick_ix[a:b], role_ix] / den[pick_ix[a:b]]
        ban_rate[a:b] = bans[pick_ix[a:b]] / den[pick_ix[a:b]]
        seen[pick_ix[a:b].ravel()] = True
        seen[ban_ix[a:b][ban_ix[a:b] >= 0]] = True
        avail += seen * (b - a)
        for g in range(a, b):
            if locks[g]:
                avail[names.get_indexer(list(locks[g]))] -= 1
        np.add.at(picks, (pick_ix[a:b].ravel(), np.tile(role_ix, b - a)), 1)
        np.add.at(bans, ban_ix[a:b][ban_ix[a:b] >= 0], 1)
    return pick_rate, ban_rate


ROLE_SHARE_BINS = (0.05, 0.2, 0.5)  # off-role, occasional flex, regular flex; 0.5+ is the champion's main role
# Fewer recency-weighted pro picks than this, in any role: no role history to speak of. Judgment, untested, and a cliff:
# slipping under it with no new games cost Janna sup ~1 win% point at once. Try a gradual version when touching this.
NEW_CHAMPION = 3.0


def role_share(games, half_life_days):
    """games x 4: blue minus red count of picked champions per role-share bin, from earlier days only.

    A pick's role share = the champion's recency-weighted pro picks in that role / in all roles. Bins: < 5%
    (off-role, e.g. Locke bot), 5-20%, 20-50%, and a separate column for champions with under NEW_CHAMPION weighted
    picks. Main-role picks (50%+) are the baseline. Each column gets one learned weight in the win equation, so the
    games decide whether unusual flexes win or lose more than the champion-role's own strength says. That matters
    because a champion-role seen in few games sits near the prior (average) strength.
    """
    slots = [f"{s}_{r}_champion" for s in ("blue", "red") for r in ROLES]
    names = pd.Index(sorted(set(games[slots].stack())))
    pick_ix = np.stack([names.get_indexer(games[c]) for c in slots], 1)
    role_ix = np.tile(np.arange(5), 2)
    sign = np.r_[np.ones(5), -np.ones(5)]
    day = games.date.dt.floor("D").to_numpy()
    starts = np.r_[0, np.where(day[1:] != day[:-1])[0] + 1, len(games)]
    picks = np.zeros((len(names), 5))
    out = np.zeros((len(games), len(ROLE_SHARE_BINS) + 1))
    last = day[0]
    for a, b in zip(starts[:-1], starts[1:]):
        picks *= 0.5 ** ((day[a] - last) / np.timedelta64(1, "D") / half_life_days)
        last = day[a]
        p = pick_ix[a:b]
        total = picks[p].sum(2)
        share = picks[p, role_ix] / np.maximum(total, 1e-9)
        new = total < NEW_CHAMPION
        for k, (lo, hi) in enumerate(zip((0.0,) + ROLE_SHARE_BINS[:-1], ROLE_SHARE_BINS)):
            out[a:b, k] = ((share >= lo) & (share < hi) & ~new) @ sign
        out[a:b, -1] = new @ sign
        np.add.at(picks, (p.ravel(), np.tile(role_ix, b - a)), 1)
    return out


def role_picks_at(games, half_life_days, end):
    """Recency-weighted pro picks per champion and role from games on days before `end` (role_share's counts as of
    that day), as (champion names, champions x 5 array)."""
    day = games.date.dt.floor("D")
    g = games[(day < pd.Timestamp(end).floor("D")).to_numpy()]
    w = 0.5 ** ((pd.Timestamp(end).floor("D") - g.date.dt.floor("D")).dt.days.to_numpy() / half_life_days)
    names = pd.Index(sorted(set(games[[f"{s}_{r}_champion" for s in ("blue", "red") for r in ROLES]].stack())))
    picks = np.zeros((len(names), 5))
    for s in ("blue", "red"):
        for k, r in enumerate(ROLES):
            np.add.at(picks[:, k], names.get_indexer(g[f"{s}_{r}_champion"]), w)
    return names, picks


PICK_POSITION = {"F": (1, 4, 5, 8, 9), "S": (2, 3, 6, 7, 10)}  # overall pick slot of each team's 1st..5th pick


def counterpick_order(games):
    """games x 5 roles: +1 if blue picked its laner after red's laner (blue had the counterpick), -1 if red did,
    0 when pick order is missing. Pick slots come from first_pick_side (F picks 1, 4, 5, 8, 9; S picks 2, 3, 6,
    7, 10), not from side.

    Why: a champion picked blind can be countered and one picked last can counter, so a champion usually picked
    early reads weaker than it is (Arvind). With one learned weight per role in the win equation, the champion
    strengths no longer have to carry that.
    """
    out = np.zeros((len(games), 5))
    fp = games.first_pick_side.fillna("").str.lower().to_numpy()
    slot = {}
    for s in ("blue", "red"):
        picks = games[[f"{s}_pick{i}" for i in range(1, 6)]].to_numpy()
        pos = np.where((fp == s)[:, None], np.array(PICK_POSITION["F"])[None], np.array(PICK_POSITION["S"])[None])
        slot[s] = np.zeros((len(games), 5))
        for k, r in enumerate(ROLES):
            hit = picks == games[f"{s}_{r}_champion"].to_numpy()[:, None]
            slot[s][:, k] = np.where(hit.any(1), (pos * hit).sum(1), 0)
    known = (slot["blue"] > 0) & (slot["red"] > 0) & (fp != "")[:, None]
    out[known] = np.sign(slot["blue"] - slot["red"])[known]
    return out


ENEMIES_SEEN = {1: 0, 2: 1, 3: 1, 4: 2, 5: 2, 6: 3, 7: 3, 8: 4, 9: 4, 10: 5}  # enemy picks visible at each slot


def pick_lateness(games):
    """games x champion-roles: how late each picked champion-role was picked, as (columns, names).

    Entry = +-(enemies visible when picked - 2.5) / 2.5, from -1 (first pick, nothing seen) to +1 (last pick, all 5
    seen); + for blue's picks, - for red's; 0 when pick order is missing. One learned weight per champion-role, so
    a champion that needs information (Pantheon jungle loses blind) gets a positive weight and a safe blind pick
    ~0. Team-wide lateness isn't identified: every team sees 12 (first pick team) or 13 enemy picks in total.
    """
    fp = games.first_pick_side.fillna("").str.lower().to_numpy()
    rows, keys, vals = [], [], []
    for s, sign in (("blue", 1.0), ("red", -1.0)):
        picks = games[[f"{s}_pick{i}" for i in range(1, 6)]].to_numpy()
        pos = np.where((fp == s)[:, None], np.array(PICK_POSITION["F"])[None], np.array(PICK_POSITION["S"])[None])
        for r in ROLES:
            champ = games[f"{s}_{r}_champion"].to_numpy()
            hit = picks == champ[:, None]
            ok = hit.any(1) & (fp != "")
            slot = (pos * hit).sum(1)[ok]
            rows.append(np.where(ok)[0])
            keys.append(champ[ok] + "|" + r)
            vals.append(sign * (np.vectorize(ENEMIES_SEEN.get)(slot) - 2.5) / 2.5)
    rows, keys, vals = np.concatenate(rows), np.concatenate(keys), np.concatenate(vals)
    names, col = np.unique(keys, return_inverse=True)
    return sp.csr_matrix((vals, (rows, col)), shape=(len(games), len(names))), names


def matchup_pairs(games, cross_role=False):
    """games x pairs: one antisymmetric term per pair of opposing champion-roles, as (columns, pair names).

    Lane (cross_role=False): the 5 same-role opponents per game (Renekton top vs Gnar top). Cross-role: the other
    20 opposing pairs (Renekton top vs Ashe bot), since a champion can lose lane and still match well into the
    enemy's other four. A pair's value is the first champion's (alphabetical) edge over the second, so the
    blue-minus-red contribution is +value if blue has the first, -value if red does. Mirrors are skipped.
    """
    rows, keys, signs = [], [], []
    for rb in ROLES:
        blue = games[f"blue_{rb}_champion"].to_numpy() + "|" + rb
        for rr in ROLES:
            if (rb == rr) == cross_role:
                continue
            red = games[f"red_{rr}_champion"].to_numpy() + "|" + rr
            ok = blue != red
            first = np.where(blue < red, blue, red)
            second = np.where(blue < red, red, blue)
            rows.append(np.where(ok)[0])
            keys.append((first + " vs " + second)[ok])
            signs.append(np.where(blue < red, 1.0, -1.0)[ok])
    rows, keys, signs = np.concatenate(rows), np.concatenate(keys), np.concatenate(signs)
    names, col = np.unique(keys, return_inverse=True)
    return sp.csr_matrix((signs, (rows, col)), shape=(len(games), len(names))), names


KEY_PAIRS = (("bot", "sup"), ("jng", "mid"), ("jng", "sup"))  # the pairings players and coaches care most about


def synergy_pairs(games, key=True):
    """games x pairs: one term per pair of champion-roles on the same team (Xayah bot + Rakan sup), as
    (columns, pair names). +1 if blue has the pair, -1 if red does, so the value is the pair's edge over the
    two champions' own strengths. key=True: the KEY_PAIRS role pairs; key=False: the other 7 of the 10.

    Pairs only, not 3-5 champion combinations: a median pair already has few pro games, and larger sets are
    rarer still. Static over all years, like the matchup pairs.
    """
    rows, keys, signs = [], [], []
    for i, r1 in enumerate(ROLES):
        for r2 in ROLES[i + 1:]:
            if ((r1, r2) in KEY_PAIRS) != key:
                continue
            for side, sign in (("blue", 1.0), ("red", -1.0)):
                rows.append(np.arange(len(games)))
                keys.append(games[f"{side}_{r1}_champion"].to_numpy() + "|" + r1 + " + "
                            + games[f"{side}_{r2}_champion"].to_numpy() + "|" + r2)
                signs.append(np.full(len(games), sign))
    rows, keys, signs = np.concatenate(rows), np.concatenate(keys), np.concatenate(signs)
    names, col = np.unique(keys, return_inverse=True)
    return sp.csr_matrix((signs, (rows, col)), shape=(len(games), len(names))), names


SOLOQ_GROUPS = ("master+", "diamond", "emerald", "platinum")


def soloq_strength(games, soloq, pseudo=100):
    """games x 4 (one column per SoloQ tier group): blue minus red summed SoloQ strength of the picked
    champion-roles, on the game's patch, from SoloQ games played before the game's day only.

    Strength = logit of the champion-role's SoloQ win rate on that patch, shrunk toward 50% with `pseudo` games
    (a champion's teammates and opponents are close to random in SoloQ, so its raw win rate measures it). The
    draft model gives each column its own learned weight, so how much SoloQ counts, and how much more high elo
    counts, comes from the pro games. Pro games usually lag a patch by a week or more, so by then its SoloQ data
    is plentiful. A pro game's day is its Oracle's Elixir date; SoloQ dates are UTC.
    """
    sides = [("blue", 1), ("red", 0)]
    parts = []
    for side, won in sides:
        for r in ROLES:
            parts.append(pd.DataFrame({"day": soloq.date.dt.floor("D").to_numpy(), "patch": soloq.patch.to_numpy(),
                                       "grp": soloq.grp.to_numpy(), "cr": soloq[f"{side}_{r}_champion"].to_numpy() + "|" + r,
                                       "win": soloq.blue_win.to_numpy() if won else 1 - soloq.blue_win.to_numpy()}))
    slots = pd.concat(parts)
    slots["key"] = slots.cr + "|" + slots.patch + "|" + slots.grp.astype(str)
    daily = slots.groupby(["key", "day"]).win.agg(["sum", "size"]).reset_index()
    daily[["k", "n"]] = daily.groupby("key")[["sum", "size"]].cumsum().to_numpy()
    daily = daily.sort_values("day")

    out = np.zeros((len(games), len(SOLOQ_GROUPS)))
    day = games.date.dt.floor("D").to_numpy()
    for side, sign in (("blue", 1.0), ("red", -1.0)):
        for r in ROLES:
            for g in range(len(SOLOQ_GROUPS)):
                q = pd.DataFrame({"row": np.arange(len(games)), "day": day,
                                  "key": games[f"{side}_{r}_champion"].fillna("").to_numpy() + "|" + r + "|"
                                  + games.patch.fillna("").to_numpy() + "|" + str(g)}).sort_values("day")
                m = pd.merge_asof(q, daily[["key", "day", "k", "n"]], on="day", by="key", allow_exact_matches=False)
                k, n = m.k.fillna(0).to_numpy(), m.n.fillna(0).to_numpy()
                out[m.row.to_numpy(), g] += sign * np.log((k + pseudo / 2) / (n - k + pseudo / 2))
    return out
