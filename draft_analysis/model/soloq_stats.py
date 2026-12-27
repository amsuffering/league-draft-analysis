"""Pair values learned from how SoloQ games were won, not only from who won: lanes, bot-sup duos, enemies in other lanes, other teammates.

Why: a pair's effect on the result is tiny next to the luck of one game. Gold, towers, deaths, the lane's lead at 10 minutes and so
on carry the same effect with less luck, and across thousands of pairs the games show how each stat's effect goes together with
the effect on winning. Read that way, a game says two to five times as much about a pair as its result does. The older tables
(soloq_pairs.py, soloq_themes.py) use results only. Gains on pro games: design_notes.md.

Steps, for the SoloQ games before a cut:
1. Every stat, blue minus red: 19 of the team, 16 of each lane. Take out what the champions do by themselves, per role, lasting and
   drifting from patch to patch, so that a pair gets no credit for two strong champions, or for two champions that farm a lot.
2. Per kind of pair, add up what's left. From that: `noise`, how the stats of one game scatter together, and `truth`, how the real
   effects of the pairs do (products of two different games with the same pair: luck cancels out, the pair's effect doesn't).
   Take each kind's best guess out of the games before the next kind, twice around.
3. All pairs in one model. A lane is a general "a against b", which also counts in other lanes, plus something of its own; a bot-sup
   duo the same with "a next to b". Champions that do well and badly against the same others share part of their pairs (`alike`).
   Only at the very end is the effect on winning read off.

Tables have the kinds and signs of the two older ones: a role or "duo" (the whole value), "against" and "beside", with
value in logits, games, and sd (the uncertainty before sharing). So strength_table, scorer and the exact solver use them as they are.

As-of: a month uses SoloQ games that began at least 3 hours before its first day, so none was still running.

The final stats come from the raw matches, which stay on the server: draft_hunt/server/extract.py writes one row per game without
player ids, and `build` turns those files into the stats used here (data/soloq_stats/).

Usage:
    python -m draft_analysis.model.soloq_stats build <folder with the extracted .npz files>
    python -m draft_analysis.model.soloq_stats       # fit the missing monthly tables (up to 1 min per month on a GPU, about 5 without)
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch

from draft_analysis.data.ingest import ROLES
from draft_analysis.model.soloq_pairs import CHAMPS, FIRST_MONTH, SOLOQ
from draft_analysis.model.soloq_themes import ENEMIES, MATES, theme_values
from draft_analysis.paths import DATA_DIR, PROCESSED_DIR

STATS_DIR = DATA_DIR / "soloq_stats"
TEAM = ["win", "gold", "xp", "kills", "assists", "towers", "inhibitors", "dragons", "barons", "herald", "grubs", "damage", "buildings", "cs", "vision", "dead", "win_speed", "soaked", "cc"]
LANE = ["gold", "xp", "level", "kills", "deaths", "damage", "cs10", "lane_lead", "early_lead", "max_cs_lead", "max_level_lead", "solo_kills", "early_takedowns", "plates", "buildings", "cs"]
T = len(TEAM) + len(LANE)
KINDS = ("lane", "duo", "against", "beside")
SLOTS = {"lane": [(r, 5 + r) for r in range(5)], "duo": [(3, 4), (8, 9)], "against": [(i, 5 + j) for i, j in ENEMIES],
         "beside": [*MATES, *[(5 + i, 5 + j) for i, j in MATES]]}  # the two champions of every pair in a game, as columns of CHAMPS
# Chosen on SoloQ games of July to September 2025, checked on October to December (draft_hunt/log.md rows 36, 40, 50). All flat near these values.
SHARE = {"enemy": (0.8, 0.67, 0.8, 0.8), "mate": (0.9, 0.2, 0.5, 0.6)}  # shared by similar champions: of the general part, of the special part; size of both parts
OWN_WAY = 100.0  # how strongly "every champion is its own" holds back `alike`, in champions' worth of evidence
WEAKEST = 0.01  # directions of `truth` weaker than this share of the strongest are lifted to it: dropping them made the tables jump from fit to fit
CAP = 300.0  # a pair's say in `truth` stops growing at 4 x this many games
CHUNK = 200_000
DEV = "cuda" if torch.cuda.is_available() else "cpu"
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # needed for repeatable GPU runs, see fit_tables


def traits(x, objectives, seconds, blue_win):
    """(games x TEAM, games x 5 x LANE) from the extracted stats: x[name] is games x 10 (blue top..sup, red top..sup). Sums and counts
    are differences or log ratios, so both teams count alike."""
    minutes, win = np.maximum(seconds, 300) / 60, blue_win * 2.0 - 1
    blue, red = (lambda v: v[:, :5].sum(1)), (lambda v: v[:, 5:].sum(1))
    diff, ratio = (lambda v: blue(v) - red(v)), (lambda v, e=1.0: np.log((blue(v) + e) / (red(v) + e)))
    lane, lane_ratio = (lambda v: v[:, :5] - v[:, 5:]), (lambda v, e: np.log((v[:, :5] + e) / (v[:, 5:] + e)))
    objective = lambda k, most=99: np.minimum(objectives[:, k], most).astype(float) - np.minimum(objectives[:, 6 + k], most)
    damage = sum(x[f"{k}DamageDealtToChampions"] for k in ("physical", "magic", "true"))
    soaked = sum(x[f"{k}DamageTaken"] for k in ("physical", "magic", "true")) + 2 * x["damageSelfMitigated"]
    cs, cs10 = x["totalMinionsKilled"] + x["neutralMinionsKilled"], x["laneMinionsFirst10Minutes"] + x["jungleCsBefore10Minutes"]
    team = [win, ratio(x["goldEarned"]), ratio(x["champExperience"]), diff(x["kills"]) / minutes, diff(x["assists"]) / minutes, objective(4), objective(5, 3),
            objective(1), objective(0), objective(3), objective(2), ratio(damage, 100), ratio(x["damageDealtToBuildings"], 500), ratio(cs, 10),
            ratio(x["visionScore"], 5), ratio(x["totalTimeSpentDead"], 30), win * 30 / minutes, ratio(soaked, 100), ratio(x["timeCCingOthers"], 10)]
    own = [lane_ratio(x["goldEarned"], 500), lane_ratio(x["champExperience"], 500), lane(x["champLevel"]), lane(x["kills"]) / minutes[:, None],
           lane(x["deaths"]) / minutes[:, None], lane_ratio(damage, 500), lane(cs10), lane(x["laningPhaseGoldExpAdvantage"]), lane(x["earlyLaningPhaseGoldExpAdvantage"]),
           lane(np.minimum(x["maxCsAdvantageOnLaneOpponent"], 100)), lane(x["maxLevelLeadLaneOpponent"]), lane(np.minimum(x["soloKills"], 5)),
           lane(x["takedownsFirstXMinutes"]), lane(x["turretPlatesTaken"]), lane_ratio(x["damageDealtToBuildings"], 500), lane_ratio(cs, 10)]
    return np.stack(team, 1).astype(np.float32), np.stack(own, 2).astype(np.float32)


def stats_path(name):
    return STATS_DIR / f"{name}_n{pq.ParquetFile(SOLOQ).metadata.num_rows}.npy"


def build(folder):
    """Stats of every game of SOLOQ, in its order, from the server's extracted files. nan: no stats for that game."""
    row = pd.Series(np.arange(pq.ParquetFile(SOLOQ).metadata.num_rows), index=pd.read_parquet(SOLOQ, columns=["match_id"]).match_id)
    STATS_DIR.mkdir(parents=True, exist_ok=True)
    team = np.lib.format.open_memmap(stats_path("team"), "w+", np.float32, (len(row), len(TEAM)))
    lane = np.lib.format.open_memmap(stats_path("lane"), "w+", np.float32, (len(row), 5, len(LANE)))
    team[:], lane[:] = np.nan, np.nan
    for path in sorted(Path(folder).glob("*.npz")):
        z = np.load(path)
        r = row.reindex([f"{path.name.split('_')[0]}_{i}" for i in z["id"]]).to_numpy()
        ok = np.isfinite(r)
        x = dict(zip(map(str, z["names"]), np.moveaxis(z["x"][ok].astype(np.float32), 2, 0)))
        team[r[ok].astype(int)], lane[r[ok].astype(int)] = traits(x, z["obj"][ok], z["meta"][ok, 0], z["meta"][ok, 1])
    print(f"{np.isfinite(team[:, 0]).mean():.1%} of {len(row):,} SoloQ games have final stats")


class Champions:
    """What champions do to many stats at once: lasting values and values that drift over patches (Ornstein-Uhlenbeck), a normal
    prior each, noise 1. blocks: (columns of the champions, by role?, lasting sd, drifting sd or 0)."""

    def __init__(self, ids, patch, blocks, C):
        P = int(patch.max()) + 1
        gap = (torch.arange(P)[:, None] - torch.arange(P)[None]).abs().double()
        self.chol = torch.linalg.cholesky(torch.exp(-gap / 6) + 1e-6 * torch.eye(P)).float().to(DEV)
        self.blocks = []
        for cols, by_role, lasting, drifting in blocks:
            row = ids[:, cols] * 5 + torch.tensor([c % 5 for c in cols], device=DEV) if by_role else ids[:, cols]
            sign = [1.0 if c < 5 else -1.0 for c in cols]
            self.blocks.append((row, sign, C * 5 if by_role else C, 1, lasting))
            if drifting:
                self.blocks.append((row * P + patch[:, None], sign, C * 5 if by_role else C, P, drifting))

    def forward(self, v):
        out = v[0][None].expand(len(self.blocks[0][0]), -1).clone()  # the average
        for (index, sign, _, P, sd), u in zip(self.blocks, v[1:]):
            value = (sd * u if P == 1 else sd * torch.einsum("pq,rqt->rpt", self.chol, u)).flatten(0, 1)
            for k, s in enumerate(sign):
                out += s * value[index[:, k]]
        return out

    def backward(self, r):
        out = [r.sum(0)]
        for index, sign, rows, P, sd in self.blocks:
            u = torch.zeros(rows * P, r.shape[1], device=DEV)
            for k, s in enumerate(sign):
                u.index_add_(0, index[:, k], s * r)
            u = u.view(rows, P, -1)
            out.append(sd * u if P == 1 else sd * torch.einsum("pq,rpt->rqt", self.chol, u))
        return out

    def leftovers(self, y, steps=40):
        """y minus the champions' part, by conjugate gradient with a step size per stat."""
        dot = lambda a, b: sum((p * q).flatten(0, -2).sum(0) if p.dim() > 1 else p * q for p, q in zip(a, b))
        r = self.backward(y)
        v, d, rr = [torch.zeros_like(x) for x in r], [x.clone() for x in r], dot(r, r)
        first = rr
        for _ in range(steps):
            Hd = [h + x for h, x in zip(self.backward(self.forward(d)), d)]
            a = rr / dot(d, Hd)
            v, r = [x + a * p for x, p in zip(v, d)], [x - a * h for x, h in zip(r, Hd)]
            rr, old = dot(r, r), rr
            if (rr < 1e-4 * first).all():
                break
            d = [x + rr / old * p for x, p in zip(r, d)]
        return y - self.forward(v)


class Leftovers:
    """The games' stats without what is explained so far, and their sums per pair."""

    def __init__(self, ids, patch, team, lane, C):
        """Stats in sds of a game, nothing beyond 6."""
        self.C, ids, patch = C, torch.as_tensor(ids, device=DEV).long(), torch.as_tensor(patch, device=DEV).long()
        scaled = lambda x: torch.as_tensor(np.clip((x - x.mean(0)) / (x.std(0) + 1e-6), -6, 6), device=DEV, dtype=torch.float32)
        everyone = (list(range(10)), True)
        self.team = Champions(ids, patch, [(*everyone, 0.3, 0.06)], C).leftovers(scaled(team))
        self.lane = torch.stack([Champions(ids, patch, [([r, 5 + r], False, 0.5, 0.1), (*everyone, 0.1, 0)], C).leftovers(scaled(lane[:, r])) for r in range(5)], 1)
        self.pairs = {kind: self.index(ids, kind) for kind in KINDS}

    def index(self, ids, kind):
        """(pair, sign) per game and slot. Each pair is stored one way round, a before b, but for the duo: (bot, support)."""
        a, b = (ids[:, [s[k] for s in SLOTS[kind]]] for k in (0, 1))
        enemies, half = kind in ("lane", "against"), len(SLOTS[kind]) // 2
        sign = torch.sign(b - a).float() if enemies else torch.tensor([1.0] * half + [-1.0] * half, device=DEV).expand(len(a), -1)
        lo, hi = (a, b) if kind == "duo" else (torch.minimum(a, b), torch.maximum(a, b))
        own_table = torch.arange(5, device=DEV) * self.C ** 2 if kind == "lane" else 0
        return (own_table + lo * self.C + hi).int(), sign

    def slots(self, kind):
        """The pairs of a kind, slot by slot and chunk by chunk: (pair, games x T leftovers seen by the pair's a, sign, games, slot)."""
        index, sign = self.pairs[kind]
        for q in torch.arange(len(self.team), device=DEV).split(CHUNK):
            for m, (i, j) in enumerate(SLOTS[kind]):
                lane = self.lane[q, i % 5] if kind == "lane" else self.lane[q, i % 5] + self.lane[q, j % 5]
                yield index[q, m], torch.cat([self.team[q], lane], 1) * sign[q, m][:, None], sign[q, m], q, m

    def sums(self, kind):
        size = (5 if kind == "lane" else 1) * self.C ** 2
        n, total = torch.zeros(size, device=DEV), torch.zeros(size, T, device=DEV)
        for pair, x, sign, _, _ in self.slots(kind):
            n.index_add_(0, pair, sign.abs())
            total.index_add_(0, pair, x)
        return n, total

    def spread(self, kind, n, total):
        """(truth, noise), T x T: how the pairs' real effects on the stats go together, and one game's leftovers."""
        weight = torch.where(n > 10, (n / 4).clamp(max=CAP), 0.0)
        per = weight / (n * (n - 1)).clamp(min=1)
        same, noise, slots = 0, 0, 0
        for pair, x, sign, _, _ in self.slots(kind):
            same = same + (x * per[pair][:, None]).T @ x  # a game with itself: luck, so it doesn't count
            noise, slots = noise + x.T @ x, slots + sign.abs().sum()
        truth = ((total * per[:, None]).T @ total - same) / weight.sum()
        noise = (noise / slots).double()
        return ((truth + truth.T) / 2).double(), noise + 1e-3 * noise.diag().mean() * torch.eye(T, device=DEV)

    def explain(self, kind, effect):
        """Take `effect` (pairs x T) out of the games."""
        for pair, _, sign, q, m in self.slots(kind):
            e = effect[pair] * sign[:, None]
            self.team[q] -= e[:, :len(TEAM)]
            if kind == "lane":
                self.lane[q, m] -= e[:, len(TEAM):]


def positive(M):
    """M's factor F (F F' = M) with every direction at least WEAKEST of the strongest."""
    value, V = torch.linalg.eigh((M + M.T) / 2)
    return V * value.clamp(min=WEAKEST * float(value.max())).sqrt()


def best_guess(truth, noise, n, total):
    """Every pair's effect on every stat, each pair on its own, and the share of the win effect's variance that is known."""
    L = torch.linalg.cholesky(noise)
    inv = torch.linalg.inv(L)
    F = positive(inv @ truth @ inv.T)  # effects in units of the noise
    size, V = torch.linalg.eigh(F @ F.T)
    to, back = (V.T @ inv).float(), (L @ V).float()
    keep = size.float() / (1 + n[:, None] * size.float())
    return (total @ to.T) * keep @ back.T, 1 - keep @ back[0] ** 2 / (size.float() @ back[0] ** 2)


def alike(estimate, precision, variance, rounds=30):
    """Which champions do well and badly against (or next to) the same others: every row of the pair table is a draw from a normal
    with covariance K over the other champion. EM, from one estimate per pair and its precision. Returns K's Cholesky factor, average variance 1."""
    C, one = len(estimate), torch.eye(len(estimate), device=DEV, dtype=torch.float64)
    seen, K, root = (precision > 0).sum(1) > 5, variance * one, precision.sqrt()
    for _ in range(rounds):
        A = root[:, :, None] * K * root[:, None, :] + one
        L = torch.linalg.cholesky(A)
        half = torch.linalg.solve_triangular(L, root[:, :, None] * K, upper=False)
        mean = torch.einsum("cji,cj->ci", half, torch.linalg.solve_triangular(L, (root * estimate)[:, :, None], upper=False)[:, :, 0])
        K = (torch.einsum("ci,cj->ij", mean[seen], mean[seen]) + (K - half.mT @ half)[seen].sum(0) + OWN_WAY * variance * one) / (seen.sum() + OWN_WAY)
        K = K * variance / K.diagonal().mean()
    K = K / K.diagonal().mean()
    return torch.linalg.cholesky(K + 1e-6 * one)


class Together:
    """One side's two kinds in one Gaussian model: special kind (lane, duo) = general kind (against, beside) + its own part. Effects
    are tables, champions x champions x T in units of the noise."""

    def __init__(self, special, general, K, enemies, share):
        self.sign, self.K, self.kinds = (-1.0 if enemies else 1.0), K, (special, general)
        self.general_share, self.special_share, general_size, special_size = share
        self.G = positive(general["truth"]) * general_size ** 0.5
        F = positive(general["truth"])
        self.S = positive(special["truth"] - F @ F.T) * special_size ** 0.5

    def table(self, v, shared, F, mirror):
        x = shared ** 0.5 * torch.einsum("ij,...jkt,lk->...ilt", self.K, v[0], self.K) + (1 - shared) ** 0.5 * v[1]
        return ((x + self.sign * x.transpose(-2, -3)) / 2 ** 0.5 if mirror else x) @ F.T

    def table_back(self, r, shared, F, mirror):
        x = r @ F
        x = (x + self.sign * x.transpose(-2, -3)) / 2 ** 0.5 if mirror else x
        return torch.stack([shared ** 0.5 * torch.einsum("ji,...jkt,kl->...ilt", self.K, x, self.K), (1 - shared) ** 0.5 * x])

    def forward(self, v):
        general = self.table(v[0], self.general_share, self.G, True)
        return general[None] + self.table(v[1], self.special_share, self.S, self.sign < 0), general[None]  # a duo is (bot, support): no mirror

    def backward(self, special, general):
        return [self.table_back(special.sum(0) + general[0], self.general_share, self.G, True), self.table_back(special, self.special_share, self.S, self.sign < 0)]

    def win_values(self, steps=60):
        n = [k["n"][..., None] for k in self.kinds]
        dot = lambda a, b: float(sum((p * q).sum() for p, q in zip(a, b)))
        r = self.backward(*[k["total"] for k in self.kinds])
        v, d, rr = [torch.zeros_like(x) for x in r], [x.clone() for x in r], dot(r, r)
        first = rr
        for _ in range(steps):
            Hd = [h + x for h, x in zip(self.backward(*[c * e for c, e in zip(n, self.forward(d))]), d)]
            a = rr / dot(d, Hd)
            v, r = [x + a * p for x, p in zip(v, d)], [x - a * h for x, h in zip(r, Hd)]
            rr, old = dot(r, r), rr
            if rr < 1e-3 * first:
                break
            d = [x + rr / old * p for x, p in zip(r, d)]
        return [2 * e @ k["win"] for e, k in zip(self.forward(v), self.kinds)]  # 2: from sds of a result to logits, near 50%


def together(sums, guesses, C):
    """{kind: tables of win values} from every kind's (n, total, truth, noise) and best_guess."""
    side = {}
    for kind, (n, total, truth, noise) in sums.items():
        L = torch.linalg.cholesky(noise)
        inv, shape = torch.linalg.inv(L), (5 if kind == "lane" else 1, C, C)
        side[kind] = {"n": n.double().view(shape), "total": (total.double() @ inv.T).view(*shape, T), "truth": inv @ truth @ inv.T, "win": L[0]}
    out = {}
    for special, general, share in (("lane", "against", SHARE["enemy"]), ("duo", "beside", SHARE["mate"])):
        enemies, estimate, precision = special == "lane", 0, 0
        for kind in (special, general):  # one estimate per pair from both kinds, for `alike`
            effect, known = guesses[kind]
            win, known = 2 * effect[:, 0].double(), known.double().clamp(1e-6, 1 - 1e-6)
            variance = (win ** 2).sum() / known.sum()
            w = known / (1 - known) / variance * (sums[kind][0] > 0)
            w, wx = (x.view(-1, C, C).sum(0) for x in (w, w * win / known))
            estimate, precision = estimate + wx + (-wx.T if enemies else wx.T), precision + w + w.T
        estimate = estimate / precision.clamp(min=1e-9)
        precision.fill_diagonal_(0)
        trust = (precision > 0) * precision.clamp(max=1 / 0.02 ** 2)
        variance = max(float(((estimate ** 2 - 1 / precision.clamp(min=1e-9)) * trust).sum() / trust.sum()), 1e-5)
        K = alike(estimate, precision, variance)
        out[special], out[general] = Together(side[special], side[general], K, enemies, share).win_values()
    return out


def pair_tables(ids, patch, team, lane, names, sweeps=2):
    """One row per pair seen in these games: kind, a, b, value, games, sd."""
    C = len(names)
    left, sums, guesses = Leftovers(ids, patch, team, lane, C), {}, {}
    for _ in range(sweeps):
        for kind in KINDS:
            n, total = left.sums(kind)
            if kind not in sums:
                truth, noise = left.spread(kind, n, total)
                before = 0
            else:
                truth, noise, before = *sums[kind][2:], guesses[kind][0]
                back = before * n[:, None]  # what the last round took out
                back[:, len(TEAM):] *= kind == "lane"
                total = total + back
            guesses[kind] = best_guess(truth, noise, n, total)
            left.explain(kind, guesses[kind][0] - before)
            sums[kind] = n, total, truth, noise
    values, out, names = together(sums, guesses, C), [], np.array(names)
    for kind in KINDS:
        n, (effect, known), value = sums[kind][0], guesses[kind], values[kind].flatten()
        pair = torch.nonzero(n > 0)[:, 0]
        prior = (2 * effect[:, 0]).pow(2).sum() / known.sum()
        q = pair.cpu().numpy()
        out.append(pd.DataFrame({"kind": np.array(ROLES)[q // C ** 2] if kind == "lane" else kind, "a": names[q // C % C], "b": names[q % C],
                                 "value": value[pair].cpu().numpy(), "games": n[pair].long().cpu().numpy(), "sd": (prior * (1 - known[pair])).sqrt().cpu().numpy()}))
    return pd.concat(out, ignore_index=True)


def tables_path(cut):
    return STATS_DIR / f"pairs_n{pq.ParquetFile(SOLOQ).metadata.num_rows}" / f"{cut or 'all'}.parquet"


def fit_tables(cuts):
    """Fit and save the tables for these cuts (None = all SoloQ games)."""
    if not cuts:
        return
    games = pd.read_parquet(SOLOQ, columns=["date", "patch"] + CHAMPS)
    names = np.array(sorted(set(games[CHAMPS].to_numpy().ravel())))
    ids = np.stack([np.searchsorted(names, games[c].to_numpy().astype(str)) for c in CHAMPS], 1)
    patches = sorted(games.patch.unique(), key=lambda p: tuple(map(int, p.split("."))))
    patch, date = games.patch.map({p: i for i, p in enumerate(patches)}).to_numpy(), games.date.to_numpy()
    team, lane = (np.load(stats_path(k), mmap_mode="r") for k in ("team", "lane"))
    tables_path(None).parent.mkdir(parents=True, exist_ok=True)
    torch.use_deterministic_algorithms(True)  # a GPU adds up in any order otherwise, and the same games gave values up to 0.02 apart
    for cut in cuts:
        n = len(games) if cut is None else int(np.searchsorted(date, np.datetime64(cut) - np.timedelta64(3, "h")))
        ok = np.isfinite(team[:n, 0])
        pair_tables(ids[:n][ok], patch[:n][ok], np.asarray(team[:n][ok]), np.asarray(lane[:n][ok]), names).to_parquet(tables_path(cut))


def load_tables(cut=None):
    """Tables from SoloQ games before `cut` (None = all). Empty before the first SoloQ month."""
    if cut and cut < FIRST_MONTH:
        return pd.DataFrame({"kind": [], "a": [], "b": [], "value": [], "games": [], "sd": []}).astype({"kind": str, "a": str, "b": str})
    if not tables_path(cut).exists():
        fit_tables([cut])
    return pd.read_parquet(tables_path(cut))


def stat_pairs(games):
    """Per pro game, blue minus red: the value of all its pairs, from the SoloQ games before its month. 0 before 2025."""
    month = games.date.dt.strftime("%Y-%m-01")
    cuts = sorted(set(month[month >= FIRST_MONTH]))
    fit_tables([c for c in cuts if not tables_path(c).exists()])
    out = np.zeros(len(games))
    for cut in cuts:
        m = (month == cut).to_numpy()
        out[m] = theme_values(games[m], pd.read_parquet(tables_path(cut)))
    return out


def main():
    if sys.argv[1:2] == ["build"]:
        return build(sys.argv[2])
    games = pd.read_parquet(PROCESSED_DIR / "games.parquet", columns=["date"])
    months = sorted(set(games.date.dt.strftime("%Y-%m-01")[games.date >= FIRST_MONTH]))
    fit_tables([c for c in [*months, None] if not tables_path(c).exists()])
    t = load_tables()
    for kind, g in t[t.games >= 3000].groupby("kind"):
        print(f"\n{kind}: strongest pairs with 3,000+ games (logits, 0.04 ~ 1 win% point)")
        print(g.reindex(g.value.abs().sort_values(ascending=False).index).head(8).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
