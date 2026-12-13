"""Turn crawled SoloQ matches (data/raw/soloq/*.sqlite) into one row per game, shaped like games.parquet.

Columns: match_id, platform, date (game start, UTC), patch ("16.23", minor zero-padded like Oracle's Elixir's),
duration_s, blue_win, grp (tier group of the seed whose match list had it: 0 master+, 1 diamond, 2 emerald,
3 platinum), elo_n (how many of the 10 players are in the seed lists) and elo (their mean tier score, Platinum IV
0 LP = 0, 100 per division, Master 0 LP = 1200 plus LP: a snapshot from crawl time, not the rank at game time),
{blue,red}_ban1..5 (in ban order, empty = no ban) and {blue,red}_{top,jng,mid,bot,sup}_champion.
Champion names come from Data Dragon (Riot's static data), whose display names match Oracle's Elixir's exactly.

Dropped, and counted: remakes (early surrender or under 5 minutes), games where a team doesn't have exactly one
player per position (Riot's teamPosition), queues other than ranked solo. SoloQ has no pick order (bans are
simultaneous, and champion select order isn't recorded), so there are no pick columns. Player ids never leave the
raw data: the API application promised champion-level aggregates only.

Incremental: parsed games are cached per platform in data/processed/soloq/, so a rerun only parses new matches.

Usage:
    python -m draft_analysis.data.soloq_ingest
"""
import json
import sqlite3
import zlib
from multiprocessing import get_context

import numpy as np
import pandas as pd
import requests

from draft_analysis.data.ingest import ROLES
from draft_analysis.paths import PROCESSED_DIR
from draft_analysis.data.soloq import REGION, SOLOQ_DIR

CACHE_DIR = PROCESSED_DIR / "soloq"
DDRAGON = SOLOQ_DIR / "ddragon_champions.json"
POSITIONS = dict(zip(["TOP", "JUNGLE", "MIDDLE", "BOTTOM", "UTILITY"], ROLES))
TIER_BASE = {"PLATINUM": 0, "EMERALD": 400, "DIAMOND": 800, "MASTER": 1200, "GRANDMASTER": 1200, "CHALLENGER": 1200}
DIVISION = {"IV": 0, "III": 100, "II": 200, "I": 300}


def champion_names(ids):
    """championId -> display name, from the latest Data Dragon (refetched when a new champion shows up)."""
    names = {int(k): v for k, v in json.loads(DDRAGON.read_text()).items()} if DDRAGON.exists() else {}
    if set(ids) - set(names) - {-1}:
        version = requests.get("https://ddragon.leagueoflegends.com/api/versions.json", timeout=30).json()[0]
        data = requests.get(f"https://ddragon.leagueoflegends.com/cdn/{version}/data/en_US/champion.json", timeout=30).json()["data"]
        names = {int(c["key"]): c["name"] for c in data.values()}
        DDRAGON.write_text(json.dumps(names))
    return names


def elo_scores(db):
    """puuid -> tier score at crawl time, for the seed players."""
    score = {}
    for puuid, tier, division, lp in db.execute("SELECT puuid, tier, division, lp FROM players"):
        apex = TIER_BASE[tier] >= 1200
        score[puuid] = TIER_BASE[tier] + (lp if apex else DIVISION.get(division, 0) + min(lp, 100))
    return score


_SCORES = {}


def parse(item):
    """One raw match -> (row dict, None) or (None, reason it was dropped)."""
    try:
        return _parse(*item)
    except (KeyError, TypeError, ValueError, StopIteration) as e:
        return None, f"parse error {type(e).__name__}"


def _parse(mid, grp, blob):
    info = json.loads(zlib.decompress(blob))["info"]
    if info.get("queueId") != 420:
        return None, "other queue"
    ps = info["participants"]
    if info["gameDuration"] < 300 or any(p.get("gameEndedInEarlySurrender") for p in ps):
        return None, "remake"
    row = {"match_id": f"{info['platformId']}_{mid}", "platform": info["platformId"],
           "start_ms": info.get("gameStartTimestamp") or info["gameCreation"], "version": info["gameVersion"],
           "duration_s": info["gameDuration"], "grp": grp}
    for team, side in ((100, "blue"), (200, "red")):
        players = [p for p in ps if p["teamId"] == team]
        pos = [POSITIONS.get(p.get("teamPosition")) for p in players]
        if sorted(filter(None, pos)) != sorted(ROLES):
            return None, "incomplete positions"
        for p, r in zip(players, pos):
            row[f"{side}_{r}_champion_id"] = p["championId"]
        bans = sorted(next(t for t in info["teams"] if t["teamId"] == team)["bans"], key=lambda b: b["pickTurn"])
        for i in range(5):
            row[f"{side}_ban{i + 1}_id"] = bans[i]["championId"] if i < len(bans) else -1
    blue_win = [p["win"] for p in ps if p["teamId"] == 100]
    if len(set(blue_win)) != 1:
        return None, "inconsistent result"
    row["blue_win"] = int(blue_win[0])
    known = [_SCORES[p["puuid"]] for p in ps if p.get("puuid") in _SCORES]
    row["elo_n"], row["elo"] = len(known), float(np.mean(known)) if known else np.nan
    return row, None


def ingest_platform(platform, procs=8, chunk=20000):
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    done = set()
    for f in CACHE_DIR.glob(f"{platform}_*.parquet"):
        done |= set(pd.read_parquet(f, columns=["id"]).id)
    db = sqlite3.connect(f"file:{SOLOQ_DIR / f'{platform}.sqlite'}?mode=ro", uri=True, timeout=60)
    _SCORES.clear()
    _SCORES.update(elo_scores(db))
    ids = [i for (i,) in db.execute("SELECT id FROM raw") if i not in done]
    dropped = {}
    n_files = len(list(CACHE_DIR.glob(f"{platform}_*.parquet")))
    with get_context("fork").Pool(procs) as pool:
        for a in range(0, len(ids), chunk):
            part = ids[a:a + chunk]
            items = db.execute(f"""SELECT r.id, m.grp, r.json FROM raw r JOIN matches m USING (id)
                                   WHERE r.id IN ({','.join('?' * len(part))})""", part).fetchall()
            rows, kept = [], []
            for (mid, _, _), (row, why) in zip(items, pool.map(parse, items, chunksize=200)):
                if row is None:
                    dropped[why] = dropped.get(why, 0) + 1
                    row = {"match_id": f"{platform}_{mid}", "dropped": why}
                rows.append(row | {"id": mid})
            pd.DataFrame(rows).to_parquet(CACHE_DIR / f"{platform}_{n_files:04d}.parquet")
            n_files += 1
    print(f"{platform}: parsed {len(ids)} new matches, dropped {dropped}")


def build():
    for platform in REGION:
        if (SOLOQ_DIR / f"{platform}.sqlite").exists():
            ingest_platform(platform)
    # Memory: the server has 4 GB shared with the crawler, and 64-bit copies of every column OOM-killed the
    # ingest at ~1.3M games. So each file is filtered and downcast as it's read (copied, or the untouched float
    # column keeps the file's whole float block alive), and the table is sorted before the output is built.
    parts, reasons = [], pd.Series(dtype=int)
    small = {"grp": "int8", "elo_n": "int8", "blue_win": "int8", "duration_s": "int32"}
    for f in sorted(CACHE_DIR.glob("*.parquet")):
        p = pd.read_parquet(f).drop(columns="id")
        if "dropped" in p:
            reasons = reasons.add(p["dropped"].value_counts(), fill_value=0)
            p = p[p["dropped"].isna()].drop(columns="dropped")
        parts.append(p.astype({c: "int16" for c in p if c.endswith("_id") and c != "match_id"} | small).copy())
    if not parts:
        raise SystemExit("no SoloQ matches yet")
    raw = pd.concat(parts, ignore_index=True)
    del parts
    reasons = reasons.astype(int)
    raw = raw.sort_values("start_ms", ignore_index=True)
    id_cols = [c for c in raw if c.endswith(("_champion_id", "_ban1_id", "_ban2_id", "_ban3_id", "_ban4_id", "_ban5_id"))]
    names = champion_names(pd.unique(raw[id_cols].to_numpy().ravel()).astype(int))
    g = pd.DataFrame({"match_id": raw.match_id, "platform": raw.platform,
                      "date": pd.to_datetime(raw.start_ms, unit="ms", utc=True).dt.tz_localize(None)})
    major_minor = {v: v.split(".")[:2] for v in raw.version.unique()}  # a few hundred versions, not a list per game
    g["patch"] = raw.version.map({v: f"{a}.{b.zfill(2)}" for v, (a, b) in major_minor.items()})
    g["duration_s"] = raw.duration_s.astype(int)
    g["blue_win"] = raw.blue_win.astype(int)
    for c in ("grp", "elo_n"):
        g[c] = raw[c].astype(int)
    g["elo"] = raw.elo
    for s in ("blue", "red"):
        for i in range(1, 6):
            g[f"{s}_ban{i}"] = raw[f"{s}_ban{i}_id"].astype(int).map(names)
        for r in ROLES:
            g[f"{s}_{r}_champion"] = raw[f"{s}_{r}_champion_id"].astype(int).map(names)
    del raw
    g.to_parquet(PROCESSED_DIR / "soloq_games.parquet")
    print(f"\n{len(g)} games -> {PROCESSED_DIR / 'soloq_games.parquet'}; dropped overall: {reasons.to_dict()}")
    unknown = g.filter(like="_champion").isna().sum().sum()
    print(f"unknown champion ids: {unknown}; blue win rate {g.blue_win.mean():.3f}; "
          f"median duration {g.duration_s.median() / 60:.1f} min")
    print("\ngames per patch and tier group (" + ", ".join(["master+", "diamond", "emerald", "platinum"]) + "):")
    print(g.pivot_table(index="patch", columns="grp", values="blue_win", aggfunc="size", fill_value=0)
          .sort_index(key=lambda s: s.map(lambda p: tuple(map(int, p.split("."))))).to_string())


if __name__ == "__main__":
    build()
