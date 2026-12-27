"""Runs on league-crawler: final stats of every raw SoloQ match, one row per game, players in role order, no player ids or names.

Read only, one process, short batches by key, resumable (one .npz per PART games). Stops itself between 05:40 UTC and the end of the
daily ingest, when the write log of a database grows past WAL_MAX, and when more than OUT_MAX of output waits to be fetched: /tmp is a
RAM disk there. Finished parts are moved away with rsync --remove-source-files, so progress is kept in <platform>_<last id>.at.
Usage: extract.py <platform> <first id> <last id>   -> /tmp/draft_hunt/out/<platform>_<first id of the part>.npz
"""
import datetime
import json
import os
import sqlite3
import sys
import time
import zlib

import numpy as np

OUT = "/tmp/draft_hunt/out"
RAW = "/opt/league/data/raw/soloq"
BATCH, PART, WAL_MAX, OUT_MAX = 100, 10000, 400e6, 250e6
POS = {"TOP": 0, "JUNGLE": 1, "MIDDLE": 2, "BOTTOM": 3, "UTILITY": 4}
# (name, scale): stored as uint16 after dividing by scale, clipped
STATS = [("championId", 1), ("goldEarned", 1), ("champExperience", 1), ("champLevel", 1), ("kills", 1), ("deaths", 1), ("assists", 1),
         ("totalMinionsKilled", 1), ("neutralMinionsKilled", 1), ("physicalDamageDealtToChampions", 4), ("magicDamageDealtToChampions", 4),
         ("trueDamageDealtToChampions", 4), ("physicalDamageTaken", 4), ("magicDamageTaken", 4), ("trueDamageTaken", 4), ("damageSelfMitigated", 8),
         ("damageDealtToBuildings", 2), ("damageDealtToObjectives", 8), ("totalHeal", 4), ("totalHealsOnTeammates", 2),
         ("totalDamageShieldedOnTeammates", 2), ("timeCCingOthers", 1), ("totalTimeCCDealt", 1), ("totalTimeSpentDead", 1), ("visionScore", 1),
         ("wardsPlaced", 1), ("wardsKilled", 1), ("turretTakedowns", 1), ("summoner1Id", 1), ("summoner2Id", 1),
         ("item0", 1), ("item1", 1), ("item2", 1), ("item3", 1), ("item4", 1), ("item5", 1)]
CHALLENGES = [("soloKills", 1), ("laneMinionsFirst10Minutes", 1), ("laningPhaseGoldExpAdvantage", 1), ("earlyLaningPhaseGoldExpAdvantage", 1),
              ("maxCsAdvantageOnLaneOpponent", 1), ("maxLevelLeadLaneOpponent", 1), ("enemyChampionImmobilizations", 1),
              ("takedownsFirstXMinutes", 1), ("jungleCsBefore10Minutes", 1), ("enemyJungleMonsterKills", 1), ("skillshotsHit", 1),
              ("killsUnderOwnTurret", 1), ("saveAllyFromDeath", 1), ("effectiveHealAndShielding", 2), ("turretPlatesTaken", 1), ("pickKillWithAlly", 1)]
NAMES = [k for k, _ in STATS] + [k for k, _ in CHALLENGES] + ["keystone", "style1", "style2", "afk"]
OBJ = ["baron", "dragon", "horde", "riftHerald", "tower", "inhibitor"]


def row(blob):
    info = json.loads(zlib.decompress(blob))["info"]
    if info.get("queueId") != 420 or info["gameDuration"] < 300 or len(info["participants"]) != 10:
        return None
    x = np.zeros((10, len(NAMES)))
    seen = set()
    win = None
    for p in info["participants"]:
        if p.get("gameEndedInEarlySurrender") or p.get("teamPosition") not in POS:
            return None
        i = POS[p["teamPosition"]] + (0 if p["teamId"] == 100 else 5)
        seen.add(i)
        c, k = p.get("challenges") or {}, p.get("perks") or {}
        st = k.get("styles") or [{}, {}]
        x[i] = [(p.get(n) or 0) / s for n, s in STATS] + [(c.get(n) or 0) / s for n, s in CHALLENGES] + [
            (st[0].get("selections") or [{}])[0].get("perk", 0), st[0].get("style", 0), st[-1].get("style", 0), bool(p.get("wasAfk"))]
        if i == 0:
            win = bool(p["win"])
    if len(seen) < 10:
        return None
    t = {t["teamId"]: t["objectives"] for t in info["teams"]}
    obj = [t[s].get(o, {}).get("kills", 0) for s in (100, 200) for o in OBJ] + [t[100].get(o, {}).get("first", False) for o in OBJ]
    surrender = bool(info["participants"][0].get("gameEndedInSurrender"))
    return np.clip(x, 0, 65535).astype(np.uint16), np.array(obj, np.uint8), (info["gameDuration"], win, surrender)


def wait_for_quiet(platform):
    while True:
        now = datetime.datetime.now(datetime.timezone.utc)
        minute = now.hour * 60 + now.minute
        ingest = os.popen("systemctl is-active league-ingest").read().strip() in ("active", "activating")
        wal = os.path.getsize(f"{RAW}/{platform}.sqlite-wal") if os.path.exists(f"{RAW}/{platform}.sqlite-wal") else 0
        held = sum(e.stat().st_size for e in os.scandir(OUT))
        if held > OUT_MAX or 5 * 60 + 35 <= minute < 6 * 60 + 10 or ingest or wal > WAL_MAX or os.path.exists("/tmp/draft_hunt/PAUSE"):
            print(now, "waiting: ingest" if ingest else "waiting", wal, held, flush=True)
            time.sleep(60)
            continue
        return


def main():
    platform, first, last = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    os.makedirs(OUT, exist_ok=True)
    db = sqlite3.connect(f"file:{RAW}/{platform}.sqlite?mode=ro", uri=True, timeout=60)
    state = f"/tmp/draft_hunt/{platform}_{last}.at"
    at, t, n = int(open(state).read()) if os.path.exists(state) else first - 1, time.time(), 0
    while True:
        wait_for_quiet(platform)
        path = f"{OUT}/{platform}_{at + 1}.npz"
        ids, xs, objs, metas, done = [], [], [], [], False
        while len(ids) < PART:
            rows = db.execute("SELECT id, json FROM raw WHERE id > ? AND id <= ? ORDER BY id LIMIT ?", (at, last, BATCH)).fetchall()
            if not rows:
                done = True
                break
            for i, blob in rows:
                try:
                    r = row(blob)
                except (KeyError, TypeError, ValueError, zlib.error):
                    r = None
                if r:
                    ids.append(i), xs.append(r[0]), objs.append(r[1]), metas.append(r[2])
            at = rows[-1][0]
            n += len(rows)
        if ids:
            np.savez_compressed(path + ".tmp.npz", id=np.array(ids), x=np.stack(xs), obj=np.stack(objs), meta=np.array(metas, np.int32), end=at, names=NAMES)
            os.rename(path + ".tmp.npz", path)
            open(state, "w").write(str(at))
            print(datetime.datetime.now(datetime.timezone.utc), platform, at, n, f"{n / (time.time() - t):.0f}/s", flush=True)
        if done:
            print("done", platform, n, flush=True)
            return


main()
