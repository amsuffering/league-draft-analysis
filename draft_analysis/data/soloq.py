"""Collect ranked solo queue matches (Platinum and up) from the Riot API, as champion-strength evidence for the draft model.

What the API allows (probed 2026-11-26, personal key: 20 requests/s and 100 per 2 min per routing value):
- Match details are kept for about two years, on a rolling basis (late Dec 2024 still fetches, earlier ids 404).
- A player's match list only holds their ~1,000 most recent games. So old weeks can only be reached through
  players who play little, and they get harder to reach every day. Discovery (paging the seeds' match lists)
  therefore starts early and ids are kept once found. Fetch targets favour recent weeks (they matter most),
  with a floor so every patch keeps some coverage.
- Rate limits count per routing value (kr, asia, euw1, europe, ...), so each platform runs in its own thread
  with its own limiters, synced to the server's counts from the response headers.

Seeds: the Challenger, Grandmaster and Master lists of each platform, plus random pages of Diamond, Emerald and
Platinum (Arvind: lower elo is fine as evidence, with higher elo counting more, a learned weight in the model). Each
match is tagged with the tier group of the seed that found it, and fetches are split between groups by a share.
Seeds' ranked (queue 420) match ids are paged once, then re-paged weekly for new games, so data keeps arriving
as patches come out. A match id's week is estimated from its number (ids are sequential per platform) by
interpolating between fetched matches.

State and raw match JSON (zlib-compressed, as served) live in one SQLite file per platform under
data/raw/soloq/, so a crawl survives restarts, crashes and an expired key. The API key comes from
RIOT_API_KEY (environment or .env) and is only ever sent as a header. Logs carry counts only, no player ids:
the API application promised aggregate, champion-level use only and no redistribution of raw data.

Usage:
    python -m draft_analysis.data.soloq crawl     # server only (CRAWL_HOST), run by league-crawl.service
    .venv/bin/python -m draft_analysis.data.soloq status
    .venv/bin/python -m draft_analysis.data.soloq stop
"""
import argparse
import os
import random
import signal
import socket
import sqlite3
import threading
import time
import zlib
from collections import deque
from datetime import datetime, timezone

import numpy as np
import requests

from draft_analysis.paths import DATA_DIR

SOLOQ_DIR = DATA_DIR / "raw" / "soloq"
# The crawl runs only on the cloud server: one personal API key, so a second crawler would halve both rates.
CRAWL_HOST = "league-crawler"
PID_FILE = SOLOQ_DIR / "crawl.pid"
REGION = {"KR": "asia", "JP1": "asia", "EUW1": "europe", "EUN1": "europe", "NA1": "americas"}
APEX = ("challenger", "grandmaster", "master")  # full lists, refreshed daily
LOWER = ("DIAMOND", "EMERALD", "PLATINUM")  # random pages of each division, seeded once
GROUP = {"CHALLENGER": 0, "GRANDMASTER": 0, "MASTER": 0, "DIAMOND": 1, "EMERALD": 2, "PLATINUM": 3}
GROUP_NAMES = ("master+", "diamond", "emerald", "platinum")
LOWER_PAGES = 5  # entry pages (205 players each) per division
WEEK = 7 * 86400
EPOCH = datetime(2024, 1, 1, tzinfo=timezone.utc).timestamp()  # a Monday; week 0
PAGE, MAX_PAGES = 100, 20
REPAGE_DAYS = 7
STATUS = {"queued": 0, "fetched": 1, "missing": 2, "skipped": 3}  # skipped: before the start date or not queue 420


def week_of(ts):
    return int((ts - EPOCH) // WEEK)


def log(msg):
    print(f"{datetime.now():%Y-%m-%d %H:%M:%S} {msg}", flush=True)


def api_key():
    key = os.environ.get("RIOT_API_KEY")
    env = DATA_DIR.parent / ".env"
    if not key and env.exists():
        for line in env.read_text().splitlines():
            name, _, value = line.partition("=")
            if name.strip() == "RIOT_API_KEY":
                key = value.strip().strip("'\"")
    if not key:
        raise SystemExit("RIOT_API_KEY not set (environment or .env)")
    return key


class KeyRejected(Exception):
    pass


class Limiter:
    """Sliding-window limiter for one routing host, kept a little under the limits the server reports."""

    def __init__(self):
        self.limits = [(19, 1.0), (95, 120.0)]
        self.stamps = deque()
        self.lock = threading.Lock()

    def wait(self):
        with self.lock:
            while True:
                now = time.monotonic()
                delay = 0.0
                for n, w in self.limits:
                    recent = [t for t in self.stamps if t > now - w]
                    if len(recent) >= n:
                        delay = max(delay, recent[-n] + w - now + 0.05)
                if delay <= 0:
                    break
                time.sleep(delay)
            self.stamps.append(now)
            horizon = max(w for _, w in self.limits)
            while self.stamps and self.stamps[0] < now - horizon:
                self.stamps.popleft()

    def sync(self, headers):
        """Adopt the server's limits, and its counts if they're ahead of ours (e.g. right after a restart)."""
        parse = lambda h: [tuple(int(x) for x in part.split(":")) for part in h.split(",")] if h else []
        limits, counts = parse(headers.get("X-App-Rate-Limit")), dict((w, c) for c, w in parse(headers.get("X-App-Rate-Limit-Count")))
        if not limits:
            return
        with self.lock:
            self.limits = [(n - max(1, n // 20), float(w)) for n, w in limits]
            now = time.monotonic()
            for _, w in self.limits:
                ours = sum(t > now - w for t in self.stamps)
                self.stamps.extend([now] * max(0, counts.get(int(w), 0) - ours))


class Api:
    def __init__(self, key):
        self.session = requests.Session()
        self.session.headers["X-Riot-Token"] = key
        self.limiters = {}
        self.requests = self.throttled = 0

    def get(self, host, path, **params):
        """JSON body, or None on 404. Retries 429s (after Retry-After), 5xx and network errors."""
        limiter = self.limiters.setdefault(host, Limiter())
        for attempt in range(8):
            limiter.wait()
            self.requests += 1
            try:
                r = self.session.get(f"https://{host}.api.riotgames.com{path}", params=params, timeout=30)
            except requests.RequestException:
                time.sleep(min(60, 2 ** attempt))
                continue
            limiter.sync(r.headers)
            if r.status_code == 200:
                return r
            if r.status_code == 404:
                return None
            if r.status_code in (401, 403):
                raise KeyRejected(f"HTTP {r.status_code} from {host}")
            if r.status_code == 429:
                self.throttled += 1
                time.sleep(int(r.headers.get("Retry-After", 10)) + 1)
                continue
            time.sleep(min(60, 2 ** attempt))  # 5xx
        raise RuntimeError(f"giving up on {host}{path.split('/by-puuid')[0]} after retries")


# players: seeds with tier/division/LP at crawl time (seen = when). grp: tier group (GROUP_NAMES), for players and
# for matches (the group of the seed whose list first had the match: the lobby's elo, roughly).
SCHEMA = """
CREATE TABLE IF NOT EXISTS players (puuid TEXT PRIMARY KEY, tier TEXT, lp INTEGER, wins INTEGER, losses INTEGER,
                                    seen REAL, paged REAL, n_ids INTEGER, division TEXT, grp INTEGER NOT NULL DEFAULT 0);
CREATE TABLE IF NOT EXISTS matches (id INTEGER PRIMARY KEY, week INTEGER, status INTEGER NOT NULL DEFAULT 0,
                                    start REAL, version TEXT, grp INTEGER NOT NULL DEFAULT 0);
CREATE TABLE IF NOT EXISTS raw (id INTEGER PRIMARY KEY, json BLOB NOT NULL);
"""


def connect(platform, readonly=False):
    path = SOLOQ_DIR / f"{platform}.sqlite"
    if readonly:
        return sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=60)
    SOLOQ_DIR.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=60)
    db.execute("PRAGMA journal_mode=WAL")
    db.executescript(SCHEMA)
    for table, column, decl in (("players", "division", "TEXT"), ("players", "grp", "INTEGER NOT NULL DEFAULT 0"),
                                ("matches", "grp", "INTEGER NOT NULL DEFAULT 0")):  # databases from before tier groups
        if column not in {r[1] for r in db.execute(f"PRAGMA table_info({table})")}:
            db.execute(f"ALTER TABLE {table} ADD COLUMN {column} {decl}")
    db.execute("DROP INDEX IF EXISTS matches_queue")
    db.execute("CREATE INDEX IF NOT EXISTS matches_cell ON matches(status, week, grp)")
    db.execute("CREATE INDEX IF NOT EXISTS players_todo ON players(grp, paged)")
    return db


class Crawler:
    """One platform: seeds -> match ids -> match details, interleaved so old weeks are reached early.

    Fetches are spread over (week, tier group) cells: the cell with the fewest fetched matches relative to its
    group's share goes first, oldest week first on ties, so every week fills evenly and each group gets its share."""

    def __init__(self, platform, key, start_ts, cap, shares, stop, half_life=13, floor=0.25, discovery=0.15):
        self.platform, self.region, self.prefix = platform, REGION[platform], platform + "_"
        self.host = platform.lower()
        self.api, self.db, self.stop = Api(key), connect(platform), stop
        self.start_ts, self.cap, self.shares = start_ts, cap, shares
        self.half_life, self.floor, self.discovery_share = half_life, floor, discovery
        self.discovery = [0] * len(GROUP_NAMES)  # discovery requests per tier group
        self.discovery_requests = self.fetch_requests = 0
        self.fetched_since_estimate = 0
        self.reestimate()

    # --- week estimates from match id numbers ---
    def load_anchors(self):
        rows = self.db.execute("SELECT id, start FROM matches WHERE start IS NOT NULL ORDER BY id").fetchall()
        self.anchor_id = np.array([r[0] for r in rows], dtype=np.int64)
        self.anchor_ts = np.maximum.accumulate(np.array([r[1] for r in rows], dtype=float)) if rows else np.array([])

    def estimate(self, ids):
        if len(self.anchor_id) < 20:
            return [None] * len(ids)
        return [week_of(t) for t in np.interp(np.asarray(ids, dtype=float), self.anchor_id, self.anchor_ts)]

    def reestimate(self):
        """Re-place queued ids into weeks with the latest anchors; queued ids before the start date are skipped."""
        self.load_anchors()
        queued = self.db.execute("SELECT id, week FROM matches WHERE status = 0").fetchall()
        weeks = self.estimate([i for i, _ in queued])
        # Only skip ids older than a fetched match already known to be before the start date (ids are sequential).
        old = self.anchor_id[self.anchor_ts < self.start_ts]
        too_old = old.max() if len(old) else -1
        with self.db:
            self.db.executemany("UPDATE matches SET status = 3 WHERE id = ?", [(i,) for i, _ in queued if i <= too_old])
            self.db.executemany("UPDATE matches SET week = ? WHERE id = ?",
                                [(w, i) for (i, w0), w in zip(queued, weeks) if w != w0 and i > too_old])
        self.counts = {}  # (week, group) -> [fetched, queued]
        for w, g, s, n in self.db.execute("""SELECT week, grp, status, COUNT(*) FROM matches WHERE status IN (0, 1)
                                             GROUP BY week, grp, status"""):
            self.counts.setdefault((w, g), [0, 0])[0 if s == 1 else 1] += n  # status 1 = fetched, 0 = queued
        self.fetched_since_estimate = 0

    # --- seeds ---
    def refresh_seeds(self):
        """Apex lists every day. Lower tiers once: a few random entry pages per division (players hold their tier
        and LP from that day; it's an elo tag for their matches, not a live rank)."""
        now, rows = time.time(), []
        for tier in APEX:
            r = self.api.get(self.host, f"/lol/league/v4/{tier}leagues/by-queue/RANKED_SOLO_5x5")
            rows += [(e["puuid"], tier.upper(), "I", e["leaguePoints"], e["wins"], e["losses"], now, 0)
                     for e in (r.json()["entries"] if r is not None else []) if e.get("puuid")]
        for tier in LOWER:
            g = GROUP[tier]
            if not self.shares[g] or self.db.execute("SELECT 1 FROM players WHERE tier = ? LIMIT 1", (tier,)).fetchone():
                continue
            for div in ("I", "II", "III", "IV"):
                path = f"/lol/league/v4/entries/RANKED_SOLO_5x5/{tier}/{div}"
                last = 1  # largest power of two that's a non-empty page
                while last < 1024 and (r := self.api.get(self.host, path, page=2 * last)) is not None and r.json():
                    last *= 2
                for p in random.sample(range(1, last + 1), min(LOWER_PAGES, last)):
                    r = self.api.get(self.host, path, page=p)
                    rows += [(e["puuid"], tier, e["rank"], e["leaguePoints"], e["wins"], e["losses"], now, g)
                             for e in (r.json() if r is not None else []) if e.get("puuid")]
        with self.db:
            self.db.executemany("""INSERT INTO players (puuid, tier, division, lp, wins, losses, seen, grp)
                                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                                   ON CONFLICT(puuid) DO UPDATE SET tier=excluded.tier, division=excluded.division,
                                   lp=excluded.lp, wins=excluded.wins, losses=excluded.losses, seen=excluded.seen,
                                   grp=excluded.grp""", rows)
        self.seeded_at = now
        counts = dict(self.db.execute("SELECT grp, COUNT(*) FROM players GROUP BY grp").fetchall())
        log(f"{self.platform}: {len(rows)} seeds refreshed; seeds per group " +
            ", ".join(f"{GROUP_NAMES[g]} {n}" for g, n in sorted(counts.items())))

    def next_player(self):
        """Never-paged seeds first, from the tier group furthest below its share of discovery requests (apex by
        tier then LP, lower tiers in random order). Then any seed due a re-page, for new games."""
        groups = [g for (g,) in self.db.execute("SELECT DISTINCT grp FROM players WHERE paged IS NULL") if self.shares[g]]
        if groups:
            g = min(groups, key=lambda g: self.discovery[g] / self.shares[g])
            order = "CASE tier WHEN 'CHALLENGER' THEN 0 WHEN 'GRANDMASTER' THEN 1 ELSE 2 END, lp DESC" if g == 0 else "random()"
            return self.db.execute(f"SELECT puuid, paged, grp FROM players WHERE paged IS NULL AND grp = ? ORDER BY {order} LIMIT 1",
                                   (g,)).fetchone()
        return self.db.execute("SELECT puuid, paged, grp FROM players WHERE paged < ? ORDER BY paged LIMIT 1",
                               (time.time() - REPAGE_DAYS * 86400,)).fetchone()

    def page_player(self, puuid, paged, grp):
        """Queue the player's ranked match ids: all of them on the first visit, those since the last visit after."""
        now, new, total = time.time(), [], 0
        since = {"startTime": int(paged - 3600)} if paged else {}
        for p in range(MAX_PAGES):
            r = self.api.get(self.region, f"/lol/match/v5/matches/by-puuid/{puuid}/ids",
                             queue=420, start=p * PAGE, count=PAGE, **since)
            self.discovery_requests += 1
            self.discovery[grp] += 1
            ids = [int(m[len(self.prefix):]) for m in (r.json() if r is not None else []) if m.startswith(self.prefix)]
            total += len(ids)
            if ids:
                known = {row[0] for row in self.db.execute(f"SELECT id FROM matches WHERE id IN ({','.join('?' * len(ids))})", ids)}
                new += [i for i in ids if i not in known]
            if r is None or len(r.json()) < PAGE:
                break
            w = self.estimate(ids[-1:])[0] if ids else None  # ids from another server (moved accounts) are dropped
            if w is not None and w < week_of(self.start_ts):
                break
        weeks = self.estimate(new)
        with self.db:
            self.db.executemany("INSERT OR IGNORE INTO matches (id, week, grp) VALUES (?, ?, ?)", [(i, w, grp) for i, w in zip(new, weeks)])
            self.db.execute("UPDATE players SET paged = ?, n_ids = ? WHERE puuid = ?", (now, total, puuid))
        for w in weeks:
            self.counts.setdefault((w, grp), [0, 0])[1] += 1

    # --- matches ---
    def neediest_cell(self):
        """(week, group) with queued ids and the fewest fetched matches for its target, oldest week first on ties,
        below the cap. "any" before there are enough fetched matches to place ids in weeks; False if none.

        Target = group share x week weight. Recent weeks matter most for a live draft tool (Arvind), so a week's
        weight halves every `half_life` weeks of age, measured from now, so the emphasis follows new patches. It
        never drops below `floor`, because the 2026 test and 2025 tuning still need every patch covered."""
        start_week, now_week = week_of(self.start_ts), week_of(time.time())
        weight = lambda w: 1.0 if w is None else max(0.5 ** ((now_week - w) / self.half_life), self.floor)
        ok = [(f / (self.shares[g] * weight(w)), w if w is not None else -1, g, w) for (w, g), (f, q) in self.counts.items()
              if q > 0 and self.shares[g] and f < self.cap * self.shares[g] and (w is None or w >= start_week)]
        if not ok:
            return False
        if len(self.anchor_id) < 20:
            return "any"
        _, _, g, w = min(ok)
        return w, g

    def fetch_one(self, cell):
        if cell == "any":
            row = self.db.execute("SELECT id, week, grp FROM matches WHERE status = 0 ORDER BY random() LIMIT 1").fetchone()
        else:
            week, g = cell
            cond = "week IS NULL" if week is None else "week = ?"
            row = self.db.execute(f"SELECT id, week, grp FROM matches WHERE status = 0 AND grp = ? AND {cond} LIMIT 1 OFFSET ?",
                                  [g] + ([] if week is None else [week]) + [random.randrange(min(self.counts[cell][1], 5000))]).fetchone()
            if row is None:  # counts drifted; rebuild them
                self.reestimate()
                return
        mid, week, g = row
        r = self.api.get(self.region, f"/lol/match/v5/matches/{self.prefix}{mid}")
        self.fetch_requests += 1
        self.counts.setdefault((week, g), [0, 0])[1] -= 1
        with self.db:
            if r is None:
                self.db.execute("UPDATE matches SET status = 2 WHERE id = ?", (mid,))
                return
            info = r.json()["info"]
            start = (info.get("gameStartTimestamp") or info["gameCreation"]) / 1000
            keep = info.get("queueId") == 420 and start >= self.start_ts
            self.db.execute("UPDATE matches SET status = ?, start = ?, version = ?, week = ? WHERE id = ?",
                            (1 if keep else 3, start, info.get("gameVersion"), week_of(start), mid))
            if keep:
                self.db.execute("INSERT OR REPLACE INTO raw (id, json) VALUES (?, ?)", (mid, zlib.compress(r.content, 6)))
                self.counts.setdefault((week_of(start), g), [0, 0])[0] += 1
        self.fetched_since_estimate += 1
        if self.fetched_since_estimate >= (20 if len(self.anchor_id) < 20 else 500):
            self.reestimate()

    def run(self):
        self.refresh_seeds()
        last_log, reqs_at_log = time.time(), 0
        while not self.stop.is_set():
            if time.time() - self.seeded_at > 86400:
                self.refresh_seeds()
            cell = self.neediest_cell()
            unpaged = self.db.execute("SELECT 1 FROM players WHERE paged IS NULL LIMIT 1").fetchone()
            # While seeds are still unpaged, a share of requests goes to discovery: ids are already plentiful, but old
            # weeks are only reachable through deep pages of low-activity players' lists, which shrink every day.
            ratio = self.discovery_share / (1 - self.discovery_share)
            want_discovery = cell is False or (unpaged and self.discovery_requests <= ratio * self.fetch_requests)
            player = self.next_player() if want_discovery else None
            if player:
                self.page_player(*player)
            elif cell is not False:
                self.fetch_one(cell)
            else:
                self.stop.wait(600)  # nothing to do until seeds are due a re-page
            if time.time() - last_log > 600:
                fetched = [sum(f for (_, g), (f, _) in self.counts.items() if g == k) for k in range(len(GROUP_NAMES))]
                queued = sum(q for q in (c[1] for c in self.counts.values()))
                paged, seeds = self.db.execute("SELECT COUNT(paged), COUNT(*) FROM players").fetchone()
                rate = (self.api.requests - reqs_at_log) / (time.time() - last_log) * 60
                log(f"{self.platform}: fetched " + ", ".join(f"{n} {c}" for n, c in zip(GROUP_NAMES, fetched)) +
                    f"; queued {queued}, seeds paged {paged}/{seeds}, {rate:.0f} requests/min, 429s so far {self.api.throttled}")
                last_log, reqs_at_log = time.time(), self.api.requests


def crawl(platforms, start, cap, shares, half_life, floor, discovery):
    if socket.gethostname() != CRAWL_HOST:
        raise SystemExit(f"the crawl runs only on {CRAWL_HOST} (one API key); use ./server.sh there")
    if PID_FILE.exists():
        pid = int(PID_FILE.read_text())
        try:
            os.kill(pid, 0)
            raise SystemExit(f"a crawl is already running (pid {pid}); stop it first")
        except ProcessLookupError:
            pass
    SOLOQ_DIR.mkdir(parents=True, exist_ok=True)
    PID_FILE.write_text(str(os.getpid()))
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    key, start_ts = api_key(), datetime.fromisoformat(start).replace(tzinfo=timezone.utc).timestamp()
    log(f"crawl start: {platforms}, matches from {start}, cap {cap} per platform-week, group shares "
        + ", ".join(f"{n} {s}" for n, s in zip(GROUP_NAMES, shares))
        + f", week weight half-life {half_life} weeks (floor {floor}), discovery share {discovery}")

    def worker(platform):
        while not stop.is_set():
            try:
                Crawler(platform, key, start_ts, cap, shares, stop, half_life, floor, discovery).run()
            except KeyRejected as e:
                log(f"{platform}: API key rejected ({e}); stopping everything")
                stop.set()
            except Exception as e:  # e.g. a long API outage: all state is in the database, so restart later
                log(f"{platform}: error {type(e).__name__}: {e}; restarting in 5 min")
                stop.wait(300)
    threads = [threading.Thread(target=worker, args=(p,), daemon=True) for p in platforms]
    for t in threads:
        t.start()
    while any(t.is_alive() for t in threads):
        for t in threads:
            t.join(timeout=1)
    PID_FILE.unlink(missing_ok=True)
    log("crawl stopped")


def status(platforms):
    for platform in platforms:
        if not (SOLOQ_DIR / f"{platform}.sqlite").exists():
            continue
        db = connect(platform)  # read-write: brings an old database up to the current schema
        tiers = dict(db.execute("SELECT tier, COUNT(*) FROM players GROUP BY tier").fetchall())
        paged = db.execute("SELECT COUNT(paged) FROM players").fetchone()[0]
        by_status = dict(db.execute("SELECT status, COUNT(*) FROM matches GROUP BY status").fetchall())
        names = {v: k for k, v in STATUS.items()}
        print(f"{platform}: seeds {tiers}, paged {paged}; matches " + ", ".join(f"{names[s]} {n}" for s, n in sorted(by_status.items())))
        rows = db.execute("""SELECT strftime('%Y-%m', start, 'unixepoch') AS month, grp, COUNT(*) FROM matches
                             WHERE status = 1 GROUP BY month, grp ORDER BY month""").fetchall()
        table = {}
        for m, g, n in rows:
            table.setdefault(m, [0] * len(GROUP_NAMES))[g] = n
        print("  fetched per month (" + " / ".join(GROUP_NAMES) + "):")
        for m, ns in table.items():
            print(f"    {m}: " + " / ".join(map(str, ns)))
    if PID_FILE.exists():
        pid = int(PID_FILE.read_text())
        try:
            os.kill(pid, 0)
            print(f"crawl running (pid {pid})")
        except ProcessLookupError:
            print("crawl not running (stale pid file)")
    else:
        print("crawl not running")


def main():
    parser = argparse.ArgumentParser(description="Collect high-elo ranked solo queue matches.")
    parser.add_argument("mode", choices=["crawl", "status", "stop"])
    parser.add_argument("--platforms", nargs="+", default=["KR", "EUW1", "NA1"])
    parser.add_argument("--start", default="2024-12-01", help="earliest game date to keep (UTC)")
    parser.add_argument("--cap", type=int, default=20000, help="max matches per platform per week (all groups)")
    parser.add_argument("--half-life", type=float, default=13, help="weeks for a week's fetch target to halve with age")
    parser.add_argument("--floor", type=float, default=0.25, help="lowest week weight (relative to the current week)")
    parser.add_argument("--discovery", type=float, default=0.15, help="share of requests for paging match lists while seeds remain")
    parser.add_argument("--shares", type=float, nargs=4, default=[0.4, 0.3, 0.2, 0.1],
                        help="share of requests for " + " / ".join(GROUP_NAMES) + " (0 = skip the group)")
    args = parser.parse_args()
    if args.mode == "crawl":
        crawl(args.platforms, args.start, args.cap, args.shares, args.half_life, args.floor, args.discovery)
    elif args.mode == "status":
        status(args.platforms)
    else:
        if not PID_FILE.exists():
            raise SystemExit("no crawl running")
        os.kill(int(PID_FILE.read_text()), signal.SIGTERM)
        print("stop signal sent; threads finish their current request (up to ~2 min if waiting on a rate limit)")


if __name__ == "__main__":
    main()
