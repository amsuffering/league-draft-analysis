"""Read-only look at the crawler's queue: match ids found through a Master+ seed, fetched and still queued, by quarter. The index (status, week, grp) answers it; short queries only."""
import sqlite3, sys, time, datetime
sys.path.insert(0, "/opt/league")
EP = None
for p in sys.argv[1:]:
    db = sqlite3.connect(f"file:/opt/league/data/raw/soloq/{p}.sqlite?mode=ro", uri=True, timeout=5); t = time.time()
    if EP is None: w, s = db.execute("SELECT week, start FROM matches WHERE status = 1 AND week IS NOT NULL LIMIT 1").fetchone(); EP = s - w * 7 * 86400
    now = int((time.time() - EP) // 604800); out = {}
    for st in (0, 1):
        for w, n in db.execute("SELECT week, count(*) FROM matches WHERE status = ? AND week BETWEEN ? AND ? AND grp = 0 GROUP BY week", (st, now - 106, now)): d = datetime.datetime.fromtimestamp(EP + w * 604800 + 86400 * 3, datetime.timezone.utc); out.setdefault(f"{d.year}Q{(d.month + 2) // 3}", [0, 0])[st] += n
    print(p, "Master+ ids queued/fetched by quarter", {k: tuple(v) for k, v in sorted(out.items())}, round(time.time() - t, 1), "s", flush=True); db.close(); time.sleep(3)
