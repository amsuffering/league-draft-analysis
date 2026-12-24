"""Local web page for the draft tool: draft by hand, or step through a real pro draft next to the tool's suggestions.

The page (static/) only draws. Everything it shows comes from this server, and the numbers are the same as the
command line's (search.py, endgame.py). It's plain http.server on localhost for one person, so there is nothing to
install and nothing to host. Searches run one at a time, because a phase-2 ban search can take 2 GB of memory, and
every answer is kept, so stepping back is instant.

- Real drafts use the fit from before the game's month, so the tool never saw the game. Games from baseline.TEST_END
  on are the next test set and aren't offered.
- Drafting by hand uses the fit on all games and the latest patch, like `search recommend`.
- Portraits and classes come from Riot's Data Dragon, downloaded once per game version to data/ddragon/. It has no role
  data, so a champion's roles are the ones the scorer lets it play (Scorer.eligible), from pro games.

Usage:
    python -m draft_analysis.app.server [--port 8765]    # then open http://localhost:8765 (first start ~30 s: portraits)

JSON API (win = win probability in %, points = win% points near an even game, 25 x logits):
    GET  /api/champions          champions with portrait, classes, pro roles
    GET  /api/games?q=t1+lck     real drafts matching every word (team, league, date, patch), latest first
    GET  /api/game/<row>         one real draft in draft order
    POST /api/evaluate           {"first", "moves", "fearless", "game", "actual"} -> suggestions, and how good `actual` is
"""
import argparse
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

import numpy as np
import pandas as pd
import requests

from draft_analysis.data.ingest import ROLES
from draft_analysis.engine.endgame import final_roles, win_prob
from draft_analysis.engine.endgame import recommend as endgame_recommend
from draft_analysis.engine.scorer import PENALTY, Scorer, data_label
from draft_analysis.engine.search import (DEPTH, ENDGAME_START, ORDER, PASS, PHASE2_BANS, WIDTH, State, full_draft, game_state,
                                          move_values, roles_so_far, shallow)
from draft_analysis.engine.strength_table import fit_path, load_table, patch_order
from draft_analysis.model.champions import fearless_locks
from draft_analysis.paths import DATA_DIR, PROCESSED_DIR
from draft_analysis.ratings.baseline import TEST_END

STATIC = Path(__file__).with_name("static")
DDRAGON = DATA_DIR / "ddragon"
CDN = "https://ddragon.leagueoflegends.com"
TYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8", ".css": "text/css; charset=utf-8",
         ".png": "image/png", ".svg": "image/svg+xml"}
SIDES = ("blue", "red")
POINTS = 25.0  # logits -> win% points near 50%
TOP = 10  # suggestions per decision
SEARCH = threading.Lock()


class BadRequest(Exception):
    pass


# --- data -----------------------------------------------------------------------------------------------

@cache
def all_games():
    return pd.read_parquet(PROCESSED_DIR / "games.parquet")


@cache
def all_locks():
    return fearless_locks(all_games())


@cache
def replayable():
    """Rows of the real drafts on offer: full pick order, before TEST_END, and a saved fit from before their month."""
    games = all_games()
    month = games.date.dt.strftime("%Y-%m-01")
    fitted = month.isin([m for m in month.unique() if fit_path(m, pairs=True).exists()])
    return np.flatnonzero((games.date < TEST_END).to_numpy() & full_draft(games) & fitted.to_numpy())


@cache
def scorer(cut, patch):
    return Scorer(*load_table(cut, patch, all_games(), pairs=True))


def scorer_for(row):
    if row is None:
        return scorer(None, patch_order(all_games())[-1])
    if row not in replayable():
        raise BadRequest(f"game {row} isn't available")
    game = all_games().iloc[row]
    return scorer(game.date.strftime("%Y-%m-01"), game.patch)


@cache
def ddragon():
    """Data Dragon's champion list, with portraits next to it. Offline, the newest version downloaded before."""
    try:
        version = requests.get(f"{CDN}/api/versions.json", timeout=10).json()[0]
    except requests.RequestException:
        saved = sorted(DDRAGON.glob("*/champion.json"), key=lambda p: p.stat().st_mtime)
        if not saved:
            raise
        return json.loads(saved[-1].read_text())
    folder = DDRAGON / version
    folder.mkdir(parents=True, exist_ok=True)

    def save(url, path):
        if not path.exists():
            r = requests.get(url, timeout=30)
            r.raise_for_status()
            path.write_bytes(r.content)

    save(f"{CDN}/cdn/{version}/data/en_US/champion.json", folder / "champion.json")
    data = json.loads((folder / "champion.json").read_text())
    with ThreadPoolExecutor(16) as pool:
        list(pool.map(lambda c: save(f"{CDN}/cdn/{version}/img/champion/{c['image']['full']}", folder / c["image"]["full"]),
                      data["data"].values()))
    return data


def champions():
    dd, sc = ddragon(), scorer_for(None)
    info = {c["name"]: c for c in dd["data"].values()}
    out = []
    for i, name in enumerate(sc.names):
        roles = sorted((r for r in range(5) if sc.eligible[i, r]), key=lambda r: -sc.coverage[i, r])
        out.append({"name": name, "portrait": f"/portraits/{dd['version']}/{info[name]['image']['full']}", "classes": info[name]["tags"],
                    "roles": [ROLES[r] for r in roles]})
    return {"version": dd["version"], "patch": patch_order(all_games())[-1], "roles": ROLES,
            "order": [{"team": letter, "kind": kind} for letter, kind in ORDER], "champions": out}


def game_row(row):
    g = all_games().iloc[row]
    return {"row": int(row), "date": f"{g.date:%Y-%m-%d}", "league": g.league, "patch": g.patch, "game": int(g.game_in_series),
            "blue": g.blue_team, "red": g.red_team, "winner": "blue" if g.blue_win else "red"}


def find_games(query, limit=100):
    games, words, out = all_games(), query.lower().split(), []
    rows = replayable()
    text = (games.date.dt.strftime("%Y-%m-%d") + " " + games.league + " " + games.patch + " " + games.blue_team.fillna("") + " "
            + games.red_team.fillna("")).iloc[rows].str.lower().to_numpy()
    for row, t in zip(rows[::-1], text[::-1]):
        if all(w in t for w in words):
            out.append(game_row(row))
            if len(out) == limit:
                break
    return {"games": out}


def one_game(row):
    sc, g = scorer_for(row), all_games().iloc[row]
    st = game_state(sc, g, all_locks()[row], len(ORDER))
    bans, picks = iter(st.bans), {s: iter(st.picks[s]) for s in SIDES}
    moves = [next(bans) if kind == "ban" else next(picks[st.team(letter)]) for letter, kind in ORDER]
    return game_row(row) | {"first": st.first, "fearless": sorted(all_locks()[row]),
                            "moves": [None if c == PASS else sc.names[c] for c in moves]}


# --- one position ---------------------------------------------------------------------------------------

def position(sc, first, moves, fearless):
    """The State after these moves in draft order (None = no ban)."""
    if first not in SIDES or len(moves) > len(ORDER):
        raise BadRequest("needs a first-pick side and at most 20 moves")
    try:
        st = State(first, {"blue": [], "red": []}, [], frozenset(sc.ids(fearless)))
        ids = [PASS if m is None else sc.ids([m])[0] for m in moves]
    except KeyError as e:
        raise BadRequest(f"unknown champion {e}")
    for c in ids:
        side, kind = st.to_move()
        if c == PASS and kind == "pick":
            raise BadRequest("a pick can't be empty")
        if c != PASS and c in st.gone() | set(st.picks["blue"]) | set(st.picks["red"]):
            raise BadRequest(f"{sc.names[c]} is already taken")
        st = st.after(c)
    return st


def settled_roles(sc, st):
    """{side: champion id per role, -1 = open}: exact once the draft is complete, the likeliest roles before that."""
    return final_roles(sc, st.draft())[0] if st.step == len(ORDER) else roles_so_far(sc, st.picks)


def odd_picks(sc, roles):
    """{side: champions already picked that only fit in a role the model doesn't allow}. Each costs its team PENALTY in
    every search value from then on, which would show as a 0% or 100% win chance, so evaluate() takes it out again."""
    return {s: [int(c) for r, c in enumerate(roles[s]) if c >= 0 and not sc.eligible[c, r]] for s in SIDES}


def parts(sc, roles, side, c, r):
    """What the model thinks champion c brings `side` in role r, in points: its own rating (as the search uses it), its
    lane against the enemy already there, its bot-sup duo with the partner already there (None = not known yet)."""
    own, enemy = roles[side], roles["red" if side == "blue" else "blue"]
    e, mate = int(enemy[r]), int(own[7 - r]) if r >= 3 else -1
    duo = None if mate < 0 else sc.duo[c, mate] if r == 3 else sc.duo[mate, c]
    return {"rating": POINTS * float(sc.value[c, r]), "lane": None if e < 0 else POINTS * float(sc.lane[r][c, e]),
            "lane_vs": None if e < 0 else sc.names[e], "duo": None if duo is None else POINTS * float(duo),
            "duo_with": None if mate < 0 else sc.names[mate], "label": data_label(sc.coverage[c, r], sc.recent[c, r])}


def lineup(sc, roles):
    """Per role, both champions and what the model thinks of them."""
    return [{"role": ROLES[r]} | {s: None if roles[s][r] < 0 else {"champion": sc.names[roles[s][r]]} | parts(sc, roles, s, int(roles[s][r]), r)
                                  for s in SIDES} for r in range(5)]


def with_pick(sc, st, roles, side, c):
    """(role, roles) once champion c joins `side`. Its team may move over (Ambessa goes top when Maokai takes the
    jungle), but the enemy stays in its current `roles`: otherwise it would dodge the lane c is meant to win."""
    own = roles_so_far(sc, {**st.picks, side: st.picks[side] + [c]})[side]
    return int(np.flatnonzero(own == c)[0]), {**roles, side: own}


def evaluate(first, moves, fearless=(), row=None, actual=None, has_actual=False):
    """The tool's view of one position: its best moves for the side to act and, if given, how the real move compares."""
    sc = scorer_for(row)
    st = position(sc, first, moves, fearless)
    roles = settled_roles(sc, st)
    odd = odd_picks(sc, roles)
    fix = PENALTY * (len(odd["blue"]) - len(odd["red"]))
    out = {"step": st.step, "lineup": lineup(sc, roles), "side_points": POINTS * sc.side,
           "odd_picks": [sc.names[c] for s in SIDES for c in odd[s]]}
    if st.step == len(ORDER):
        return out | {"complete": True, "blue_win": 100 * float(win_prob(final_roles(sc, st.draft())[1] + fix, "blue"))}
    side, kind = st.to_move()
    t = time.time()
    root, z = move_values(sc, st)
    p = 100 * win_prob(z + fix, side)
    order = np.argsort(-p, kind="stable")
    other = "red" if side == "blue" else "blue"
    who = side if kind == "pick" else other  # a ban is worth what the champion would bring the other team
    lines = {}
    if st.step >= ENDGAME_START:  # the solver also knows the best continuation
        lines = {r["pick"]: r for r in endgame_recommend(sc, st.draft(), TOP)[1].to_dict("records")}
    suggestions = []
    for i in order[:TOP]:
        c = int(root[i])
        s = {"champion": None if c == PASS else sc.names[c], "win": float(p[i])}
        if c != PASS:
            line = lines.get(sc.names[c])
            r, after = with_pick(sc, st, roles, who, c)
            s |= {"role": ROLES[r]} | parts(sc, after, who, c, r) | {"then": line["then"] if line else None}
        suggestions.append(s)
    out |= {"complete": False, "side": side, "kind": kind, "blue_win": float(p.max() if side == "blue" else 100 - p.max()),
            "quality": "exact" if st.step >= ENDGAME_START else "near-exact" if st.step >= PHASE2_BANS else "rough",
            "suggestions": suggestions, "considered": len(root), "actual": None}
    if has_actual:
        c = position(sc, first, [*moves, actual], fearless) and (PASS if actual is None else sc.ids([actual])[0])
        ids = list(root)
        if c in ids:
            pa = float(p[ids.index(c)])
        elif st.step >= PHASE2_BANS:  # a ban outside the pool counts as no ban (search.phase2_moves)
            pa = float(p[ids.index(PASS)])
        else:
            pa = 100 * float(win_prob(shallow(sc, st.after(c), DEPTH - 1, WIDTH) + fix, side))
        a = {"champion": actual, "win": pa, "cost": float(p.max()) - pa, "rank": int((p > pa + 1e-9).sum()) + 1}
        if c != PASS:
            r, after = with_pick(sc, st, roles, who, c)
            # A pick with no open role the model allows: PENALTY then makes its win% meaningless (search values)
            a |= {"role": ROLES[r], "odd_role": bool(kind == "pick" and a["cost"] > 30)} | parts(sc, after, who, c, r)
        out["actual"] = a
    return out | {"seconds": round(time.time() - t, 1)}


_ANSWERS = {}


def evaluate_request(q):
    key = json.dumps(q, sort_keys=True)
    with SEARCH:
        if key not in _ANSWERS:
            _ANSWERS[key] = evaluate(q.get("first"), q.get("moves", []), q.get("fearless", []), q.get("game"), q.get("actual"), "actual" in q)
        return _ANSWERS[key]


# --- http -----------------------------------------------------------------------------------------------

class Handler(BaseHTTPRequestHandler):
    def send(self, code, body, kind, cache_for=0):
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", f"max-age={cache_for}" if cache_for else "no-store")
        self.end_headers()
        self.wfile.write(body)

    def answer(self, make):
        try:
            code, body = 200, make()
        except BadRequest as e:
            code, body = 400, {"error": str(e)}
        except BrokenPipeError:
            return
        except Exception as e:  # show it on the page instead of a dead request
            self.log_error("%r", e)
            code, body = 500, {"error": f"{type(e).__name__}: {e}"}
        self.send(code, json.dumps(body).encode(), "application/json")

    def file(self, root, name, cache_for=0):
        path = (root / name).resolve()
        if not path.is_relative_to(root.resolve()) or not path.is_file() or path.suffix not in TYPES:
            return self.send(404, b"not found", "text/plain")
        self.send(200, path.read_bytes(), TYPES[path.suffix], cache_for)

    def do_GET(self):
        url = urlparse(self.path)
        path = unquote(url.path)
        if path == "/api/champions":
            return self.answer(champions)
        if path == "/api/games":
            return self.answer(lambda: find_games(parse_qs(url.query).get("q", [""])[0]))
        if path.startswith("/api/game/") and path.rsplit("/", 1)[1].isdigit():
            return self.answer(lambda: one_game(int(path.rsplit("/", 1)[1])))
        if path.startswith("/portraits/"):
            return self.file(DDRAGON, path.removeprefix("/portraits/"), 86400)
        self.file(STATIC, path.lstrip("/") or "index.html")

    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        if self.path != "/api/evaluate" or not self.headers.get("Content-Type", "").startswith("application/json"):
            return self.send(404, b"not found", "text/plain")
        self.answer(lambda: evaluate_request(json.loads(body)))

    def log_message(self, *args):
        pass


def main():
    parser = argparse.ArgumentParser(description="The draft tool as a local web page.")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print("Loading games, ratings and portraits...", flush=True)
    champions()
    replayable()
    print(f"Open http://localhost:{args.port} (Ctrl+C stops it)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
