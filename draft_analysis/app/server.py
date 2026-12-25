"""Local web page for the draft tool: draft by hand, or step through a real pro draft next to the tool's suggestions.

The page (static/) only draws. Everything it shows comes from this server, and the numbers are the same as the
command line's (search.py, endgame.py). It's plain http.server on localhost for one person, so there is nothing to
install and nothing to host. Searches run one at a time, because a phase-2 ban search can take 2 GB of memory, and
every answer is kept, so stepping back is instant.

- Real drafts use the fit from before the game's month, so the tool never saw the game. Games from baseline.TEST_END
  on are the next test set and aren't offered.
- Drafting by hand uses the fit on all games and the latest patch, like `search recommend`.
- The blind review (analysis/blind_review.py) asks for a verdict on two champions before saying which one the tool wanted.
  So a position's key is only sent once its answer is saved, answers are final, and its game stays out of the pro drafts
  until then.
- The first six picks are shown as options in no order, with where each leads instead of how much better it is. They're
  mostly a choice of style, and the tool's lead there didn't predict Arvind's answers in the blind review.
- Portraits and classes come from Riot's Data Dragon, downloaded once per game version to data/ddragon/. It has no role
  data, so a champion's roles are the ones the scorer lets it play (Scorer.eligible), from pro games.

Usage:
    python -m draft_analysis.app.server [--port 8765]    # then open http://localhost:8765 (first start ~30 s: portraits)

JSON API (win = win probability in %, points = win% points near an even game, 25 x logits):
    GET  /api/champions          champions with portrait, classes, pro roles
    GET  /api/games?q=t1+lck     real drafts matching every word (team, league, date, patch), latest first
    GET  /api/game/<row>         one real draft in draft order
    POST /api/evaluate           {"first", "moves", "fearless", "game", "actual"} -> suggestions, how good `actual` is,
                                 and what every champion still available would do ("pool", for the hover card)
    GET  /api/review             the blind review: reasons to choose from, and which positions are answered
    GET  /api/review/<id>        one position, with its key once it's answered
    POST /api/review/<id>        {"choice": champion or "either", "reason", "note"} -> the same, now with the key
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
from draft_analysis.engine.search import (DEPTH, ENDGAME_START, ORDER, PASS, PERMS_K, PHASE2_BANS, WIDTH, State, clear_best, full_draft,
                                          game_state, move_values, pick_confidence, roles_so_far, shallow)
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
OPTIONS = 8  # early picks shown, without an order. Judgment: enough to cover several roles
REVIEW = DATA_DIR / "blind_review"
SOLOQ_SHOWN = 0.08  # display only (the model needs scorer.SOLOQ_SHARE). Judgment: Annie support is 8-15% of her SoloQ games, top 3-8%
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
    table, *rest = load_table(cut, patch, all_games(), pairs=True)
    sc = Scorer(table, *rest)
    sc.soloq = table.pivot(index="champion", columns="role", values="soloq")[ROLES].to_numpy()
    return sc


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
    rows = np.setdiff1d(replayable(), unreviewed())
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


def team_roles(sc, champs, eligible):
    """{champion: roles it could still play next to its teammates}, most played first."""
    ways = PERMS_K[len(champs)]
    bad = (~eligible[champs, ways]).sum(1)
    ways = ways[bad == bad.min()]
    return {sc.names[c]: [ROLES[r] for r in sorted(set(ways[:, i].tolist()), key=lambda r: -sc.coverage[c, r])] for i, c in enumerate(champs)}


def possible_roles(sc, *teams):
    """What the picks of these teams could still play. Only a pick's own team matters, so a flex pick stays one until a
    teammate takes a role, whatever the enemy picks (settled_roles names just the likeliest role). soloq_roles: further
    roles seen in SoloQ, but not enough for the model, which ignores them (Annie support)."""
    out, wide = {"possible_roles": {}, "soloq_roles": {}}, sc.eligible | (sc.soloq >= SOLOQ_SHOWN)
    for champs in teams:
        roles = team_roles(sc, champs, sc.eligible)
        out["possible_roles"] |= roles
        out["soloq_roles"] |= {c: [r for r in rs if r not in roles[c]] for c, rs in team_roles(sc, champs, wide).items()}
    return out


def odd_picks(sc, roles):
    """{side: champions already picked that only fit in a role the model doesn't allow}. Each costs its team PENALTY in
    every search value from then on, which would show as a 0% or 100% win chance, so evaluate() takes it out again."""
    return {s: [int(c) for r, c in enumerate(roles[s]) if c >= 0 and not sc.eligible[c, r]] for s in SIDES}


def parts(sc, roles, side, c, r):
    """What the model thinks champion c brings `side` in role r, in points: its own rating (as the search uses it), its
    lane against the enemy already there, its bot-sup duo with the partner already there, and its themes: what it
    adds next to the other teammates and into the enemies of other lanes, largest first in "why" (None = not known yet,
    or no SoloQ data to know it from: games before 2025)."""
    own, enemy = roles[side], roles["red" if side == "blue" else "blue"]
    e, mate = int(enemy[r]), int(own[7 - r]) if r >= 3 else -1
    if not sc.lane.any():
        e = mate = -1
    duo = None if mate < 0 else sc.duo[c, mate] if r == 3 else sc.duo[mate, c]
    why = sc.themes(c, r, own, enemy) if sc.against.any() else []
    return {"rating": POINTS * float(sc.value[c, r]), "lane": None if e < 0 else POINTS * float(sc.lane[r][c, e]),
            "lane_vs": None if e < 0 else sc.names[e], "duo": None if duo is None else POINTS * float(duo),
            "duo_with": None if mate < 0 else sc.names[mate], "themes": POINTS * sum(v for _, _, v in why) if why else None,
            "why": [{"how": how, "champion": sc.names[x], "points": POINTS * v} for how, x, v in why[:3]], "label": data_label(sc.coverage[c, r], sc.recent[c, r])}


def lineup(sc, roles):
    """Per role, both champions and what the model thinks of them."""
    return [{"role": ROLES[r]} | {s: None if roles[s][r] < 0 else {"champion": sc.names[roles[s][r]]} | parts(sc, roles, s, int(roles[s][r]), r)
                                  for s in SIDES} for r in range(5)]


def with_pick(sc, st, roles, side, c):
    """(role, roles) once champion c joins `side`. Its team may move over (Ambessa goes top when Maokai takes the
    jungle), but the enemy stays in its current `roles`: otherwise it would dodge the lane c is meant to win."""
    own = roles_so_far(sc, {**st.picks, side: st.picks[side] + [c]})[side]
    return int(np.flatnonzero(own == c)[0]), {**roles, side: own}


def role_options(sc, st, roles, side, c, odd):
    """What champion c would bring `side` in each role it could play there, likeliest first: a flex pick has several.
    Teammates move over where they can. A role is left out if it needs more than the `odd` picks the team already has
    in roles the model doesn't allow, so a champion with no open role gets an empty list."""
    likeliest, after = with_pick(sc, st, roles, side, c)
    champs = np.array(st.picks[side] + [c])
    ways = PERMS_K[len(champs)]
    out = []
    for r in sorted(np.flatnonzero(sc.eligible[c]), key=lambda r: (r != likeliest, -sc.coverage[c, r])):
        own = after[side]
        if r != likeliest:
            fits = ways[ways[:, -1] == r]
            own = np.full(5, -1)
            own[fits[sc.search_value[champs, fits].sum(1).argmax()]] = champs
        if sum(not sc.eligible[x, i] for i, x in enumerate(own) if x >= 0) <= odd:
            out.append({"role": ROLES[r]} | parts(sc, {**roles, side: own}, side, c, r))
    return out


def outlook(sc, roles, side, c, r, available):
    """Where picking c in role r leads: {"with", "good into", "bad into": champion names}, among champions still there whose
    main role is still open on the team they'd join."""
    free, main = np.isin(np.arange(len(sc.names)), available), sc.search_value.argmax(1)
    mates, enemies = (sc.outlook(c, r, free & (roles[s] < 0)[main]) for s in (side, "red" if side == "blue" else "blue"))
    return {k: [sc.names[x] for x, _, _ in found[k]] for k, found in (("with", mates), ("good into", enemies), ("bad into", enemies))}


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
    out |= possible_roles(sc, st.picks["blue"], st.picks["red"])
    side, kind = st.to_move()
    t = time.time()
    root, z = move_values(sc, st)
    p = 100 * win_prob(z + fix, side)
    order = np.argsort(-p, kind="stable")
    other = "red" if side == "blue" else "blue"
    who = side if kind == "pick" else other  # a ban is worth what the champion would bring the other team
    # Every champion still there, also those the search didn't try
    values = dict(zip(root.tolist(), z.tolist()))
    available = [int(c) for c in st.draft().available(len(sc.names))]
    for c in available:
        if c not in values:  # a ban outside the phase-2 pool counts as no ban (search.phase2_moves)
            values[c] = values[PASS] if st.step >= PHASE2_BANS else shallow(sc, st.after(c), DEPTH - 1, WIDTH)
    wins = {c: 100 * float(win_prob(v + fix, side)) for c, v in values.items()}
    early = kind == "pick" and st.step < PHASE2_BANS
    sure = {}  # last four picks only: how likely the best one is really better than each other one, and which are tied
    if kind == "pick" and not early:
        beaten, group = pick_confidence(sc, st, list(values), list(values.values()))
        sure = {c: {"beaten": float(b), "group": int(g)} for c, b, g in zip(values, beaten, group)}
    pool = {}
    for c in available:
        options = role_options(sc, st, roles, who, c, len(odd[who]))
        # A pick with no role left carries PENALTY, which makes its win% meaningless
        pool[sc.names[c]] = {"win": wins[c] if options or kind == "ban" else None, "roles": options} | sure.get(c, {})
        if early:
            for o in options:
                o["outlook"] = outlook(sc, roles, side, c, ROLES.index(o["role"]), available)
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
            "suggestions": suggestions, "considered": len(root), "pool": pool, "actual": None}
    if early:  # the tool's best ones in no order, except when it's sure that one beats every other
        good = [n for n in (s["champion"] for s in suggestions) if pool[n]["roles"]][:OPTIONS]
        out["options"] = sorted(good, key=lambda n: (ROLES.index(pool[n]["roles"][0]["role"]), n))
        best = suggestions[0]["champion"]
        out["clear"] = best if best in good and clear_best(pick_confidence(sc, st, root, z)[0]) else None
    if has_actual:
        c = position(sc, first, [*moves, actual], fearless) and (PASS if actual is None else sc.ids([actual])[0])
        pa = wins[c]
        a = {"champion": actual, "win": pa, "cost": float(p.max()) - pa, "rank": int((p > pa + 1e-9).sum()) + 1}
        if c != PASS:
            r, after = with_pick(sc, st, roles, who, c)
            # A pick with no open role the model allows: PENALTY then makes its win% meaningless (search values)
            a |= {"role": ROLES[r], "odd_role": bool(kind == "pick" and a["cost"] > 30)} | parts(sc, after, who, c, r)
        out["actual"] = a
    return out | {"seconds": round(time.time() - t, 1)}


# --- blind review ---------------------------------------------------------------------------------------

def review_file(name):
    path = REVIEW / f"{name}.json"
    return json.loads(path.read_text()) if path.exists() else {}


def unreviewed():
    """Rows of the games whose position still needs an answer: seeing the tool's view of them would spoil it."""
    answers = review_file("answers")
    return [k["game"] for i, k in review_file("key").items() if i not in answers]


def review():
    spec, answers = review_file("positions"), review_file("answers")
    if not spec:
        raise BadRequest("there is no blind review yet: run python -m draft_analysis.analysis.blind_review")
    return {"reasons": spec["reasons"], "positions": [{"id": p["id"], "answered": str(p["id"]) in answers} for p in spec["positions"]]}


def review_position(i):
    p = next((p for p in review_file("positions").get("positions", []) if p["id"] == i), None)
    if p is None:
        raise BadRequest(f"there is no position {i}")
    key, answer = review_file("key")[str(i)], review_file("answers").get(str(i))
    sc = scorer_for(key["game"])
    st = position(sc, p["first"], p["moves"], p["fearless"])
    p |= possible_roles(sc, st.picks["blue"], st.picks["red"])
    for o in p["options"]:  # what else each option could play on this team
        c = sc.ids([o["champion"]])[0]
        o |= {k: v[sc.names[c]] for k, v in possible_roles(sc, st.picks[p["side"]] + [c]).items()}
    # game_row's "game" is the number in the series; its "row" is the key's "game"
    return p | {"answer": answer, "key": key | game_row(key["game"]) if answer else None}


def save_review(i, q):
    p, reasons = review_position(i), review()["reasons"]
    choice, reason, note = q.get("choice"), q.get("reason"), str(q.get("note") or "").strip()
    if p["answer"]:
        raise BadRequest("this position is already answered")
    if choice not in ["either", *(o["champion"] for o in p["options"])]:
        raise BadRequest("choose one of the two champions, or either")
    if reason not in reasons and not (choice == "either" and reason is None):
        raise BadRequest("give a reason")
    if reason == "other" and not note:
        raise BadRequest("say what the other reason is")
    answers = review_file("answers") | {str(i): {"choice": choice, "reason": reason, "note": note}}
    new = REVIEW / "answers.json.new"  # then renamed, so a crash can't lose the earlier answers
    new.write_text(json.dumps(answers, indent=1))
    new.replace(REVIEW / "answers.json")
    return review_position(i)


SAVING = threading.Lock()


def save_review_request(i, q):
    with SAVING:
        return save_review(i, q)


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
        if path == "/api/review":
            return self.answer(review)
        if path.startswith("/api/review/") and path.rsplit("/", 1)[1].isdigit():
            return self.answer(lambda: review_position(int(path.rsplit("/", 1)[1])))
        if path.startswith("/api/game/") and path.rsplit("/", 1)[1].isdigit():
            return self.answer(lambda: one_game(int(path.rsplit("/", 1)[1])))
        if path.startswith("/portraits/"):
            return self.file(DDRAGON, path.removeprefix("/portraits/"), 86400)
        self.file(STATIC, path.lstrip("/") or "index.html")

    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        folder, _, name = self.path.rpartition("/")
        reviewing = folder == "/api/review" and name.isdigit()
        if not (reviewing or self.path == "/api/evaluate") or not self.headers.get("Content-Type", "").startswith("application/json"):
            return self.send(404, b"not found", "text/plain")
        self.answer(lambda: save_review_request(int(name), json.loads(body)) if reviewing else evaluate_request(json.loads(body)))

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
