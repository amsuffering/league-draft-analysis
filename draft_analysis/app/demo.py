"""The draft page without any game data or installs: one real draft, with the tool's answers saved in demo.json.gz.

The full tool needs large files that aren't in the repo. The page only draws what the server tells it, so saved answers
are enough to step through a draft. Trying other moves needs the full tool, and the page says so. Portraits load from Riot's
Data Dragon, so they need an internet connection. Serving uses only Python's standard library, which is why it doesn't
share server.py's handler: importing that needs every package of the model.

The saved answers don't change with the model. Record them again after changing it or the page's API.

Usage:
    python3 -m draft_analysis.app.demo [--port 8765]     # then open http://localhost:8765
    python -m draft_analysis.app.demo --record 100297    # save another draft: its row in games.parquet. Needs the data, ~20 s
"""
import argparse
import gzip
import json
from functools import cache, partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

STATIC = Path(__file__).with_name("static")
SAVED = Path(__file__).with_name("demo.json.gz")


def key(q):
    return json.dumps(q, sort_keys=True)


def questions(game):
    """What app.js asks while stepping through a real draft (requestKey)."""
    for i in range(len(game["moves"]) + 1):
        q = {"first": game["first"], "moves": game["moves"][:i], "fearless": game["fearless"], "game": game["row"]}
        yield q | {"actual": game["moves"][i]} if i < len(game["moves"]) else q


def record(row):
    from draft_analysis.app import server

    game, catalog = server.one_game(row), server.champions()
    for c in catalog["champions"]:  # straight from Riot, so nothing has to be downloaded first
        c["portrait"] = f"{server.CDN}/cdn/{catalog['version']}/img/champion/{c['portrait'].rsplit('/', 1)[1]}"
    out = {"catalog": catalog | {"demo": row}, "game": game, "answers": {key(q): server.evaluate_request(q) for q in questions(game)}}
    SAVED.write_bytes(gzip.compress(json.dumps(out, separators=(",", ":")).encode(), mtime=0))


@cache
def saved():
    return json.loads(gzip.decompress(SAVED.read_bytes()))


class Handler(SimpleHTTPRequestHandler):
    def reply(self, code, body):
        body = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/api/champions":
            return self.reply(200, saved()["catalog"])
        if self.path.startswith("/api/games"):
            return self.reply(200, {"games": [saved()["game"]]})
        if self.path.startswith("/api/game/"):
            return self.reply(200, saved()["game"])
        super().do_GET()

    def do_POST(self):
        q = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
        answer = saved()["answers"].get(key(q))
        if answer is None:
            return self.reply(400, {"error": "This demo only has the saved draft. Other moves need the full tool and its data."})
        self.reply(200, answer)

    def log_message(self, *args):
        pass


def main():
    parser = argparse.ArgumentParser(description="Step through one saved pro draft, without the data files.")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--record", type=int, metavar="ROW")
    args = parser.parse_args()
    if args.record is not None:
        return record(args.record)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), partial(Handler, directory=str(STATIC)))
    print(f"Open http://localhost:{args.port} (Ctrl+C stops it)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
