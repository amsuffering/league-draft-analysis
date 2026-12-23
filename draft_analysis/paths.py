import hashlib
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
RAW_OE_DIR = DATA_DIR / "raw" / "oracles_elixir"
PROCESSED_DIR = DATA_DIR / "processed"


def versioned(name):
    """Cache folder data/<name>/<hash of games.parquet>. Cached fits and walk-forward runs index games by row and
    champion states by position, so after an ingest changes games.parquet they are misaligned, not just old.
    A new hash means they're rebuilt; the old folder stays until you delete it."""
    games = PROCESSED_DIR / "games.parquet"
    return DATA_DIR / name / (hashlib.sha256(games.read_bytes()).hexdigest()[:10] if games.exists() else "no-games")
