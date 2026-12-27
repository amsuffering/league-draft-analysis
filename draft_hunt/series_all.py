"""score.py's same-series check with all pairs. It compares neighbouring rows, so it misses series played while other games ran: 951 of 3,446 split pairs.
Here the games are sorted by series first. Same numbers otherwise, plus the gain over the current term on these pairs (interval over series)."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT), str(ROOT / "data/draft_hunt")]
import score as sc


def same_series(terms, mask=None):
    """terms: {name: draft edge per row of sc.games()}; the first one is the one to compare with."""
    g = sc.games(); y = g.blue_win.to_numpy(float); S = sc.F["series"]; ok = np.isfinite(sc.F["better"]) & (True if mask is None else mask); o = np.lexsort((g.date.to_numpy(), S)); i, j = o[:-1], o[1:]; m = (S[i] == S[j]) & ok[i] & ok[j]; i, j = i[m], j[m]
    turn = np.where(g.blue_team.to_numpy()[i] == g.blue_team.to_numpy()[j], 1, -1); won = np.where(turn == 1, y[j], 1 - y[j]); k = y[i] != won; i, j, turn = i[k], j[k], turn[k]; first = y[i]; sides = (1. - turn)[:, None]; w0 = sc.slopes(sides, first, np.zeros(len(i)))[0]; ref = None
    for nm, d in terms.items():
        x = d[i] - turn * d[j]; w, se = sc.slopes(np.c_[x, sides], first, np.zeros(len(i))); L = sc.loss(first, sides[:, 0] * w0[0] + x); gain = sc.loss(first, sides[:, 0] * w0[0]) - L
        print(f"  all {len(i)} split pairs, {nm}: size x{w[0]:.2f} ± {se[0]:.2f}, log loss gain {gain.mean():+.4f} ± {gain.std() / len(i) ** .5:.4f}" + ("" if ref is None else ", over the first {:+.4f} [{:+.4f}, {:+.4f}]".format((ref - L).mean(), *sc.boot(ref - L, S[i])))); ref = L if ref is None else ref


if __name__ == "__main__":
    load = lambda f: (lambda z: pd.Series(z["d"], index=z["game_id"].astype(str)).reindex(sc.F["game_id"].astype(str)).to_numpy(float))(np.load(f, allow_pickle=True))
    same_series({"current": sc.F["draft"]} | {Path(f).stem: load(f) for f in sys.argv[1:]})
