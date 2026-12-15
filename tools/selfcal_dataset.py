"""K6b: fit eval calibration on ENGINE SELF-PLAY results, rescale net.

Plays E-vs-E games (movetime 20ms), records search score (White POV cp)
per ply from move 8, fits logistic P(result) per output bucket
(piece-count groups), derives per-bucket output scale factors
s_b = a_b / a_ref (a_ref = ln(10)/400 per cp), writes rescaled net:
l2_bias[b], l2[b], psqt[:,b] multiplied by s_b (exact output scaling
in the file; psq_diff enters the same numerator).

Usage: selfcal_dataset.py [games=300] [out=nets/camp_e2_scaled.bin]
"""
import struct
import sys
from multiprocessing import Pool
from pathlib import Path

import chess
import chess.engine
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from interp_net import MAGIC, load_net  # noqa: E402
from rookmatch2 import OPENINGS  # noqa: E402

ENGDIR = ROOT / "engines/camp_t9b_endpoint"
BASE_NET = ROOT / "nets/camp_t9b_endpoint.bin"


def play_games(seeds):
    eng = chess.engine.SimpleEngine.popen_uci(str(ENGDIR / "rookchess.exe"), timeout=None, cwd=str(ENGDIR))
    eng.configure({"Threads": 1, "Hash": 64})
    out = []
    for gi, seed in enumerate(seeds):
        board = chess.Board()
        opening = OPENINGS[seed % len(OPENINGS)]
        for uci in opening.split():
            try:
                board.push_uci(uci)
            except Exception:
                break
        recs = []
        ply = 0
        while not board.is_game_over() and ply < 300:
            info = eng.analyse(board, chess.engine.Limit(time=0.02))
            pv = info.get("pv") or []
            if not pv:
                break
            sc = info["score"].white()
            cp = None if sc.is_mate() else sc.score()
            if ply >= 8 and cp is not None and abs(cp) <= 2000:
                pieces = len(board.piece_map())
                recs.append((float(cp), pieces))
            board.push(pv[0])
            ply += 1
        res = board.result()
        rw = 1.0 if res == "1-0" else (0.0 if res == "0-1" else 0.5)
        for cp, pieces in recs:
            out.append((cp, pieces, rw))
    eng.quit()
    return out


def fit_logistic(x, y):
    xs = x / 1000.0
    X = np.column_stack([xs, np.ones_like(xs)])
    beta = np.array([1.0, 0.0])
    for _ in range(60):
        z = X @ beta
        p = 1 / (1 + np.exp(-np.clip(z, -30, 30)))
        W = p * (1 - p) + 1e-9
        grad = X.T @ (y - p)
        H = (X.T * W) @ X + 1e-9 * np.eye(2)
        step = np.linalg.solve(H, grad)
        beta = beta + step
        if np.max(np.abs(step)) < 1e-10:
            break
    return beta[0] / 1000.0, beta[1]


def main():
    ngames = int(sys.argv[1]) if len(sys.argv) > 1 else 300
    out_path = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "nets/camp_e2_scaled.bin"
    chunks = [list(range(i, ngames, 4)) for i in range(4)]
    with Pool(4) as pool:
        parts = pool.map(play_games, chunks)
    data = [r for part in parts for r in part]
    print(f"recorded positions: {len(data)} from {ngames} games")
    cp = np.array([d[0] for d in data])
    pieces = np.array([d[1] for d in data])
    y = np.array([d[2] for d in data])
    a_ref = np.log(10) / 400.0

    scales = []
    a_all, b_all = fit_logistic(cp, y)
    print(f"overall: a={a_all:.6f} (a_ref={a_ref:.6f}) scale={a_all/a_ref:.3f} bias={b_all:.3f}")
    for b in range(8):
        lo, hi = 2 + 4 * b, 5 + 4 * b
        m = (pieces >= lo) & (pieces <= hi)
        if m.sum() < 300:
            print(f"bucket{b} pieces{lo}-{hi}: n={m.sum()} too small, scale=1")
            scales.append(1.0)
            continue
        a, bias = fit_logistic(cp[m], y[m])
        s = a / a_ref
        scales.append(s)
        print(f"bucket{b} pieces{lo}-{hi}: n={int(m.sum())} a={a:.6f} scale={s:.3f} bias={bias:.3f}")

    hdr, tensors = load_net(str(BASE_NET))
    inputs, h, l2, ob, qa, qb, l2s, l3 = hdr
    names = ["ft_bias", "ft", "l1_bias", "l1", "l3_bias", "l3", "l2_bias", "l2", "psqt"]
    t = {n: list(v) for n, (_, v) in zip(names, tensors)}
    for b in range(8):
        s = scales[b]
        t["l2_bias"][b] = round(t["l2_bias"][b] * s)
        for m in range(l3):
            t["l2"][b * l3 + m] = round(t["l2"][b * l3 + m] * s)
        for f in range(inputs):
            idx = f * ob + b
            t["psqt"][idx] = round(t["psqt"][idx] * s)
    with open(out_path, "wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<8I", *hdr))
        for name in names:
            kind = tensors[names.index(name)][0]
            f.write(struct.pack(f"<{len(t[name])}{kind}", *t[name]))
    print(f"wrote scaled net -> {out_path} scales={[round(s,3) for s in scales]}")


if __name__ == "__main__":
    main()
