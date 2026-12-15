"""K6c (corrected): slope-ratio calibration on engine self-play positions.

Stage21 bug: fitted per-position score->result slope against the Elo
logit reference (ln10/400) and shrank output 12x. That reference is for
per-GAME strength differences, not per-position scores (diluted by
remaining-game randomness). Correct target: match SF cp SCALE.
Procedure: play E-vs-E games recording (fen, engine cp_white, pieces,
result); label same positions with SF16 depth13; fit logistic slopes
a_eng and a_sf (same positions/outcomes); per-bucket rescale factor
s_b = a_eng_b / a_sf_b (multiply output tensors for bucket b by s_b
=> engine cp expressed in SF cp units). Write scaled net + print fits.

Usage: selfcal2.py [games=200] [out=nets/camp_e2_scaled2.bin]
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
SF16 = r"D:\training_data_nnue\stockfish-windows-x86-64.exe"

ENG = None


def init_eng(exe_cwd):
    global ENG
    exe, cwd = exe_cwd
    ENG = chess.engine.SimpleEngine.popen_uci(exe, timeout=None, cwd=cwd)
    ENG.configure({"Threads": 1, "Hash": 64})


def play_games(seeds):
    eng = ENG
    out = []
    for seed in seeds:
        board = chess.Board()
        for uci in OPENINGS[seed % len(OPENINGS)].split():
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
            if sc.is_mate():
                cp = 2000.0 if sc.mate() > 0 else -2000.0
            else:
                cp = float(sc.score())
            if ply >= 8:
                recs.append((board.fen(), cp, len(board.piece_map())))
            board.push(pv[0])
            ply += 1
        res = board.result()
        rw = 1.0 if res == "1-0" else (0.0 if res == "0-1" else 0.5)
        for fen, cp, pieces in recs:
            out.append((fen, cp, pieces, rw))
    return out


def sf_label(fen):
    info = ENG.analyse(chess.Board(fen), chess.engine.Limit(depth=13))
    sc = info["score"].white()
    if sc.is_mate():
        return None
    return float(sc.score())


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
    ngames = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    out_path = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "nets/camp_e2_scaled2.bin"
    chunks = [list(range(i, ngames, 4)) for i in range(4)]
    with Pool(4, initializer=init_eng, initargs=((str(ENGDIR / "rookchess.exe"), str(ENGDIR)),)) as pool:
        parts = pool.map(play_games, chunks)
    data = [r for part in parts for r in part]
    print(f"recorded positions: {len(data)} from {ngames} games", flush=True)

    uniq = {fen: None for fen, *_ in data}
    fens = list(uniq)
    with Pool(4, initializer=init_eng, initargs=((SF16, None),)) as pool:
        sfvals = pool.map(sf_label, fens, chunksize=20)
    sf_of = dict(zip(fens, sfvals))

    rows = []
    for fen, cp, pieces, rw in data:
        sf = sf_of[fen]
        if sf is None or abs(sf) > 2000 or abs(cp) > 2000:
            continue
        rows.append((cp, sf, pieces, rw))
    print(f"usable (SF non-mate): {len(rows)}", flush=True)
    cp_e = np.array([r[0] for r in rows])
    cp_s = np.array([r[1] for r in rows])
    pieces = np.array([r[2] for r in rows])
    y = np.array([r[3] for r in rows])

    a_e, _ = fit_logistic(cp_e, y)
    a_s, _ = fit_logistic(cp_s, y)
    print(f"overall: a_engine={a_e:.6f} a_sf={a_s:.6f} ratio={a_e/a_s:.3f}")
    scales = []
    for b in range(8):
        lo, hi = 2 + 4 * b, 5 + 4 * b
        m = (pieces >= lo) & (pieces <= hi)
        if m.sum() < 300:
            print(f"bucket{b}: n={int(m.sum())} too small, scale=1")
            scales.append(1.0)
            continue
        ae, _ = fit_logistic(cp_e[m], y[m])
        asf, _ = fit_logistic(cp_s[m], y[m])
        s = float(np.clip(ae / asf, 0.5, 2.0)) if asf != 0 else 1.0
        scales.append(s)
        print(f"bucket{b} pieces{lo}-{hi}: n={int(m.sum())} a_eng={ae:.6f} a_sf={asf:.6f} scale={s:.3f}")

    hdr, tensors = load_net(str(BASE_NET))
    inputs, h, l2, ob, qa, qb, l2s, l3 = hdr
    names = ["ft_bias", "ft", "l1_bias", "l1", "l3_bias", "l3", "l2_bias", "l2", "psqt"]
    t = {n: list(v) for n, (_, v) in zip(names, tensors)}
    for b in range(8):
        s = scales[b]
        t["l2_bias"][b] = round(t["l2_bias"][b] * s)
        for mm in range(l3):
            t["l2"][b * l3 + mm] = round(t["l2"][b * l3 + mm] * s)
        for fidx in range(inputs):
            idx = fidx * ob + b
            t["psqt"][idx] = round(t["psqt"][idx] * s)
    with open(out_path, "wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<8I", *hdr))
        for name in names:
            kind = tensors[names.index(name)][0]
            f.write(struct.pack(f"<{len(t[name])}{kind}", *t[name]))
    print(f"wrote scaled2 net -> {out_path} scales={[round(s,3) for s in scales]}")


if __name__ == "__main__":
    main()
