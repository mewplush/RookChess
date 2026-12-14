"""Held-out MAE/agreement of staged engines vs the T7 target set.

Usage: mae_target.py [--depth 10] [--workers 4] [--engines a=dir,b=dir]
Defaults: champion RKNUE8 + camp_b8_h384 + camp_b7_h512 (if staged).
"""
import argparse
import chess
import chess.engine
from multiprocessing import Pool
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent.parent
TARGET = Path(r"D:\nnue-data\t7_target_mar.tsv")

ENG = None
DEPTH = 10


def init_engine(args):
    global ENG, DEPTH
    exe, cwd, depth = args
    DEPTH = depth
    ENG = chess.engine.SimpleEngine.popen_uci(exe, timeout=None, cwd=cwd)
    ENG.configure({"Threads": 1, "Hash": 32})


def analyse(fen):
    info = ENG.analyse(chess.Board(fen), chess.engine.Limit(depth=DEPTH))
    sc = info["score"].white()
    pv = info.get("pv") or []
    return (pv[0].uci() if pv else None, None if sc.is_mate() else sc.score())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--depth", type=int, default=10)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--engines", default=None)
    args = ap.parse_args()

    rows = [l.rstrip("\n").split("\t") for l in open(TARGET, encoding="utf-8") if l.strip()]
    fens = [r[0] for r in rows]
    ref_best = [r[1] for r in rows]
    ref_cp = [None if r[2] == "mate" else int(r[2]) for r in rows]
    mae_idx = [i for i, cp in enumerate(ref_cp) if cp is not None and abs(cp) <= 1500]
    print(f"target positions: {len(fens)}  MAE-eligible: {len(mae_idx)}  depth={args.depth}", flush=True)

    if args.engines:
        engines = []
        for part in args.engines.split(","):
            name, rel = part.split("=", 1)
            engines.append((name, ROOT / rel))
    else:
        engines = [("champion_RKNUE8", ROOT / "engines/mix_3src_t80_lr4"),
                   ("camp_b8_h384", ROOT / "engines/camp_b8_h384"),
                   ("camp_b7_h512", ROOT / "engines/camp_b7_h512")]
        engines = [(n, d) for n, d in engines if (d / "rookchess.exe").exists()]

    print(f"{'engine':28s} {'agree%':>7s} {'MAE':>7s} {'median':>7s}", flush=True)
    for name, folder in engines:
        exe = str(folder / "rookchess.exe")
        with Pool(args.workers, initializer=init_engine, initargs=((exe, str(folder), args.depth),)) as pool:
            out = pool.map(analyse, fens, chunksize=20)
        agree = sum(1 for (b, _), rb in zip(out, ref_best) if b is not None and b == rb)
        n = sum(1 for b, _ in out if b is not None)
        diffs = [abs(out[i][1] - ref_cp[i]) for i in mae_idx if out[i][1] is not None]
        mae_v = sum(diffs) / len(diffs) if diffs else 0.0
        print(f"{name:28s} {100*agree/max(n,1):7.1f} {mae_v:7.1f} {median(diffs) if diffs else 0:7.0f}", flush=True)


if __name__ == "__main__":
    main()
