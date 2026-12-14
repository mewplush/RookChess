"""Build the T7 held-out target set: strided Mar-2018 positions labelled
by SF16 at fixed depth. These positions/labels are NEVER used in training;
they are the MAE ruler for the valley-crossing ladder (lab T7).

Usage: make_target.py [n=12000] [depth=13] [workers=4]
Output: D:\\nnue-data\\t7_target_mar.tsv  (fen \\t sf_best \\t sf_cp_white|mate)
"""
import sys

import chess
import chess.engine
from multiprocessing import Pool

SF16 = r"D:\training_data_nnue\stockfish-windows-x86-64.exe"
MAR = r"D:\nnue-data\lich2018_03_eval.tsv"
OUT = r"D:\nnue-data\t7_target_mar.tsv"

ENG = None
DEPTH = 13


def init_eng(depth):
    global ENG, DEPTH
    DEPTH = depth
    ENG = chess.engine.SimpleEngine.popen_uci(SF16, timeout=None)
    ENG.configure({"Threads": 1, "Hash": 32})


def analyse(fen):
    info = ENG.analyse(chess.Board(fen), chess.engine.Limit(depth=DEPTH))
    sc = info["score"].white()
    pv = info.get("pv") or []
    best = pv[0].uci() if pv else "-"
    return (best, None if sc.is_mate() else sc.score())


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 12000
    depth = int(sys.argv[2]) if len(sys.argv) > 2 else 13
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    fens = []
    stride = 225
    with open(MAR, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i % stride == 0:
                fens.append(line.split("\t")[0])
                if len(fens) >= n:
                    break
    print(f"positions: {len(fens)} depth={depth} workers={workers}", flush=True)
    with Pool(workers, initializer=init_eng, initargs=(depth,)) as pool:
        ref = pool.map(analyse, fens, chunksize=20)
    with open(OUT, "w", encoding="utf-8") as out:
        for fen, (best, cp) in zip(fens, ref):
            out.write(f"{fen}\t{best}\t{'mate' if cp is None else cp}\n")
    print(f"wrote {OUT} ({len(ref)} rows)", flush=True)


if __name__ == "__main__":
    main()
