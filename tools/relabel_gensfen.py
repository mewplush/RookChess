"""F35 smoke: relabel a gensfen sample with SF16 depth13.

Reads gensfen3m.tsv (FEN, depth8_eval_white, result_white), takes every
Nth row up to CAP, labels each position with SF16 @depth13 (mate -> clip
to +-1500 by sign), writes (fen, sf_cp_white, result_white) TSV.
Also prints eval-agreement stats (MAE/depth8-vs-SF13, sign agreement).

Usage: relabel_gensfen.py [stride=100] [cap=30000] [out=path]
"""
import sys
from multiprocessing import Pool
from pathlib import Path

import chess
import chess.engine
import numpy as np

SF16 = r"D:\training_data_nnue\stockfish-windows-x86-64.exe"
SRC = Path(r"D:\nnue-data\gensfen3m.tsv")
OUT = Path(sys.argv[3]) if len(sys.argv) > 3 else Path(r"D:\nnue-data\gensfen_relabel_smoke.tsv")

ENG = None


def init_eng():
    global ENG
    ENG = chess.engine.SimpleEngine.popen_uci(SF16, timeout=None)
    ENG.configure({"Threads": 1, "Hash": 64})


def label(fen):
    info = ENG.analyse(chess.Board(fen), chess.engine.Limit(depth=13))
    sc = info["score"].white()
    if sc.is_mate():
        return 1500 if sc.mate() > 0 else -1500
    return max(-1500, min(1500, sc.score()))


def main():
    stride = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    cap = int(sys.argv[2]) if len(sys.argv) > 2 else 30000
    rows = []
    with open(SRC, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i % stride == 0:
                p = line.rstrip("\n").split("\t")
                if len(p) >= 3:
                    rows.append((p[0], float(p[1]), p[2]))
                    if len(rows) >= cap:
                        break
    print(f"sampled {len(rows)} rows (stride {stride})", flush=True)
    fens = [r[0] for r in rows]
    with Pool(4, initializer=init_eng) as pool:
        labels = pool.map(label, fens, chunksize=20)
    with open(OUT, "w", encoding="utf-8") as f:
        for fen, lab, (_, _, res) in zip(fens, labels, rows):
            f.write(f"{fen}\t{lab}\t{res}\n")
    d8 = np.clip(np.array([r[1] for r in rows]), -1500, 1500)
    sf = np.array(labels, dtype=float)
    mae = float(np.abs(d8 - sf).mean())
    sign_agree = float((np.sign(d8) == np.sign(sf)).mean())
    corr = float(np.corrcoef(d8, sf)[0, 1])
    print(f"depth8-vs-SF13: MAE={mae:.1f}cp sign_agree={sign_agree:.3f} corr={corr:.3f}")
    print(f"wrote {OUT} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
