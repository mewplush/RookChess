"""F35: relabel gensfen positions with SF16 depth13.

Reads gensfen3m.tsv (FEN, depth8_eval_white, result_white), takes every
Nth row up to CAP, labels each position with SF16 @depth13 (mate -> clip
to +-1500 by sign), writes (fen, sf_cp_white, result_white) TSV.
Also prints eval-agreement stats (MAE/depth8-vs-SF13, sign agreement).

Resumable: if the output file exists, valid complete rows are kept and
labelling continues from there (stride must match; partial last line is
truncated). Progress line + ETA every 2000 positions.

Usage: relabel_gensfen.py [stride=100] [cap=30000] [out=path]
"""
import sys
import time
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


def resume_count(path):
    """Number of complete lines already written; truncates a torn last line."""
    if not path.exists():
        return 0
    with open(path, "rb+") as f:
        data = f.read()
        if data and not data.endswith(b"\n"):
            cut = data.rfind(b"\n")
            f.truncate(cut + 1 if cut >= 0 else 0)
            data = data[: cut + 1] if cut >= 0 else b""
    return data.count(b"\n")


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

    done = resume_count(OUT)
    if done > len(rows):
        raise SystemExit(f"output has {done} rows > cap {len(rows)}; refusing to append")
    todo = rows[done:]
    print(f"resume: {done} rows already in {OUT.name}, {len(todo)} to label", flush=True)

    t0 = time.time()
    mode = "a" if done else "w"
    with open(OUT, mode, encoding="utf-8") as f, Pool(4, initializer=init_eng) as pool:
        for k, lab in enumerate(pool.imap(label, [r[0] for r in todo], chunksize=20), 1):
            fen, _, res = todo[k - 1]
            f.write(f"{fen}\t{lab}\t{res}\n")
            if k % 2000 == 0:
                f.flush()
                el = time.time() - t0
                rate = k / el
                eta = (len(todo) - k) / rate / 3600 if rate else 0.0
                print(f"{done + k}/{len(rows)}  {rate:.1f} pos/s  ETA {eta:.1f}h", flush=True)
        f.flush()

    # Agreement stats over the full output vs source depth8 evals.
    d8, sf = [], []
    with open(SRC, encoding="utf-8") as fs, open(OUT, encoding="utf-8") as fo:
        for ls, lo in zip(fs, fo):
            p = ls.rstrip("\n").split("\t")
            q = lo.rstrip("\n").split("\t")
            if len(p) >= 3 and len(q) >= 3:
                d8.append(float(p[1]))
                sf.append(float(q[1]))
    d8 = np.clip(np.array(d8), -1500, 1500)
    sf = np.array(sf, dtype=float)
    mae = float(np.abs(d8 - sf).mean())
    sign_agree = float((np.sign(d8) == np.sign(sf)).mean())
    corr = float(np.corrcoef(d8, sf)[0, 1])
    print(f"depth8-vs-SF13: MAE={mae:.1f}cp sign_agree={sign_agree:.3f} corr={corr:.3f}")
    print(f"wrote {OUT} ({len(d8)} rows)")


if __name__ == "__main__":
    main()
