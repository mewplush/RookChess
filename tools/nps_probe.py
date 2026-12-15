"""Middlegame NPS probe across H variants (W1): fixed-depth timing.

Uses strided Mar-ruler positions (middlegame mix), Threads=1, depth=10.
Reports ms/position, avg nodes, nps per staged engine folder.
"""
import time
from pathlib import Path

import chess
import chess.engine

ROOT = Path(__file__).resolve().parent.parent
TARGET = Path(r"D:\nnue-data\t7_target_mar.tsv")

ENGINES = [
    ("champion_H256", ROOT / "engines/mix_3src_t80_lr4"),
    ("endpointE_H256", ROOT / "engines/camp_t9b_endpoint"),
    ("camp_b8_H384", ROOT / "engines/camp_b8_h384"),
    ("camp_b7_H512", ROOT / "engines/camp_b7_h512"),
]


def main():
    fens = []
    with open(TARGET, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if 3000 <= i < 3020:
                fens.append(line.split("\t")[0])
    print(f"positions: {len(fens)} depth=10 Threads=1")
    for name, folder in ENGINES:
        exe = folder / "rookchess.exe"
        if not exe.exists():
            print(f"{name}: folder missing, skipped")
            continue
        eng = chess.engine.SimpleEngine.popen_uci(str(exe), timeout=None, cwd=str(folder))
        eng.configure({"Threads": 1, "Hash": 64})
        total_nodes = 0
        t0 = time.time()
        for fen in fens:
            info = eng.analyse(chess.Board(fen), chess.engine.Limit(depth=10))
            total_nodes += info.get("nodes", 0)
        dt = time.time() - t0
        eng.quit()
        print(f"{name:18s} {dt/len(fens)*1000:7.0f} ms/pos  nodes/pos={total_nodes/len(fens):9.0f}  "
              f"nps={total_nodes/max(dt,1e-9):9.0f}")


if __name__ == "__main__":
    main()
