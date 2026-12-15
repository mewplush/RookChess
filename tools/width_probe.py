"""Deep width probe (W1): where does H384/H512 time go?

Per staged engine (correct cwd per engine!):
 1) Interleaved depth-10 NPS: 3 rounds rotating order, 20 middlegame
    ruler positions, Threads=1. Median ms/pos + ms/knode (per-node cost
    is the H-comparable metric; nodes/pos differ by net/tree).
 2) UCI bench at depths 6/8/10/12: nodes/time/nps/signature per depth.
 3) Static eval timing: UCI `eval` on 200 ruler positions (refresh +
    cp_white cost per position, us).
Run only on an otherwise idle CPU (timings!). Usage: width_probe.py
"""
import statistics
import subprocess
import time
from pathlib import Path

import chess
import chess.engine

ROOT = Path(__file__).resolve().parent.parent
TARGET = Path(r"D:\nnue-data\t7_target_mar.tsv")

ENGINES = [
    ("champ_H256", ROOT / "engines/mix_3src_t80_lr4"),
    ("endpointE_H256", ROOT / "engines/camp_t9b_endpoint"),
    ("B8_H384", ROOT / "engines/camp_b8_h384"),
    ("B7_H512", ROOT / "engines/camp_b7_h512"),
    ("W3_H384e6", ROOT / "engines/camp_w3_h384e6"),
]


def load_fens():
    d10, ev = [], []
    with open(TARGET, encoding="utf-8") as f:
        for i, line in enumerate(f):
            fen = line.split("\t")[0]
            if 3000 <= i < 3020:
                d10.append(fen)
            if i % 60 == 0 and len(ev) < 200:
                ev.append(fen)
    return d10, ev


class RawUci:
    def __init__(self, exe, cwd):
        self.p = subprocess.Popen([str(exe)], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, text=True, bufsize=1,
                                  cwd=str(cwd))
        self.send("uci")
        self.wait_prefix("uciok", 30)
        self.send("setoption name Threads value 1")
        self.send("setoption name Hash value 64")

    def send(self, s):
        self.p.stdin.write(s + "\n")
        self.p.stdin.flush()

    def wait_prefix(self, prefix, timeout=120):
        t0 = time.time()
        last = ""
        while time.time() - t0 < timeout:
            line = self.p.stdout.readline()
            if not line:
                break
            last = line.rstrip()
            if last.startswith(prefix):
                return last
        return last

    def close(self):
        try:
            self.send("quit")
            self.p.wait(timeout=10)
        except Exception:
            self.p.kill()


def depth10_timing(name, folder, fens):
    eng = chess.engine.SimpleEngine.popen_uci(str(folder / "rookchess.exe"), timeout=None, cwd=str(folder))
    eng.configure({"Threads": 1, "Hash": 64})
    nodes = 0
    t0 = time.time()
    for fen in fens:
        info = eng.analyse(chess.Board(fen), chess.engine.Limit(depth=10))
        nodes += info.get("nodes", 0)
    dt = time.time() - t0
    eng.quit()
    return dt / len(fens) * 1000, nodes / len(fens)


def bench_depths(name, folder):
    raw = RawUci(folder / "rookchess.exe", folder)
    out = []
    for d in (6, 8, 10, 12):
        raw.send(f"bench {d}")
        line = raw.wait_prefix("bench depth", timeout=600)
        out.append(line)
    raw.close()
    return out


def eval_timing(name, folder, fens):
    raw = RawUci(folder / "rookchess.exe", folder)
    t0 = time.time()
    for fen in fens:
        raw.send(f"position fen {fen}")
        raw.send("eval")
        raw.wait_prefix("eval ", timeout=30)
    dt = time.time() - t0
    raw.close()
    return dt / len(fens) * 1e6  # us per eval (refresh + cp_white)


def main():
    fens10, fens_ev = load_fens()
    engines = [(n, d) for n, d in ENGINES if (d / "rookchess.exe").exists()]
    print(f"engines: {[n for n, _ in engines]}")
    print(f"depth10 positions: {len(fens10)}  eval positions: {len(fens_ev)}")

    print("\n== interleaved depth10 (3 rounds, rotating order) ==")
    rounds = {n: [] for n, _ in engines}
    nodes_by = {}
    for r in range(3):
        order = engines[r:] + engines[:r]
        for name, folder in order:
            ms, nd = depth10_timing(name, folder, fens10)
            rounds[name].append(ms)
            nodes_by[name] = nd
            print(f"  round{r} {name:18s} {ms:7.1f} ms/pos  nodes/pos={nd:.0f}", flush=True)
    print("-- medians --")
    for name, _ in engines:
        med = statistics.median(rounds[name])
        nd = nodes_by[name]
        print(f"{name:18s} median {med:7.1f} ms/pos  nodes/pos={nd:8.0f}  us/node={med*1000/max(nd,1):.2f}  "
              f"nps={nd/max(med/1000,1e-9):,.0f}  rounds={[f'{x:.0f}' for x in rounds[name]]}", flush=True)

    print("\n== bench by depth ==")
    for name, folder in engines:
        for line in bench_depths(name, folder):
            print(f"{name:18s} {line}", flush=True)

    print("\n== static eval timing (refresh + cp_white, Threads=1) ==")
    for name, folder in engines:
        us = eval_timing(name, folder, fens_ev)
        print(f"{name:18s} {us:8.1f} us/eval", flush=True)
    print("PROBE DONE")


if __name__ == "__main__":
    main()
