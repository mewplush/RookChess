"""Idle A/B bench: old exe vs AVX2 exe (same net), interleaved rounds.

Usage: avx_ab.py <label=dir> <label=dir> [...]
For each engine folder: UCI bench at depth 8 and 10, 3 interleaved
rounds (rotating order). Reports median time per bench depth.
Bench nodes/signature must match within each pair (behavior check).
"""
import statistics
import subprocess
import sys
import time
from pathlib import Path


def bench(folder, depth):
    p = subprocess.Popen([str(Path(folder) / "rookchess.exe")], stdin=subprocess.PIPE,
                         stdout=subprocess.PIPE, text=True, bufsize=1, cwd=str(folder))
    p.stdin.write("uci\n")
    p.stdin.flush()
    while True:
        if p.stdout.readline().startswith("uciok"):
            break
    p.stdin.write("setoption name Threads value 1\nsetoption name Hash value 64\n")
    p.stdin.flush()
    p.stdin.write(f"bench {depth}\n")
    p.stdin.flush()
    t0 = time.time()
    line = ""
    while time.time() - t0 < 600:
        line = p.stdout.readline().rstrip()
        if line.startswith("bench depth"):
            break
    p.stdin.write("quit\n")
    p.stdin.flush()
    try:
        p.wait(timeout=10)
    except Exception:
        p.kill()
    return line


def parse(line):
    # bench depth D nodes N signature S time T ms nps R
    parts = line.split()
    d = {parts[i]: parts[i + 1] for i in range(1, len(parts) - 1, 2)}
    return int(d["nodes"]), d["signature"], int(d["time"])


def main():
    pairs = []
    for a in sys.argv[1:]:
        label, folder = a.split("=", 1)
        pairs.append((label, Path(folder)))
    times = {n: {8: [], 10: []} for n, _ in pairs}
    sigs = {}
    for r in range(3):
        order = pairs[r % len(pairs):] + pairs[:r % len(pairs)]
        for name, folder in order:
            for depth in (8, 10):
                nodes, sig, ms = parse(bench(folder, depth))
                times[name][depth].append(ms)
                sigs.setdefault((name, depth), (nodes, sig))
                print(f"round{r} {name:14s} depth{depth} nodes={nodes} sig={sig} time={ms}ms", flush=True)
    print("\n== medians (ms) ==")
    for name, _ in pairs:
        for depth in (8, 10):
            med = statistics.median(times[name][depth])
            nodes, sig = sigs[(name, depth)]
            print(f"{name:14s} depth{depth} median={med:.0f}ms nodes={nodes} sig={sig} nps={nodes/max(med/1000,1e-9):,.0f}")
    print("AB DONE")


if __name__ == "__main__":
    main()
