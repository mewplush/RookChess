"""D29 threads scaling probe: bench depth10 at Threads 1/2/4 (interleaved).

Engine folder from argv[1] (default camp_t9b_endpoint). 3 rounds rotating
thread counts; reports median time/nodes/nps per thread count.
"""
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FOLDER = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "engines/camp_t9b_endpoint"


def bench(threads, depth=10):
    p = subprocess.Popen([str(FOLDER / "rookchess.exe")], stdin=subprocess.PIPE,
                         stdout=subprocess.PIPE, text=True, bufsize=1, cwd=str(FOLDER))
    def send(s):
        p.stdin.write(s + "\n"); p.stdin.flush()
    send("uci")
    while True:
        if p.stdout.readline().startswith("uciok"):
            break
    send(f"setoption name Threads value {threads}")
    send("setoption name Hash value 64")
    send(f"bench {depth}")
    t0 = time.time()
    line = ""
    while time.time() - t0 < 600:
        line = p.stdout.readline().rstrip()
        if line.startswith("bench depth"):
            break
    send("quit")
    try:
        p.wait(timeout=10)
    except Exception:
        p.kill()
    parts = line.split()
    d = {parts[i]: parts[i + 1] for i in range(1, len(parts) - 1, 2)}
    return int(d["nodes"]), int(d["time"])


def main():
    times = {t: [] for t in (1, 2, 4)}
    nodes = {}
    for r in range(3):
        order = [1, 2, 4][r:] + [1, 2, 4][:r]
        for t in order:
            n, ms = bench(t)
            times[t].append(ms)
            nodes[t] = n
            print(f"round{r} Threads={t} nodes={n} time={ms}ms nps={n/max(ms/1000,1e-9):,.0f}", flush=True)
    print("\n== medians ==")
    base_nps = None
    for t in (1, 2, 4):
        med = statistics.median(times[t])
        nps = nodes[t] / max(med / 1000, 1e-9)
        if base_nps is None:
            base_nps = nps
        print(f"Threads={t} median={med:.0f}ms nodes={nodes[t]} nps={nps:,.0f} scaling={nps/base_nps:.2f}x")


if __name__ == "__main__":
    main()
