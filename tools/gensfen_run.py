"""Run nodchip gensfen binary via UCI: gensfen depth/loop -> packed .bin.

Usage: gensfen_run.py <loop> <depth> <out_name> [workdir]
Defaults match the F33 pilot / F34 production spec: Threads 4, Hash 1024,
SyzygyPath D:\\nnue\\syzygy. Prints elapsed + records/sec at the end.
"""
import subprocess
import sys
import time
from pathlib import Path

EXE = r"D:\nnue-data\gensfen_pilot\nodchip\stockfish.nnue-gen-sfen-from-original-eval.exe"


def main():
    loop = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    depth = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    out_name = sys.argv[3] if len(sys.argv) > 3 else "pilot.bin"
    work = Path(sys.argv[4]) if len(sys.argv) > 4 else Path(r"D:\nnue-data\gensfen_pilot\run1")
    work.mkdir(parents=True, exist_ok=True)

    proc = subprocess.Popen([EXE], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, bufsize=1, cwd=str(work))
    lines = []

    def send(s):
        print(f">>> {s}", flush=True)
        proc.stdin.write(s + "\n")
        proc.stdin.flush()

    def wait_for(token, timeout):
        t0 = time.time()
        while time.time() - t0 < timeout:
            line = proc.stdout.readline()
            if not line:
                break
            line = line.rstrip()
            lines.append(line)
            if line.strip().startswith(token):
                return True
        return False

    send("uci")
    wait_for("uciok", 60)
    send("setoption name Threads value 4")
    send("setoption name Hash value 1024")
    send(r"setoption name SyzygyPath value D:\nnue\syzygy")
    send("isready")
    wait_for("readyok", 120)
    t0 = time.time()
    send(f"gensfen depth {depth} loop {loop} output_file_name {out_name}")
    ok = wait_for("gensfen finished", 6 * 3600)
    elapsed = time.time() - t0
    send("quit")
    try:
        proc.wait(timeout=30)
    except Exception:
        proc.kill()

    out = work / out_name
    print(f"finished ok={ok} elapsed={elapsed:.1f}s records/s={loop / elapsed:.0f}")
    if out.exists():
        size = out.stat().st_size
        print(f"{out_name} size={size:,} bytes; records={size // 40:,}")
    for l in lines:
        if any(k in l for k in ("gensfen", "loop_max", "search_depth", "error", "Error", "finished")):
            print(l)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
