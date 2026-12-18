"""RKENG2 vs old-engine SPRT via cutechess-cli (F38 resolver run).

Why cutechess: our rookmatch2 SPRT at ~400 games is all noise (CI ~+-25 Elo).
cutechess adds pentanomial SPRT statistics, resign/draw adjudication and
Syzygy adjudication, which ends decided games early and tightens the CI
per hour played. Same engines/net as the rookmatch SPRTs (rkeng2_test folder:
rkeng2.exe vs rkeng-old.exe, shared RKNUE9 nnue.bin, Hash 64, Threads 1).

Usage:
  python tools/cutechess_rkeng2.py --smoke          # 2 quick games, sanity
  python tools/cutechess_rkeng2.py --rounds 2500    # full SPRT (max 5000 games)

Time control: tc=1/0.02 == 1 move per 20 ms (movetime 20 equivalent).
"""
import argparse
import subprocess
import sys
from pathlib import Path

CLI_CANDIDATES = [
    Path(r"C:\Program Files (x86)\Cute Chess\cutechess-cli.exe"),
    Path(r"D:\cutechess\cutechess-cli.exe"),
]
TESTDIR = Path(r"C:\Users\Pc-Ryzen3\AppData\Local\Temp\opencode\rkeng2_test")
REPO = Path(__file__).resolve().parent.parent
OPENINGS = REPO / "openings.epd"
TB_PATH = Path(r"D:\RKENG2\syzygy")


def find_cli() -> Path:
    for p in CLI_CANDIDATES:
        if p.exists():
            return p
    sys.exit(f"cutechess-cli not found in {CLI_CANDIDATES}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=2500, help="opening pairs (games = 2*rounds)")
    ap.add_argument("--seed", type=int, default=99, help="opening random seed (-srand)")
    ap.add_argument("--parallel", type=int, default=4)
    ap.add_argument("--tc", default="1/0.02", help="cutechess tc, moves/seconds")
    ap.add_argument("--smoke", action="store_true", help="2 games from startpos, no SPRT")
    ap.add_argument("--pgn", default="", help="optional: save games PGN to this path")
    args = ap.parse_args()

    if not (TESTDIR / "rkeng2.exe").exists() or not (TESTDIR / "rkeng-old.exe").exists():
        sys.exit(f"engines missing in {TESTDIR} (rkeng2.exe / rkeng-old.exe)")

    argv = [
        str(find_cli()),
        "-engine", f"name=rkeng2 cmd=rkeng2.exe dir={TESTDIR} option.Hash=64 option.Threads=1",
        "-engine", f"name=old cmd=rkeng-old.exe dir={TESTDIR} option.Hash=64 option.Threads=1",
        "-each", f"tc={args.tc}",
        "-resign", "movecount=3", "score=600", "twosided=true",
        "-draw", "movenumber=40", "movecount=8", "score=8",
        "-concurrency", str(args.parallel),
    ]
    if TB_PATH.exists():
        argv += ["-tb", str(TB_PATH), "-tbpieces", "5"]
    if args.pgn:
        argv += ["-pgnout", args.pgn]
    if args.smoke:
        argv += ["-games", "2", "-rounds", "1"]
    else:
        if not OPENINGS.exists():
            sys.exit(f"openings file missing: {OPENINGS}")
        argv += [
            "-openings", f"file={OPENINGS} format=epd order=random",
            "-srand", str(args.seed),
            "-games", "2",
            "-rounds", str(args.rounds),
            "-sprt", "elo0=0", "elo1=10", "alpha=0.05", "beta=0.05",
            "-ratinginterval", "200",
        ]

    print(" ".join(f'"{a}"' if " " in a else a for a in argv), flush=True)
    proc = subprocess.run(argv)
    print(f"cutechess exit code: {proc.returncode}", flush=True)
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())
