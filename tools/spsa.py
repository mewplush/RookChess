#!/usr/bin/env python3
"""SPSA tuning for the RookChess search parameters.

The engine exposes every search constant through one UCI string option:

    setoption name Params value lmr_base=0.75,rfp_margin=85,...

This script runs simultaneous-perturbation stochastic approximation on those
knobs. Each iteration builds theta+c*Delta and theta-c*Delta, plays the same
openings with both (colour-reversed pairs, so a colour bias cancels), and moves
theta along the measured score difference. All state is checkpointed so a run
can be interrupted and resumed.

Examples:
  python tools/spsa.py --iters 60 --games 80            # curated 14 knobs
  python tools/spsa.py --tune all --iters 100 --games 120
  python tools/spsa.py --resume logs/spsa_<ts>.json --iters 20
"""
import argparse
import json
import math
import random
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MATCH = HERE / "rookmatch2.py"

# name, default, min, max, perturbation step, integer?
ALL = [
    ("razor_depth",          2,    0,    10,    1,    True),
    ("razor_margin",         300,  0,    1000,  40,   True),
    ("rfp_depth",            8,    0,    20,    1,    True),
    ("rfp_margin",           85,   0,    500,   12,   True),
    ("nmp_min_depth",        3,    1,    10,    1,    True),
    ("nmp_base_red",         3,    0,    10,    1,    True),
    ("nmp_depth_div",        3,    1,    10,    1,    True),
    ("nmp_eval_div",         200,  10,   1000,  30,   True),
    ("nmp_eval_max",         2,    0,    10,    1,    True),
    ("iir_min_depth",        4,    1,    20,    1,    True),
    ("lmp_base",             3,    0,    20,    1,    True),
    ("lmp_depth",            7,    1,    20,    1,    True),
    ("lmp_improving_div",    2,    1,    10,    1,    True),
    ("futility_depth",       6,    1,    20,    1,    True),
    ("futility_base",        90,   0,    500,   15,   True),
    ("futility_slope",       90,   0,    500,   15,   True),
    ("see_quiet_depth",      8,    0,    20,    1,    True),
    ("see_quiet_margin",     25,   0,    300,   8,    True),
    ("see_capture_depth",    6,    0,    20,    1,    True),
    ("see_capture_margin",   80,   0,    500,   15,   True),
    ("singular_min_depth",   8,    1,    30,    1,    True),
    ("singular_depth_margin", 3,   0,    10,    1,    True),
    ("singular_margin",      2,    0,    10,    1,    True),
    ("singular_multi_margin", 25,  0,    200,   8,    True),
    ("lmr_base",             0.75, 0.30, 2.00,  0.15, False),
    ("lmr_div",              2.25, 1.00, 5.00,  0.35, False),
    ("lmr_pv",               1,    0,    4,     1,    True),
    ("lmr_improving",        1,    0,    4,     1,    True),
    ("lmr_check",            1,    0,    4,     1,    True),
    ("lmr_hist_div",         8192, 1024, 32768, 1024, True),
    ("qs_futility",          200,  0,    1000,  30,   True),
    ("aspiration_delta",     18,   5,    100,   4,    True),
    ("aspiration_max",       300,  50,   2000,  50,   True),
    ("aspiration_grow",      2,    1,    10,    1,    True),
    ("aspiration_grow_add",  4,    0,    20,    1,    True),
    ("falling_margin",       30,   0,    200,   8,    True),
]

# Parameters that have historically mattered most; tuning all 36 at once needs
# far more games per iteration than we can afford on 4 cores.
CURATED = [
    "lmr_base", "lmr_div", "rfp_margin", "razor_margin", "nmp_base_red",
    "nmp_eval_div", "futility_base", "futility_slope", "aspiration_delta",
    "aspiration_max", "see_quiet_margin", "lmp_base",
    "singular_multi_margin", "qs_futility",
]

BY_NAME = {p[0]: p for p in ALL}
WDL = re.compile(r"W-D-L (\d+)-(\d+)-(\d+)\s+score\s+([0-9.]+)%")


def fmt(name, value):
    p = BY_NAME[name]
    return str(int(round(value))) if p[5] else f"{value:.3f}"


def spec(values):
    return ",".join(f"{n}={fmt(n, v)}" for n, v in values.items())


def clamp(name, value):
    p = BY_NAME[name]
    v = round(value) if p[5] else value
    return min(p[3], max(p[2], v))


def play(exe, cwd, plus, minus, games, openings, movetime, workers, seed):
    cmd = [
        sys.executable, str(MATCH),
        "--a", exe, "--b", exe, "--cwd-a", cwd, "--cwd-b", cwd,
        "--games", str(games), "--movetime", str(movetime),
        "--openings", str(openings), "--workers", str(workers),
        "--seed", str(seed), "--no-fens",
        "--a-opt", f"Params={spec(plus)}",
        "--b-opt", f"Params={spec(minus)}",
    ]
    out = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
    text = out.stdout + out.stderr
    m = WDL.search(text)
    if not m:
        raise SystemExit("could not parse match output:\n" + text[-3000:])
    w, d, l = (int(m.group(i)) for i in (1, 2, 3))
    n = w + d + l
    if n == 0:
        raise SystemExit("match played no games:\n" + text[-3000:])
    return (w + 0.5 * d) / n, text


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exe", default=str(ROOT / "engines" / "mix_t80" / "rookchess.exe"))
    ap.add_argument("--cwd", default=str(ROOT / "engines" / "mix_t80"))
    ap.add_argument("--movetime", type=int, default=20)
    ap.add_argument("--games", type=int, default=80, help="games per SPSA iteration")
    ap.add_argument("--iters", type=int, default=60)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--openings", type=int, default=200)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--tune", default="curated", help="'curated', 'all', or comma list")
    ap.add_argument("--out", default=None, help="state/log prefix")
    ap.add_argument("--resume", default=None, help="resume from a saved state json")
    ap.add_argument("--indices", default=None, help="comma list of iteration numbers to run")
    args = ap.parse_args()

    if args.tune == "all":
        names = [p[0] for p in ALL]
    elif args.tune == "curated":
        names = list(CURATED)
    else:
        names = [s.strip() for s in args.tune.split(",") if s.strip()]
    for n in names:
        if n not in BY_NAME:
            raise SystemExit(f"unknown parameter: {n}")

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    prefix = Path(args.out) if args.out else ROOT / "logs" / f"spsa_{stamp}"
    prefix.parent.mkdir(parents=True, exist_ok=True)

    if args.resume:
        state = json.loads(Path(args.resume).read_text(encoding="utf-8"))
        theta = {k: float(v) for k, v in state["theta"].items()}
        avg = {k: float(v) for k, v in state["avg"].items()}
        start = state["iteration"] + 1
        history = state["history"]
        names = state["names"]
    else:
        theta = {n: float(BY_NAME[n][1]) for n in names}
        avg = dict(theta)
        start = 0
        history = []

    todo = None
    if args.indices:
        todo = {int(x) for x in args.indices.split(",")}

    log_path = prefix.with_suffix(".log")
    log = open(log_path, "a", encoding="utf-8")

    def emit(msg):
        print(msg, flush=True)
        log.write(msg + "\n")
        log.flush()

    emit(f"SPSA start {stamp}  exe {args.exe}")
    emit(f"knobs {len(names)}: {', '.join(names)}")
    emit(f"games/iter {args.games}  iters {args.iters}  movetime {args.movetime} ms")

    for it in range(start, start + args.iters):
        if todo is not None and it not in todo:
            continue
        rng = random.Random(args.seed * 100003 + it)
        delta = {n: rng.choice((-1.0, 1.0)) for n in names}
        # Perturbation shrinks slowly so late iterations fine-tune.
        cscale = 1.0 / (1.0 + it / 80.0)
        plus = {}
        minus = {}
        for n in names:
            step = BY_NAME[n][4] * cscale
            plus[n] = clamp(n, theta[n] + step * delta[n])
            minus[n] = clamp(n, theta[n] - step * delta[n])
            if plus[n] == minus[n]:  # quantization collapsed the pair
                d = step if plus[n] + step <= BY_NAME[n][4] else -step
                plus[n] = clamp(n, plus[n] + d)
                minus[n] = clamp(n, minus[n] - d)
        if all(abs(plus[n] - minus[n]) < 1e-12 for n in names):
            emit(f"iter {it}: perturbations collapsed, skipping")
            continue

        t0 = time.time()
        score, text = play(args.exe, args.cwd, plus, minus, args.games,
                           args.openings, args.movetime, args.workers,
                           args.seed * 7919 + it)
        dt = time.time() - t0
        # gradient_i = dJ / (2 c_i Delta_i), with c_i = |plus-minus|/2.
        grad = {}
        for n in names:
            c = abs(plus[n] - minus[n]) / 2.0
            grad[n] = 0.0 if c <= 0 else (score - 0.5) / (2.0 * c * delta[n])
            grad[n] = max(-4.0, min(4.0, grad[n]))

        # Gain: a fraction of the step, decaying with iteration.
        gain = 0.55 / (1.0 + it / 30.0)
        for n in names:
            theta[n] = clamp(n, theta[n] + gain * BY_NAME[n][4] * grad[n])
        for n in names:
            avg[n] = 0.85 * avg[n] + 0.15 * theta[n]

        rec = {
            "iteration": it,
            "score": round(score, 4),
            "elo": round(-400.0 * math.log10(1.0 / score - 1.0), 2) if 0 < score < 1 else None,
            "seconds": round(dt, 1),
            "plus": {n: plus[n] for n in names},
            "minus": {n: minus[n] for n in names},
            "theta": {n: theta[n] for n in names},
            "avg": {n: avg[n] for n in names},
            "grad": {n: round(g, 3) for n, g in grad.items()},
        }
        history.append(rec)
        state = {"iteration": it, "names": names, "theta": theta, "avg": avg,
                 "history": history, "exe": args.exe}
        prefix.with_suffix(".json").write_text(json.dumps(state, indent=1), encoding="utf-8")
        emit(f"iter {it:3d}  score {score*100:5.1f}%  ({dt:5.0f}s)  "
             f"theta+: {spec(plus)}")
        emit(f"           theta-: {spec(minus)}")
        emit(f"           grad:   " + ", ".join(f"{n} {grad[n]:+.2f}" for n in names))

    emit(f"done. state {prefix.with_suffix('.json')}  log {log_path}")


if __name__ == "__main__":
    main()
