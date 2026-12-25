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
    # RKENG2/F38 atomics (engine defaults in src/search.rs params).
    ("probcut_margin",       242,  0,    600,   20,   True),
    ("probcut_improving",    66,   0,    300,   10,   True),
    ("probcut_check_margin", 413,  0,    800,   30,   True),
    ("lmr_capture_div",      2,    1,    8,     1,    True),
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
    return min(p[3], max(p[2], value))


def clamp_soft(name, value):
    """Clamp to the knob range and to a +/-25% trust region around its default."""
    p = BY_NAME[name]
    span = p[3] - p[2]
    return min(min(p[3], p[1] + 0.25 * span), max(max(p[2], p[1] - 0.25 * span), value))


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
    # Central exe (per-dir exe copies deleted 2026-12-19); cwd = bot's net dir.
    ap.add_argument("--exe", default=str(ROOT / "engines" / "_central" / "rookchess.exe"))
    ap.add_argument("--cwd", default=str(ROOT / "engines" / "RKNUE9"))
    ap.add_argument("--movetime", type=int, default=20)
    ap.add_argument("--games", type=int, default=240, help="games per SPSA iteration")
    ap.add_argument("--iters", type=int, default=24)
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
            plus[n] = clamp_soft(n, theta[n] + step * delta[n])
            minus[n] = clamp_soft(n, theta[n] - step * delta[n])
            if fmt(n, plus[n]) == fmt(n, minus[n]):
                d = step if plus[n] + step <= BY_NAME[n][3] else -step
                plus[n] = clamp_soft(n, plus[n] + d)
                minus[n] = clamp_soft(n, minus[n] - d)
        if all(fmt(n, plus[n]) == fmt(n, minus[n]) for n in names):
            emit(f"iter {it}: perturbations collapsed, skipping")
            continue

        t0 = time.time()
        score, text = play(args.exe, args.cwd, plus, minus, args.games,
                           args.openings, args.movetime, args.workers,
                           args.seed * 7919 + it)
        dt = time.time() - t0
        # Sign-SPSA. With a few hundred games per iteration the gradient
        # magnitude is mostly noise, but the paired score difference is still a
        # usable vote for the direction. Move each knob by 2% of its range the
        # winning way, decaying so late iterations settle instead of oscillating.
        vote = 0.0 if abs(score - 0.5) < 1e-9 else (1.0 if score > 0.5 else -1.0)
        decay = 1.0 / (1.0 + it / 20.0)
        for n in names:
            span = BY_NAME[n][3] - BY_NAME[n][2]
            theta[n] = clamp_soft(n, theta[n] + 0.02 * span * decay * vote * delta[n])
        for n in names:
            avg[n] = 0.85 * avg[n] + 0.15 * theta[n]

        rec = {
            "iteration": it,
            "score": round(score, 4),
            "elo": round(-400.0 * math.log10(1.0 / score - 1.0), 2) if 0 < score < 1 else None,
            "seconds": round(dt, 1),
            "vote": vote,
            "plus": {n: plus[n] for n in names},
            "minus": {n: minus[n] for n in names},
            "theta": {n: theta[n] for n in names},
            "avg": {n: avg[n] for n in names},
        }
        history.append(rec)
        state = {"iteration": it, "names": names, "theta": theta, "avg": avg,
                 "history": history, "exe": args.exe}
        prefix.with_suffix(".json").write_text(json.dumps(state, indent=1), encoding="utf-8")
        emit(f"iter {it:3d}  score {score*100:5.1f}%  vote {vote:+.0f}  ({dt:5.0f}s)  "
             f"theta+: {spec(plus)}")
        emit(f"           theta-: {spec(minus)}")
        emit(f"           theta now: {spec(theta)}")

    emit(f"done. state {prefix.with_suffix('.json')}  log {log_path}")


if __name__ == "__main__":
    main()
