"""Position-level screen for saved nets (proxy filter, NOT a promotion test).

Rationale: SPRT game outcomes are extremely lossy (our 400-game CI is
+/-23 Elo). A fixed-position screen extracts far more signal per CPU-hour:
for N held-out positions (Feb 2018 games, never in the champion stack,
sampled with stride across the file), compare each net at FIXED DEPTH
against SF16 at higher fixed depth:
  - best-move agreement %
  - eval MAE / median |diff| vs SF16 (non-mate, |cp|<=1500 only)
Depth-limited (Threads=1) removes movetime/timing noise, so the test is
deterministic and reproducible. WARNING (H7 lesson): closeness-to-SF did
NOT predict playing strength across very different nets (evaldb fine-tune
was closest by MAE yet -48 Elo). Use this only to RANK same-family
candidates for long SPRTs; promotion still requires game SPRT evidence
(H1 acceptance or CI excluding 0). Negative controls with known SPRT
verdicts (camp_a6_evaldb01 -48, camp_c14_epochs3 -26) are included to
calibrate the proxy against ground truth.

NOTE: rookchess UCI ignores `go nodes` (parse_go in src/main.rs has no
nodes token -> unbounded search). Screen therefore uses `go depth`.
An earlier nodes-based run (champion 59.5% agreement) used that broken
protocol and was discarded.

Usage:
  python tools/screen.py [--positions 1200] [--depth 10] [--ref-depth 12]
      [--workers 4] [--ref-cache F:/nnue-data/screen_ref_feb_d12.tsv]
      [--only NAME,NAME]
Reference (SF16 @ref-depth) is cached to the ref-cache file.
"""
import argparse
import chess
import chess.engine
from multiprocessing import Pool
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent.parent
SF16 = r"D:\training_data_nnue\stockfish-windows-x86-64.exe"
FEB = Path(r"F:\rookchess\corpus\lich2018_02_eval.tsv")
STRIDE = 1800  # sample every STRIDE-th line of the Feb file

# Champion + candidates/controls with known SPRT verdicts (see discoveries).
KEEP = [
    "camp_a4_deepelite",      # ~+1.0 @1040 (inconclusive)
    "camp_f34_gensfen",       # +1.7 @400 (inconclusive)
    "camp_g1a_phase2",        # +6.9 @400 (sub-threshold)
    "camp_a3_t80full",        # +0.9 @400
    "camp_c15_lr15",          # +6.0 @1040 (inconclusive)
    "camp_c12_lambda095",     # +8.7 @400
    "camp_c13_lambda08",      # +8.7 @400
    "camp_combo_l95lr15",     # -4.3 @400
    "camp_c19_wd3",           # +2.0 @1040
    "camp_g2b_lamsched",      # -0.9 @400
    "camp_a6_evaldb01",       # control: ~-19..+3.9 readings, ft_evaldb family -48
    "camp_c14_epochs3",       # control: -26.1 @400
]

ENG = None
DEPTH = 10


def init_engine(args):
    global ENG, DEPTH
    exe, cwd, depth = args
    DEPTH = depth
    ENG = chess.engine.SimpleEngine.popen_uci(exe, timeout=None, cwd=cwd or None)
    ENG.configure({"Threads": 1, "Hash": 32})


def analyse(fen):
    board = chess.Board(fen)
    info = ENG.analyse(board, chess.engine.Limit(depth=DEPTH))
    sc = info["score"].white()
    pv = info.get("pv") or []
    best = pv[0].uci() if pv else None
    if sc.is_mate():
        return (best, None)
    return (best, sc.score())


def load_fens(n):
    fens = []
    with open(FEB, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i % STRIDE == 0:
                fens.append(line.split("\t")[0])
                if len(fens) >= n:
                    break
    return fens


def get_reference(fens, cache, ref_depth, workers):
    cache = Path(cache)
    if cache.exists():
        rows = [l.rstrip("\n").split("\t") for l in open(cache, encoding="utf-8") if l.strip()]
        if len(rows) == len(fens) and all(r[0] == f for r, f in zip(rows, fens)):
            print(f"reference cache hit: {cache} ({len(rows)})", flush=True)
            return [(best, None if cp == "mate" else int(cp)) for _, best, cp in rows]
        print("reference cache stale, recomputing", flush=True)
    with Pool(workers, initializer=init_engine, initargs=((SF16, None, ref_depth),)) as pool:
        ref = pool.map(analyse, fens)
    with open(cache, "w", encoding="utf-8") as out:
        for fen, (best, cp) in zip(fens, ref):
            out.write(f"{fen}\t{best}\t{'mate' if cp is None else cp}\n")
    print(f"reference computed ({len(ref)}) -> {cache}", flush=True)
    return ref


def default_engines(only=None):
    nets = [("champion_RKNUE8", ROOT / "engines" / "mix_3src_t80_lr4"),
            ("rke5_v1", ROOT / "engines" / "rke5_v1"),
            ("rke5_v3", ROOT / "engines" / "rke5_v3"),
            ("rke5_v4", ROOT / "engines" / "rke5_v4"),
            ("rke5_re1", ROOT / "engines" / "rke5_re1"),
            ("rke5_lc0s", ROOT / "engines" / "rke5_lc0s"),
            ("rke5_big1", ROOT / "engines" / "rke5_big1")]
    for name in KEEP:
        d = ROOT / "engines" / name
        if (d / "nnue.bin").exists():
            nets.append((name, d))
    if only:
        keep = set(only.split(","))
        nets = [(n, d) for n, d in nets if n in keep or d.name in keep]
    return nets


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--positions", type=int, default=1200)
    ap.add_argument("--depth", type=int, default=10, help="candidate search depth")
    ap.add_argument("--ref-depth", type=int, default=12, help="SF16 reference depth")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--ref-cache", default=r"F:\rookchess\scratch\screen_ref_feb_d12.tsv")
    ap.add_argument("--only", default=None, help="comma-separated engine names to screen")
    args = ap.parse_args()

    fens = load_fens(args.positions)
    print(f"positions: {len(fens)} (Feb 2018 held-out, stride {STRIDE}), "
          f"candidate depth={args.depth}, ref depth={args.ref_depth}", flush=True)
    ref = get_reference(fens, args.ref_cache, args.ref_depth, args.workers)
    usable = [(f, r) for f, r in zip(fens, ref) if r[0] is not None]
    ref_fens = [f for f, _ in usable]
    ref_best = [r[0] for _, r in usable]
    ref_cp = [r[1] for _, r in usable]
    mae_idx = [i for i, cp in enumerate(ref_cp) if cp is not None and abs(cp) <= 1500]
    print(f"usable: {len(ref_fens)}  MAE-eligible: {len(mae_idx)}", flush=True)

    engines = default_engines(args.only)
    print(f"{'engine':28s} {'agree%':>7s} {'MAE':>7s} {'median':>7s} {'n':>5s}", flush=True)
    results = []
    # One central executable for all engine dirs (net loads from cwd);
    # per-dir exe copies were deleted 2026-12-19 to save disk.
    central = ROOT / "engines" / "_central" / "rookchess.exe"
    for name, folder in engines:
        exe = str(central if central.exists() else folder / "rookchess.exe")
        with Pool(args.workers, initializer=init_engine, initargs=((exe, str(folder), args.depth),)) as pool:
            out = pool.map(analyse, ref_fens)
        agree = n = 0
        diffs = []
        for i, (best, cp) in enumerate(out):
            if best is None:
                continue
            n += 1
            agree += best == ref_best[i]
        for i in mae_idx:
            if out[i][1] is not None:
                diffs.append(abs(out[i][1] - ref_cp[i]))
        mae_v = sum(diffs) / len(diffs) if diffs else 0.0
        med = median(diffs) if diffs else 0
        results.append((100.0 * agree / max(n, 1), mae_v, name))
        print(f"{name:28s} {100*agree/max(n,1):7.1f} {mae_v:7.1f} {med:7.0f} {n:5d}", flush=True)
    print("--- ranked by agreement ---")
    for ag, mae_v, name in sorted(results, reverse=True):
        print(f"  {name:28s} agree {ag:5.1f}%  MAE {mae_v:6.1f}")


if __name__ == "__main__":
    main()
