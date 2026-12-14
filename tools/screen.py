"""Position-level screen for saved nets (proxy filter, NOT a promotion test).

Rationale: SPRT game outcomes are extremely lossy (our 400-game CI is
+/-23 Elo). A fixed-position screen extracts far more signal per CPU-hour:
for N held-out positions (Feb 2018 games, never in the champion stack),
compare each net at FIXED NODES against SF16 at the same nodes:
  - best-move agreement %
  - eval MAE / median |diff| vs SF16 (non-mate, |cp|<=1500 only)
Fixed nodes (Threads=1) removes movetime/timing noise, so the test is
deterministic and reproducible. WARNING (H7 lesson): closeness-to-SF did
NOT predict playing strength across very different nets (evaldb fine-tune
was closest by MAE yet -48 Elo). Use this only to RANK same-family
candidates for long SPRTs; promotion still requires game SPRT evidence
(H1 acceptance or CI excluding 0).

Usage:
  python tools/screen.py [--positions 3000] [--nodes 20000] [--workers 4]
      [--ref-cache D:/nnue-data/screen_ref.tsv] [--only NAME,NAME]
Engines screened: champion + staged camp_* folders under engines/.
Reference (SF16 @same nodes) is cached to the ref-cache file.
"""
import argparse
import chess
import chess.engine
from multiprocessing import Pool
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent.parent
SF16 = r"D:\training_data_nnue\stockfish-windows-x86-64.exe"
FEB = Path(r"D:\nnue-data\lich2018_02_eval.tsv")

ENG = None
NODES = 20000


def init_engine(args):
    global ENG, NODES
    exe, cwd, nodes = args
    NODES = nodes
    ENG = chess.engine.SimpleEngine.popen_uci(exe, timeout=None, cwd=cwd or None)
    ENG.configure({"Threads": 1, "Hash": 32})


def analyse(fen):
    board = chess.Board(fen)
    info = ENG.analyse(board, chess.engine.Limit(nodes=NODES))
    sc = info["score"].white()
    pv = info.get("pv") or []
    best = pv[0].uci() if pv else None
    if sc.is_mate():
        return (best, None)
    return (best, sc.score())


def load_fens(n):
    fens = []
    with open(FEB, encoding="utf-8") as f:
        for line in f:
            fens.append(line.split("\t")[0])
            if len(fens) >= n:
                break
    return fens


def get_reference(fens, cache, nodes, workers):
    cache = Path(cache)
    if cache.exists():
        rows = [l.rstrip("\n").split("\t") for l in open(cache, encoding="utf-8") if l.strip()]
        if len(rows) == len(fens) and all(r[0] == f for r, f in zip(rows, fens)):
            print(f"reference cache hit: {cache} ({len(rows)})", flush=True)
            ref = []
            for _, best, cp in rows:
                ref.append((best, None if cp == "mate" else int(cp)))
            return ref
        print("reference cache stale, recomputing", flush=True)
    with Pool(workers, initializer=init_engine, initargs=((SF16, None, nodes),)) as pool:
        ref = pool.map(analyse, fens)
    with open(cache, "w", encoding="utf-8") as out:
        for fen, (best, cp) in zip(fens, ref):
            out.write(f"{fen}\t{best}\t{'mate' if cp is None else cp}\n")
    print(f"reference computed ({len(ref)}) -> {cache}", flush=True)
    return ref


def default_engines():
    nets = [("champion_RKNUE8", ROOT / "engines" / "mix_3src_t80_lr4")]
    for d in sorted((ROOT / "engines").iterdir()):
        if d.is_dir() and d.name.startswith("camp_") and (d / "rookchess.exe").exists() and (d / "nnue.bin").exists():
            nets.append((d.name, d))
    return nets


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--positions", type=int, default=3000)
    ap.add_argument("--nodes", type=int, default=20000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--ref-cache", default=r"D:\nnue-data\screen_ref_feb.tsv")
    ap.add_argument("--only", default=None, help="comma-separated engine names to screen")
    args = ap.parse_args()

    fens = load_fens(args.positions)
    print(f"positions: {len(fens)} (Feb 2018 held-out), nodes={args.nodes}", flush=True)
    ref = get_reference(fens, args.ref_cache, args.nodes, args.workers)
    usable = [(f, r) for f, r in zip(fens, ref) if r[0] is not None]
    ref_fens = [f for f, _ in usable]
    ref_best = [r[0] for _, r in usable]
    ref_cp = [r[1] for _, r in usable]
    mae_idx = [i for i, cp in enumerate(ref_cp) if cp is not None and abs(cp) <= 1500]
    print(f"usable: {len(ref_fens)}  MAE-eligible: {len(mae_idx)}", flush=True)

    engines = default_engines()
    if args.only:
        keep = set(args.only.split(","))
        engines = [(n, d) for n, d in engines if n in keep or d.name in keep]
    print(f"{'engine':28s} {'agree%':>7s} {'MAE':>7s} {'median':>7s} {'n':>5s}", flush=True)
    results = []
    for name, folder in engines:
        exe = str(folder / "rookchess.exe")
        with Pool(args.workers, initializer=init_engine, initargs=((exe, str(folder), args.nodes),)) as pool:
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
