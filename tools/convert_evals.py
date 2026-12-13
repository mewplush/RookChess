#!/usr/bin/env python3
"""
lichess_db_eval.jsonl(.zst)  ->  rookchess training TSV.

Output rows:  FEN <TAB> cp_from_White's_view <TAB> 0.5
Train with:   rookchess train out.tsv --lambda 1.0      (the database has no game results)

What it does
  * keeps the deepest evaluation of each position and its first PV
  * drops mate scores, |cp| > --max-cp, positions in check, and positions whose best move
    is a capture or promotion (quiet positions only, as before)
  * checks whether the database's cp is from White's or the side to move's point of view
    (--pov auto) and converts to White's view for the trainer
  * keeps a random --keep fraction, spread over --shards temporary files, so any prefix of
    the output is a random sample (the trainer's validation set is the first held-out rows)
  * numbers the fullmove field so the trainer sees every row as its own "game"

Setup:  pip install python-chess zstandard      (optional, faster: pip install orjson)
Run:    python convert_evals.py lichess_db_eval.jsonl.zst -o positions.tsv --keep 0.25
RAM:    the trainer needs roughly 100 bytes per row, so 60M rows is about 6 GB.
"""
import argparse, os, random, sys, time
from collections import Counter, deque
from multiprocessing import Pool, cpu_count

import chess

try:
    import orjson as _j
    loads = _j.loads
except ImportError:
    import json
    loads = json.loads

VAL = {"p": 1, "n": 3, "b": 3, "r": 5, "q": 9}
A = None


def init(args):
    global A
    A = args
    random.seed(args.seed * 7919 + os.getpid())


def record(line):
    """-> (fen4, cp_raw, white_to_move, material_diff_white_minus_black) or None."""
    d = loads(line)
    fen = d["fen"]
    board_str = fen.split(" ")[0]
    if board_str.count("K") != 1 or board_str.count("k") != 1:
        return None  # analysis-board setups without both kings break NNUE indexing
    if sum(ch.isalpha() for ch in board_str) > 32:
        return None  # over-full setups overflow the 32-slot feature arrays
    best = None
    for e in d["evals"]:
        k = (e["depth"], e.get("knodes", 0))
        if best is None or k > best[0]:
            best = (k, e)
    if best is None or best[0][0] < A.min_depth:
        return None
    pv = best[1]["pvs"][0]
    if "cp" not in pv or abs(pv["cp"]) > A.max_cp:
        return None
    board = chess.Board(fen + " 0 1")
    if board.is_check():
        return None
    mv = pv.get("line", "").split(" ")[0]
    if mv:
        m = chess.Move.from_uci(mv)
        if m.promotion or board.is_capture(m):
            return None
    parts = fen.split(" ")
    diff = 0
    for ch in parts[0]:
        v = VAL.get(ch.lower())
        if v:
            diff += v if ch.isupper() else -v
    return fen, pv["cp"], parts[1] == "w", diff


def work(args_):
    chunk, pov = args_
    st, out = Counter(), []
    for line in chunk.split(b"\n"):
        if not line:
            continue
        st["lines"] += 1
        if A.keep < 1.0 and random.random() >= A.keep:
            continue
        try:
            r = record(line)
        except Exception:
            st["errors"] += 1
            continue
        if r is None:
            st["dropped"] += 1
            continue
        fen, cp, white, _ = r
        out.append((fen, cp if (pov == "white" or white) else -cp))
    st["kept"] += len(out)
    return out, st


def open_in(path):
    if path.endswith(".zst"):
        import zstandard
        return zstandard.ZstdDecompressor().stream_reader(open(path, "rb"))
    return open(path, "rb")


def chunks(fh, size):
    tail = b""
    while True:
        try:
            buf = fh.read(size)
        except Exception:
            break  # truncated stream (e.g. a downloaded prefix): treat as EOF
        if not buf:
            break
        buf = tail + buf
        cut = buf.rfind(b"\n")
        if cut < 0:
            tail = buf
            continue
        yield buf[:cut]
        tail = buf[cut + 1:]
    if tail.strip():
        yield tail


def detect_pov(path, n):
    """Compare cp's sign with the material balance to learn whose point of view it uses."""
    fh, white_hits, stm_hits, total = open_in(path), 0, 0, 0
    for chunk in chunks(fh, 1 << 22):
        for line in chunk.split(b"\n"):
            try:
                r = record(line)
            except Exception:
                continue
            if r is None or abs(r[3]) < 5 or abs(r[1]) < 150:
                continue
            _, cp, white, diff = r
            total += 1
            white_hits += (cp > 0) == (diff > 0)
            stm_hits += (cp > 0) == ((diff > 0) == white)
            if total >= n:
                fh.close()
                return white_hits / total, stm_hits / total, total
    return (white_hits / max(total, 1), stm_hits / max(total, 1), total)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input")
    ap.add_argument("-o", "--output", required=True)
    ap.add_argument("--keep", type=float, default=0.25, help="random fraction of input rows to consider")
    ap.add_argument("--min-depth", type=int, default=20)
    ap.add_argument("--max-cp", type=int, default=1500)
    ap.add_argument("--max-positions", type=int, default=0)
    ap.add_argument("--pov", choices=["auto", "white", "stm"], default="auto")
    ap.add_argument("--shards", type=int, default=32)
    ap.add_argument("--workers", type=int, default=max(1, cpu_count() - 1))
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    init(a)

    pov = a.pov
    if pov == "auto":
        w, s, n = detect_pov(a.input, 30000)
        print(f"pov check on {n:,} lopsided positions: White-view fits {w:.1%}, side-to-move fits {s:.1%}", file=sys.stderr)
        if max(w, s) < 0.7 or abs(w - s) < 0.15:
            sys.exit("cannot tell which point of view cp uses; rerun with --pov white or --pov stm")
        pov = "white" if w > s else "stm"
    print(f"using pov = {pov}", file=sys.stderr)

    shard_paths = [f"{a.output}.shard{i}" for i in range(a.shards)]
    shards = [open(p, "w", newline="\n") for p in shard_paths]
    counts, total, t0, last = [0] * a.shards, Counter(), time.time(), 0.0
    pending, rng = deque(), random.Random(a.seed)

    def drain(limit):
        nonlocal last
        while len(pending) > limit:
            rows, st = pending.popleft().get()
            total.update(st)
            for fen, cp in rows:
                i = rng.randrange(a.shards)
                counts[i] += 1
                # fullmove counts down, so the trainer starts a new "game" on every row
                shards[i].write(f"{fen} 0 {200 - counts[i] % 200}\t{cp}\t0.5\n")
            if time.time() - last > 10:
                last = time.time()
                print(f"{last-t0:7.0f}s  read {total['lines']:,}  kept {total['kept']:,}", file=sys.stderr, flush=True)

    fh = open_in(a.input)
    with Pool(a.workers, initializer=init, initargs=(a,)) as pool:
        for chunk in chunks(fh, 1 << 23):
            pending.append(pool.apply_async(work, ((chunk, pov),)))
            drain(a.workers * 3)
            if a.max_positions and total["kept"] >= a.max_positions:
                break
        drain(0)
    for f in shards:
        f.close()
    with open(a.output, "wb") as out:
        for p in shard_paths:
            with open(p, "rb") as f:
                while True:
                    b = f.read(1 << 24)
                    if not b:
                        break
                    out.write(b)
            os.remove(p)
    print("done. " + "  ".join(f"{k}={v:,}" for k, v in sorted(total.items())), file=sys.stderr)
    print(f"next: rookchess train {a.output} --lambda 1.0", file=sys.stderr)


if __name__ == "__main__":
    main()