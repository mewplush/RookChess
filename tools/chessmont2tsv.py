#!/usr/bin/env python3
"""
Chessmont / Lichess PGN (.pgn, .pgn.zst, .tgz, .tar.gz) -> NNUE training positions, using as many games as possible.

Output (tab separated, one position per line, games kept contiguous and in order):
    FEN <TAB> eval_cp_from_White's_view <TAB> result_from_White's_view (1.0 / 0.5 / 0.0)

Two sources of labels:
  1. Games that already carry Lichess "[%eval ...]" comments (~6%): labels are free.
  2. All other games (~94%), if --engine is given: quiet positions are sampled and
     labelled by Stockfish at a fixed node count. This is the big win.

Everything runs in parallel across --workers processes.

Setup:   pip install python-chess zstandard
Fast:    python chessmont2tsv.py chessmont.tgz -o positions.tsv
Maximum: python chessmont2tsv.py chessmont.tgz -o positions.tsv --engine /path/to/stockfish
"""
import argparse, gzip, io, os, random, re, sys, tarfile, time
from collections import Counter, deque
from itertools import islice
from multiprocessing import Pool, cpu_count

import chess, chess.engine, chess.pgn, chess.polyglot, zstandard

RESULTS = {"1-0": 1.0, "0-1": 0.0, "1/2-1/2": 0.5}
ELO = re.compile(r'\[(?:White|Black)Elo "(\d+)"\]')
RES = re.compile(r'\[Result "([^"]+)"\]')
TERM = re.compile(r'\[Termination "([^"]+)"\]')
TC = re.compile(r'\[TimeControl "(\d+)')
BAD_TERMINATION = ("Abandoned", "Rules infraction")
MIN_TC_SECONDS = 0  # 0 disables the bullet filter (unfiltered extraction won the Jan test)

A = None      # parsed args, set in every worker
ENG = None    # per-worker Stockfish process
SEEN = set()  # per-worker hashes of positions already sent to the engine


def init(args):
    global A, ENG
    A = args
    random.seed(args.seed * 1000003 + os.getpid())
    if args.engine:
        ENG = chess.engine.SimpleEngine.popen_uci(args.engine, timeout=None)
        try:
            ENG.configure({"Threads": 1, "Hash": 32})
        except chess.engine.EngineError:
            pass


def game_blocks(lines):
    """Raw PGN text of one game at a time. Works with single-line or wrapped movetext:
    a new game starts at the first '[' header line that follows movetext."""
    buf, seen_moves = [], False
    for line in lines:
        s = line.lstrip()
        if s.startswith("["):
            if seen_moves:
                yield "".join(buf)
                buf, seen_moves = [], False
        elif s.strip():
            seen_moves = True
        buf.append(line)
    if buf and seen_moves:
        yield "".join(buf)


def process(raw, st):
    has_eval = "[%eval" in raw
    if not has_eval and ENG is None:
        st["skip_no_eval"] += 1
        return []
    if A.min_elo:
        elos = [int(v) for v in ELO.findall(raw)]
        if len(elos) < 2 or min(elos) < A.min_elo:
            st["skip_elo"] += 1
            return []
    t = TERM.search(raw)
    if t and (t.group(1) in BAD_TERMINATION or (getattr(A, "skip_time_forfeit", False) and t.group(1) == "Time forfeit")):
        st["skip_termination"] += 1
        return []
    tc = TC.search(raw)
    if tc and int(tc.group(1)) < max(MIN_TC_SECONDS, getattr(A, "min_tc_seconds", 0)):
        st["skip_bullet"] += 1
        return []
    m = RES.search(raw)
    result = RESULTS.get(m.group(1)) if m else None
    if result is None:
        st["skip_result"] += 1
        return []
    game = chess.pgn.read_game(io.StringIO(raw))
    if game is None:
        st["skip_parse"] += 1
        return []
    st["games_eval" if has_eval else "games_labelled"] += 1

    every = A.every if has_eval else A.label_every
    lines, board, node, ply, per_game = [], game.board(), game, 0, 0
    while node.variations:
        node = node.variations[0]
        board.push(node.move)
        ply += 1
        if ply < A.skip_plies or not node.variations:
            continue
        if A.max_per_game and per_game >= A.max_per_game:
            break
        if every > 1 and random.randrange(every) != 0:
            continue                                   # cheapest test first
        if board.is_check():
            continue
        nxt = node.variations[0].move
        if board.is_capture(nxt) or nxt.promotion:
            continue                                   # quiet positions only
        if has_eval:
            ev = node.eval()
            if ev is None:
                continue
            cp = ev.white().score()                    # None for mate scores
        else:
            if A.dedup:
                key = chess.polyglot.zobrist_hash(board)
                if key in SEEN:
                    st["skip_dup"] += 1                # same position seen before: no engine call
                    continue
                if len(SEEN) < A.dedup:
                    SEEN.add(key)
            sc = ENG.analyse(board, chess.engine.Limit(nodes=A.nodes),
                             info=chess.engine.INFO_SCORE)["score"].white()
            cp = None if sc.is_mate() else sc.score()
            st["engine_calls"] += 1
        if cp is None or abs(cp) > A.max_cp:
            st["skip_mate_or_extreme"] += 1
            continue
        lines.append(f"{board.fen()}\t{cp}\t{result}\n")
        per_game += 1
    return lines


def work(batch):
    st, out = Counter(), []
    for raw in batch:
        try:
            out.extend(process(raw, st))
        except (chess.engine.EngineError, chess.engine.EngineTerminatedError):
            st["engine_errors"] += 1
            init(A)                                    # restart the engine, carry on
        except Exception:
            st["errors"] += 1
    st["positions"] += len(out)
    return out, st


def sniff(fh):
    head = fh.peek(8)[:8] if hasattr(fh, "peek") else b""
    if head[:4] == b"\x28\xb5\x2f\xfd":
        return "zst"
    if head[:2] == b"\x1f\x8b":
        return "gz"
    return "raw"


def text_streams(fh, name):
    """Yield (name, text_stream) for every PGN inside fh, unwrapping zstd / gzip / tar."""
    fh = io.BufferedReader(fh) if not hasattr(fh, "peek") else fh
    # Lichess database dumps prepend a zstd skippable frame (magic
    # 0x184D2A50..0x184D2A5F + uint32le payload size) before the first real
    # frame; skip any such frames or sniff() misses the zstd magic at offset 0
    # and the compressed bytes get read as PGN text.
    while True:
        head = fh.peek(8)[:8]
        if len(head) < 8 or not (0x184D2A50 <= int.from_bytes(head[:4], "little") <= 0x184D2A5F):
            break
        fh.read(8)
        fh.read(int.from_bytes(head[4:8], "little"))
    kind = sniff(fh)
    if kind == "zst":
        yield from text_streams(zstandard.ZstdDecompressor().stream_reader(fh), name)
        return
    if kind == "gz":
        yield from text_streams(gzip.GzipFile(fileobj=fh), name)
        return
    fh = fh if hasattr(fh, "peek") else io.BufferedReader(fh)
    head = fh.peek(512)[:512]
    if len(head) >= 262 and head[257:262] == b"ustar":          # tar archive
        with tarfile.open(fileobj=fh, mode="r|") as tf:
            for m in tf:
                if m.isfile():
                    yield from text_streams(tf.extractfile(m), name + "!" + m.name)
        return
    yield name, io.TextIOWrapper(fh, encoding="utf-8", errors="replace")


def batches(paths, size, filter_eval):
    for p in paths:
        with open(p, "rb") as raw_fh:
            for name, text in text_streams(raw_fh, p):
                print(f"reading {name}", file=sys.stderr, flush=True)
                batch = []
                for raw in game_blocks(text):
                    if filter_eval and "[%eval" not in raw:
                        yield_skip.update(["skip_no_eval"])
                        continue
                    batch.append(raw)
                    if len(batch) >= size:
                        yield batch
                        batch = []
                if batch:
                    yield batch


yield_skip = Counter()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+", help=".pgn/.pgn.zst/.gz/.tgz/.tar files (type auto-detected)")
    ap.add_argument("-o", "--output", required=True)
    ap.add_argument("--engine", help="Stockfish path: label the games that have no eval")
    ap.add_argument("--nodes", type=int, default=3000, help="Stockfish nodes per labelled position")
    ap.add_argument("--workers", type=int, default=max(1, cpu_count() - 1))
    ap.add_argument("--min-elo", type=int, default=1500, help="both players at least this (0 = off)")
    ap.add_argument("--min-tc-seconds", type=int, default=0, help="skip games with base time control below this (0 = off)")
    ap.add_argument("--skip-time-forfeit", action="store_true", help="skip games ended by Time forfeit")
    ap.add_argument("--skip-plies", type=int, default=8, help="ignore the opening")
    ap.add_argument("--every", type=int, default=2, help="eval games: keep ~1 in N quiet positions")
    ap.add_argument("--label-every", type=int, default=12, help="engine-labelled games: keep ~1 in N")
    ap.add_argument("--max-per-game", type=int, default=0, help="cap rows per game (0 = none)")
    ap.add_argument("--max-cp", type=int, default=1500)
    ap.add_argument("--max-positions", type=int, default=0)
    ap.add_argument("--batch", type=int, default=0, help="games per task (default: 2000, or 50 with --engine)")
    ap.add_argument("--dedup", type=int, default=500000, metavar="N",
                    help="per worker, remember up to N positions and never search the same one twice (0 = off)")
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    size = a.batch or (50 if a.engine else 2000)

    total, t0, last = Counter(), time.time(), 0.0
    pending = deque()
    with Pool(a.workers, initializer=init, initargs=(a,)) as pool, \
            open(a.output, "w", encoding="utf-8", newline="\n") as out:

        def drain(limit):
            nonlocal last
            while len(pending) > limit:
                rows, st = pending.popleft().get()
                out.writelines(rows)
                total.update(st)
                if time.time() - last > 10:
                    last = time.time()
                    g = total["games_eval"] + total["games_labelled"]
                    print(f"{time.time()-t0:7.0f}s  games used {g:,}  positions {total['positions']:,}",
                          file=sys.stderr, flush=True)

        for b in batches(a.inputs, size, filter_eval=not a.engine):
            pending.append(pool.apply_async(work, (b,)))
            drain(a.workers * 3)                       # bounded queue, results stay in file order
            if a.max_positions and total["positions"] >= a.max_positions:
                break
        if not (a.max_positions and total["positions"] >= a.max_positions):
            drain(0)
        else:
            pool.terminate()
    total.update(yield_skip)
    print("\ndone. " + "  ".join(f"{k}={v:,}" for k, v in sorted(total.items())), file=sys.stderr)


if __name__ == "__main__":
    main()