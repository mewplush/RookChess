#!/usr/bin/env python3
"""UCI match runner for RookChess development.

Examples:
  python rookmatch2.py --a A.exe --b B.exe --games 100 --movetime 50 --workers 6
  python rookmatch2.py --a A.exe --b B.exe --games 100 --ms 100 --inc 10 --workers 6

With --movetime every move gets exactly that many milliseconds.  Otherwise the
engines get a clock of --ms and increment --inc (as a real game would).
Openings are played in colour-reversed pairs.
"""
import argparse
import concurrent.futures as cf
import math
import os
import queue
import random
import subprocess
import sys
import threading
import time

import chess

OPENINGS = [
    "e4 e5 Nf3 Nc6 Bb5 a6",
    "e4 e5 Nf3 Nc6 Bc4 Bc5",
    "e4 c5 Nf3 d6 d4 cxd4 Nxd4",
    "e4 c6 d4 d5 e5 Bf5",
    "e4 e6 d4 d5 Nc3 Nf6",
    "d4 d5 c4 e6 Nc3 Nf6",
    "d4 Nf6 c4 g6 Nc3 Bg7",
    "d4 d5 Bf4 Nf6 e3 e6",
    "c4 e5 Nc3 Nf6 g3 d5",
    "e4 Nf6 e5 Nd5 d4 d6",
    "Nf3 Nf6 g3 g6 Bg2 Bg7",
    "e4 e5 Nf3 Nf6 Nxe5 d6",
    "d4 d5 c4 c6 Nf3 Nf6",
    "e4 c5 Nc3 Nc6 g3 g6",
    "d4 Nf6 c4 e6 Nf3 b6",
    "e4 e5 Nc3 Nf6 f4 d5",
    "d4 f5 g3 Nf6 Bg2 e6",
    "e4 d5 exd5 Qxd5 Nc3 Qa5",
    "d4 Nf6 Bg5 e6 e4 h6",
    "e4 e5 Bc4 Nf6 d3 c6",
    "e4 e5 Nf3 Nc6 d4 exd4",
    "d4 d5 Nf3 Nf6 c4 e6",
    "c4 c5 Nf3 Nf6 d4 cxd4",
    "e4 g6 d4 Bg7 Nc3 d6",
    "d4 e6 e4 d5 Nc3 Nf6",
    "e4 e5 f4 exf4 Nf3 d5",
    "d4 Nf6 c4 c5 d5 b5",
    "e4 c5 Nf3 e6 d4 cxd4",
    "d4 d5 c4 dxc4 Nf3 Nf6",
    "e4 e6 d4 d5 e5 c5",
    "c4 Nf6 Nc3 e6 Nf3 d5",
    "d4 d5 e4 dxe4 Nc3 Nf6",
    "e4 c5 Nf3 Nc6 Nc3 e5",
    "d4 Nf6 c4 g6 Nc3 d5",
    "e4 e5 Nf3 Nc6 Bb5 Bc5",
    "d4 d5 c4 e6 Nf3 c6",
]

OPENING_FENS = [
    # A few hand-picked middlegame/endgame starts so games are less uniform.
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
    "2rq1rk1/pp3ppp/2b1p3/4P3/1n1Pp3/2N1P3/PP4PP/R1BQ1RK1 w - - 2 16",
    "r1bqkb1r/pp2pppp/2np1n2/8/2B1P3/2N2N2/PP3PPP/R1BQK2R w KQkq - 2 7",
]

class EngineError(RuntimeError):
    pass


class Engine:
    def __init__(self, path, cwd=None, options=None, timeout=30.0):
        self.path = path
        self.timeout = timeout
        self.proc = subprocess.Popen(
            [path], cwd=cwd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, text=True, bufsize=1,
        )
        self.q = queue.Queue()
        self.reader = threading.Thread(target=self._read, daemon=True)
        self.reader.start()
        self.send("uci")
        self.wait_for("uciok")
        for name, value in (options or {}).items():
            self.send(f"setoption name {name} value {value}")
        self.send("isready")
        self.wait_for("readyok")
        self.send("ucinewgame")
        self.send("isready")
        self.wait_for("readyok")

    def _read(self):
        try:
            for line in self.proc.stdout:
                self.q.put(line.rstrip("\r\n"))
        except Exception:
            pass
        self.q.put(None)

    def send(self, line):
        if self.proc.poll() is not None:
            raise EngineError(f"engine exited: {self.path}")
        try:
            self.proc.stdin.write(line + "\n")
            self.proc.stdin.flush()
        except Exception as e:
            raise EngineError(f"write failed: {e}")

    def wait_for(self, token, timeout=None):
        end = time.time() + (timeout or self.timeout)
        while time.time() < end:
            try:
                line = self.q.get(timeout=max(0.01, end - time.time()))
            except queue.Empty:
                break
            if line is None:
                raise EngineError(f"engine closed: {self.path}")
            if line.startswith(token):
                return line
        raise EngineError(f"timeout waiting for {token}: {self.path}")

    def bestmove(self, start_fen, moves, go_cmd, timeout=30.0):
        pos = f"position fen {start_fen}"
        if moves:
            pos += " moves " + " ".join(moves)
        self.send(pos)
        self.send(go_cmd)
        line = self.wait_for("bestmove", timeout=timeout)
        parts = line.split()
        mv = parts[1] if len(parts) > 1 else "0000"
        if mv in ("0000", "(none)"):
            return None
        try:
            return chess.Move.from_uci(mv)
        except ValueError:
            return None

    def quit(self):
        try:
            self.send("quit")
        except Exception:
            pass
        try:
            self.proc.wait(timeout=2)
        except Exception:
            self.proc.kill()


def opening_boards(n, fens_path=None, no_fens=False):
    out = []
    for san_line in OPENINGS[:max(1, n)]:
        b = chess.Board()
        try:
            for san in san_line.split():
                b.push_san(san)
        except ValueError:
            continue
        out.append(b)
    if not no_fens:
        for fen in OPENING_FENS:
            b = chess.Board(fen)
            if b.is_valid():
                out.append(b)
    if fens_path:
        for line in open(fens_path, encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            try:
                b = chess.Board(line)
            except ValueError:
                continue
            if b.is_valid():
                out.append(b)
    # Deduplicate identical positions (ignoring counters) while preserving order.
    seen = set()
    uniq = []
    for b in out:
        key = b.epd()
        if key not in seen:
            seen.add(key)
            uniq.append(b)
    return uniq


def material(board):
    vals = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}
    s = 0
    for _, p in board.piece_map().items():
        v = vals.get(p.piece_type, 0)
        s += v if p.color == chess.WHITE else -v
    return s


def play_game(eng_a, eng_b, start_fen, go_cmd, timeout, ply_cap, pgn=False):
    board = chess.Board(start_fen)
    moves = []
    engines = {chess.WHITE: eng_a, chess.BLACK: eng_b}
    sans = []
    while len(moves) < ply_cap:
        if board.is_game_over(claim_draw=True):
            break
        e = engines[board.turn]
        try:
            mv = e.bestmove(start_fen, moves, go_cmd, timeout=timeout)
        except EngineError as exc:
            return ("black" if board.turn == chess.WHITE else "white"), f"engine error: {exc}", len(moves)
        if mv is None:
            return ("black" if board.turn == chess.WHITE else "white"), "no move", len(moves)
        if mv not in board.legal_moves:
            return ("black" if board.turn == chess.WHITE else "white"), f"illegal {mv}", len(moves)
        sans.append(board.san(mv))
        moves.append(mv.uci())
        board.push(mv)
    if board.is_checkmate():
        return ("white" if board.turn == chess.BLACK else "black"), "mate", len(moves)
    if board.is_game_over(claim_draw=True):
        return "draw", board.result(claim_draw=True), len(moves)
    # Adjudicate only clearly decided positions after a long game.
    score = material(board)
    if len(moves) >= 160 and abs(score) >= 6:
        return ("white" if score > 0 else "black"), "material", len(moves)
    return "draw", "ply cap", len(moves)


def worker(task):
    a_path, b_path, a_cwd, b_cwd, fen, go_cmd, timeout, ply_cap, a_opts, b_opts = task
    ea = eb = None
    try:
        ea = Engine(a_path, a_cwd, a_opts)
        eb = Engine(b_path, b_cwd, b_opts)
        res, why, plies = play_game(ea, eb, fen, go_cmd, timeout, ply_cap)
        return res, why, plies
    except Exception as e:
        return "draw", f"error: {type(e).__name__}: {e}", 0
    finally:
        for e in (ea, eb):
            if e:
                e.quit()


def elo(p, n):
    if n == 0 or p <= 0 or p >= 1:
        return float("inf") if p >= 1 else (float("-inf") if p <= 0 else float("nan"))
    return -400.0 * math.log10(1.0 / p - 1.0)


def los(score, n):
    # Likelihood of superiority from the normal approximation of game scores.
    if n == 0:
        return 0.0
    mu = score
    sigma = math.sqrt(max(1e-9, score * (1.0 - score) / n))
    if sigma == 0:
        return 1.0 if score > 0.5 else 0.0
    z = (score - 0.5) / sigma
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def parse_opts(items):
    out = {}
    for item in items:
        k, _, v = item.partition("=")
        out[k] = v
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--cwd-a", default=None)
    ap.add_argument("--cwd-b", default=None)
    ap.add_argument("--games", type=int, default=40)
    ap.add_argument("--movetime", type=int, default=None)
    ap.add_argument("--depth", type=int, default=None)
    ap.add_argument("--ms", type=int, default=100)
    ap.add_argument("--inc", type=int, default=10)
    ap.add_argument("--openings", type=int, default=20)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--ply-cap", type=int, default=300)
    ap.add_argument("--a-opt", action="append", default=[])
    ap.add_argument("--b-opt", action="append", default=[])
    ap.add_argument("--no-pairs", action="store_true")
    ap.add_argument("--fens", default=None)
    ap.add_argument("--no-fens", action="store_true", help="use only normal opening lines")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    a_opts = parse_opts(args.a_opt)
    b_opts = parse_opts(args.b_opt)
    for o in (a_opts, b_opts):
        o.setdefault("Move Overhead", "0")
        o.setdefault("Threads", "1")
        o.setdefault("Hash", "64")

    boards = opening_boards(args.openings, args.fens, args.no_fens)
    random.Random(args.seed).shuffle(boards)
    tasks = []
    for i in range(args.games):
        b = boards[(i // 2) % len(boards)]
        a_white = (i % 2 == 0) if not args.no_pairs else (i % 2 == 0)
        if args.depth:
            go = f"go depth {args.depth}"
            timeout = 120.0
        elif args.movetime:
            go = f"go movetime {args.movetime}"
            timeout = args.movetime / 1000.0 + 10.0
        else:
            go = f"go wtime {args.ms} btime {args.ms} winc {args.inc} binc {args.inc}"
            timeout = max(args.ms, 1) / 1000.0 + 10.0
        if a_white:
            tasks.append((args.a, args.b, args.cwd_a, args.cwd_b, b.fen(), go, timeout, args.ply_cap, a_opts, b_opts))
        else:
            tasks.append((args.b, args.a, args.cwd_b, args.cwd_a, b.fen(), go, timeout, args.ply_cap, b_opts, a_opts))

    t0 = time.time()
    results = [None] * len(tasks)
    with cf.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(worker, t): i for i, t in enumerate(tasks)}
        done = 0
        for f in cf.as_completed(futs):
            i = futs[f]
            results[i] = f.result()
            done += 1
            if args.verbose or done % 10 == 0 or done == len(tasks):
                print(f"  {done}/{len(tasks)} games  {time.time()-t0:.0f}s", flush=True)

    w = d = l = 0
    plies = 0
    reasons = {}
    for i, (res, why, np) in enumerate(results):
        a_white = (i % 2 == 0)
        plies += np
        reasons[why] = reasons.get(why, 0) + 1
        if res == "draw":
            d += 1
            tag = "="
        elif (res == "white") == a_white:
            w += 1
            tag = "+"
        else:
            l += 1
            tag = "-"
        if args.verbose:
            print(f"{i+1:3d} {tag} {why} ({np} plies)")

    n = w + d + l
    score = (w + 0.5 * d) / n if n else 0.0
    e = elo(score, n)
    print()
    print(f"A: {args.a}")
    print(f"B: {args.b}")
    print(f"W-D-L {w}-{d}-{l}  score {score*100:.1f}%  Elo {e:+.1f}  LOS {los(score, n)*100:.1f}%  avg {plies/max(1,n):.0f} plies  time {time.time()-t0:.0f}s")
    if reasons:
        print("reasons:", ", ".join(f"{k}={v}" for k, v in sorted(reasons.items(), key=lambda kv: -kv[1])))
    errs = [why for _, why, _ in results if why.startswith("error") or "illegal" in why or why == "no move"]
    if errs:
        print(f"problems: {len(errs)}")
        for x in errs[:8]:
            print(" ", x)

if __name__ == "__main__":
    main()
