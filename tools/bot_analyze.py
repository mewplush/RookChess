"""Diagnose RookChessBot lost lichess games: its readings vs Stockfish.

For each NEW lost game in the newest games_*.ndjson snapshot (tools/bot_games.py),
at every position where the bot is to move:
  - RookChess (champion folder) eval @--movetime (Threads as configured)
  - Stockfish 16 eval @--sf-depth
and the same pair again right after the bot's actual move.

Derived per move (all from the BOT's perspective):
  div      = rc_before - sf_before   (>0: engine more optimistic than SF)
  sf_drop  = sf_before - sf_after    (SF: how much the played move lost)
  rc_drop  = rc_before - rc_after    (engine: how much it saw the move cost)
  missed   = sf_drop >= 150 and rc_drop < 60   (SF blunder the engine did not see)

Rows are appended to the cumulative master JSONL
(D:\\nnue-data\\bot_games\\loss_analysis_all.jsonl); games already in the
master are skipped unless --force. The cumulative markdown report
(logs/bot_loss_report.md) is regenerated via tools/bot_report.py.

Usage: bot_analyze.py [--max-games 8] [--movetime 150] [--threads 3]
                      [--sf-depth 13] [--snapshot PATH] [--only-ids a,b]
                      [--force] [--low-priority] [--master PATH]
"""
import argparse
import ctypes
import hashlib
import io
import json
import statistics
import sys
from pathlib import Path

import chess
import chess.engine
import chess.pgn

import bot_report

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ENGINE = ROOT / "engines" / "camp_t9b_endpoint" / "rookchess.exe"
DEFAULT_SF = Path(r"D:\training_data_nnue\stockfish-windows-x86-64.exe")
GAMEDIR = Path(r"D:\nnue-data\bot_games")
MASTER = GAMEDIR / "loss_analysis_all.jsonl"
REPORT_DIR = ROOT / "logs"
BOT_DEFAULT = "RookChessBot"


def bot_result(g, bot):
    w = ((g.get("players", {}).get("white") or {}).get("user") or {}).get("name", "")
    b = ((g.get("players", {}).get("black") or {}).get("user") or {}).get("name", "")
    if w.lower() == bot.lower():
        color = "white"
    elif b.lower() == bot.lower():
        color = "black"
    else:
        return None, None
    win = g.get("winner")
    res = "D" if win is None else ("W" if win == color else "L")
    return res, color


def cp(info):
    if "score" not in info:
        return None
    v = info["score"].white().score(mate_score=100000)
    return None if v is None else max(-1500, min(1500, int(v)))


def rc_eval(rc, board, seconds):
    info = rc.analyse(board, chess.engine.Limit(time=seconds))
    if "score" not in info:
        info = rc.analyse(board, chess.engine.Limit(depth=10))
    return info


def sf_eval(sf, board, depth):
    info = sf.analyse(board, chess.engine.Limit(depth=depth))
    if "score" not in info:
        info = sf.analyse(board, chess.engine.Limit(depth=depth + 4))
    return info


def terminal_cp(board):
    """White-POV cp of a finished position."""
    if board.is_checkmate():
        return -1500 if board.turn == chess.WHITE else 1500
    return 0


def top_move(info):
    pv = info.get("pv") or []
    return pv[0].uci() if pv else ""


def phase_of(board):
    if board.fullmove_number <= 12:
        return "opening"
    if len(board.piece_map()) <= 12:
        return "endgame"
    return "middlegame"


def net_hash(exe):
    p = Path(exe).parent / "nnue.bin"
    if p.exists():
        return hashlib.sha256(p.read_bytes()).hexdigest()[:16].upper()
    return "?"


def latest_snapshot():
    snaps = sorted(GAMEDIR.glob("games_*.ndjson"))
    if not snaps:
        raise SystemExit(f"no games_*.ndjson in {GAMEDIR}; run tools/bot_games.py first")
    return snaps[-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshot", default=None)
    ap.add_argument("--bot", default=BOT_DEFAULT)
    ap.add_argument("--engine", default=str(DEFAULT_ENGINE))
    ap.add_argument("--sf", default=str(DEFAULT_SF))
    ap.add_argument("--movetime", type=int, default=150)
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--sf-depth", type=int, default=13)
    ap.add_argument("--max-games", type=int, default=8)
    ap.add_argument("--only-ids", default=None, help="comma-separated game ids")
    ap.add_argument("--force", action="store_true", help="re-analyse games already in master")
    ap.add_argument("--master", default=str(MASTER))
    ap.add_argument("--report", default=str(REPORT_DIR / "bot_loss_report.md"))
    ap.add_argument("--json-out", default=None, help="optional dump of this run's rows")
    ap.add_argument("--no-report", action="store_true")
    ap.add_argument("--low-priority", action="store_true", help="run below normal priority (children inherit)")
    args = ap.parse_args()

    if args.low_priority and sys.platform == "win32":
        try:
            ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
        except Exception as e:  # noqa: BLE001
            print("could not lower priority:", e)

    snap = Path(args.snapshot) if args.snapshot else latest_snapshot()
    games = [json.loads(ln) for ln in snap.read_text(encoding="utf-8").splitlines() if ln.strip()]
    master = Path(args.master)
    existing = bot_report.load_master(master)
    analyzed = {r["game"] for r in existing}
    only = set(args.only_ids.split(",")) if args.only_ids else None

    cands = []
    for g in games:
        if g.get("variant", "standard") != "standard" or not g.get("moves"):
            continue
        if g.get("status") in ("noStart", "aborted", "created"):
            continue
        if g.get("initialFen") and g["initialFen"] != chess.STARTING_FEN:
            continue
        res, color = bot_result(g, args.bot)
        if res != "L":
            continue
        gid = g["id"]
        if only is not None and gid not in only:
            continue
        if gid in analyzed and not args.force:
            continue
        cands.append((g, color))
    cands.sort(key=lambda t: t[0].get("createdAt", 0), reverse=True)
    losses = cands[: args.max_games]
    print(f"snapshot {snap.name}: {len(games)} games, master has {len(analyzed)} games; "
          f"analysing {len(losses)} new losses; engine {args.engine} @{args.movetime}ms T{args.threads} vs SF depth {args.sf_depth}",
          flush=True)
    if not losses:
        print("no new losses to analyse.")
        if existing and not args.no_report:
            bot_report.build(existing, args.report)
            print(f"report refreshed: {args.report}")
        return

    nh = net_hash(args.engine)
    rc = chess.engine.SimpleEngine.popen_uci(args.engine, timeout=None)
    rc.configure({"Threads": args.threads, "Hash": 512, "Move Overhead": 0})
    sf = chess.engine.SimpleEngine.popen_uci(args.sf, timeout=None)
    sf.configure({"Threads": 1, "Hash": 64})

    all_rows = []
    try:
        for gi, (g, color) in enumerate(losses, 1):
            bot_white = color == "white"
            sign = 1 if bot_white else -1
            pgn_game = chess.pgn.read_game(io.StringIO(g["pgn"]))
            if pgn_game is None:
                print(f"  [{gi}/{len(losses)}] {g['id']} PGN parse failed; skipped", flush=True)
                continue
            clk = g.get("clock") or {}
            meta = {
                "ts": g.get("createdAt", 0), "speed": g.get("speed", "?"),
                "tc": f"{clk.get('initial', '?')}+{clk.get('increment', '?')}",
                "net": nh, "mv_ms": args.movetime, "sf_d": args.sf_depth,
            }
            board = pgn_game.board()
            rows = []
            for mv in pgn_game.mainline_moves():
                if board.is_game_over():
                    break
                if (board.turn == chess.WHITE) == bot_white:
                    rc_b_i = rc_eval(rc, board, args.movetime / 1000.0)
                    sf_b_i = sf_eval(sf, board, args.sf_depth)
                    rc_b, sf_b = cp(rc_b_i), cp(sf_b_i)
                    row = {
                        "game": g["id"], "color": color, "ply": board.ply(),
                        "fullmove": board.fullmove_number, "phase": phase_of(board),
                        "uci": mv.uci(), "san": board.san(mv),
                        "rc_top": top_move(rc_b_i), "sf_top": top_move(sf_b_i),
                        "rc_before": rc_b, "sf_before": sf_b, "fen": board.fen(),
                    }
                    row.update(meta)
                    board.push(mv)
                    if board.is_game_over():
                        rc_a = sf_a = terminal_cp(board)
                    else:
                        rc_a_i = rc_eval(rc, board, args.movetime / 1000.0)
                        sf_a_i = sf_eval(sf, board, args.sf_depth)
                        rc_a, sf_a = cp(rc_a_i), cp(sf_a_i)
                    if None in (rc_b, sf_b, rc_a, sf_a):
                        continue
                    row.update({
                        "rc_after": rc_a, "sf_after": sf_a,
                        "div": (rc_b - sf_b) * sign,
                        "rc_drop": (rc_b - rc_a) * sign,
                        "sf_drop": (sf_b - sf_a) * sign,
                        "missed": ((sf_b - sf_a) * sign >= 150) and ((rc_b - rc_a) * sign < 60),
                    })
                    rows.append(row)
                else:
                    board.push(mv)
            all_rows.extend(rows)
            if rows:
                # same contested filter as bot_report (decisive |eval|>=1000 excluded)
                cr = [r for r in rows if abs(r["rc_before"]) < 1000 and abs(r["sf_before"]) < 1000]
                divs = [r["div"] for r in cr]
                bl = [r for r in cr if r["sf_drop"] >= 150]
                missed = [r for r in bl if r["missed"]]
                print(f"  [{gi}/{len(losses)}] {g['id']} {g.get('speed', '?')} {color} "
                      f"moves={len(rows)} contested={len(cr)} "
                      f"mean_div={statistics.mean(divs) if divs else 0:+.0f} "
                      f"blunders={len(bl)} missed={len(missed)}", flush=True)
    finally:
        rc.quit()
        sf.quit()

    # merge into master (replace rows of re-analysed ids)
    new_ids = {r["game"] for r in all_rows}
    kept = [r for r in existing if r["game"] not in new_ids]
    master.parent.mkdir(parents=True, exist_ok=True)
    with open(master, "w", encoding="utf-8") as f:
        for r in kept + all_rows:
            f.write(json.dumps(r) + "\n")

    if args.json_out:
        Path(args.json_out).write_text("".join(json.dumps(r) + "\n" for r in all_rows), encoding="utf-8")

    if not args.no_report:
        rows_all = bot_report.load_master(master)
        bot_report.build(rows_all, args.report)
        print(f"master {master}: {len(rows_all)} rows / {len({r['game'] for r in rows_all})} games; report {args.report}")


if __name__ == "__main__":
    main()
