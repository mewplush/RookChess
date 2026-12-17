"""Diagnose RookChessBot lost lichess games: its readings vs Stockfish.

For each lost game in the newest games_*.ndjson snapshot (tools/bot_games.py),
at every position where the bot is to move:
  - RookChess (champion folder) eval @--movetime (Threads as configured)
  - Stockfish 16 eval @--sf-depth
and the same pair again right after the bot's actual move.

Derived per move (all from the BOT's perspective):
  div      = rc_before - sf_before   (>0: engine more optimistic than SF)
  sf_drop  = sf_before - sf_after    (SF: how much the played move lost)
  rc_drop  = rc_before - rc_after    (engine: how much it saw the move cost)
  missed   = sf_drop >= 150 and rc_drop < 60   (SF blunder the engine did not see)

Writes: JSONL of all analysed moves + a markdown report with per-game table,
phase aggregates, top blind spots and top missed blunders.

Usage: bot_analyze.py [--max-games 8] [--movetime 150] [--threads 3]
                      [--sf-depth 13] [--snapshot PATH] [--json-out PATH]
"""
import argparse
import ctypes
import hashlib
import io
import json
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path

import chess
import chess.engine
import chess.pgn

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ENGINE = ROOT / "engines" / "camp_t9b_endpoint" / "rookchess.exe"
DEFAULT_SF = Path(r"D:\training_data_nnue\stockfish-windows-x86-64.exe")
GAMEDIR = Path(r"D:\nnue-data\bot_games")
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


def fmt_ts(ms):
    if not ms:
        return "?"
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).strftime("%m-%d %H:%M")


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
    ap.add_argument("--json-out", default=None)
    ap.add_argument("--report", default=None)
    ap.add_argument("--low-priority", action="store_true", help="run below normal priority (children inherit)")
    args = ap.parse_args()

    if args.low_priority and sys.platform == "win32":
        try:
            ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
        except Exception as e:  # noqa: BLE001
            print("could not lower priority:", e)

    snap = Path(args.snapshot) if args.snapshot else latest_snapshot()
    games = [json.loads(ln) for ln in snap.read_text(encoding="utf-8").splitlines() if ln.strip()]
    losses = []
    for g in games:
        if g.get("variant", "standard") != "standard" or not g.get("moves"):
            continue
        if g.get("status") in ("noStart", "aborted", "created"):
            continue
        if g.get("initialFen") and g["initialFen"] != chess.STARTING_FEN:
            continue
        res, color = bot_result(g, args.bot)
        if res == "L":
            losses.append((g, color))
    losses.sort(key=lambda t: t[0].get("createdAt", 0), reverse=True)
    losses = losses[: args.max_games]
    print(f"snapshot {snap.name}: {len(games)} games, analysing {len(losses)} losses, "
          f"engine {args.engine} @{args.movetime}ms T{args.threads} vs SF depth {args.sf_depth}", flush=True)
    if not losses:
        print("no lost games in snapshot.")
        return

    rc = chess.engine.SimpleEngine.popen_uci(args.engine, timeout=None)
    rc.configure({"Threads": args.threads, "Hash": 512, "Move Overhead": 0})
    sf = chess.engine.SimpleEngine.popen_uci(args.sf, timeout=None)
    sf.configure({"Threads": 1, "Hash": 64})

    all_rows = []
    per_game = []
    try:
        for gi, (g, color) in enumerate(losses, 1):
            bot_white = color == "white"
            sign = 1 if bot_white else -1
            pgn_game = chess.pgn.read_game(io.StringIO(g["pgn"]))
            if pgn_game is None:
                print(f"  [{gi}/{len(losses)}] {g['id']} PGN parse failed; skipped", flush=True)
                continue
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
                divs = [r["div"] for r in rows]
                bl = [r for r in rows if r["sf_drop"] >= 150]
                missed = [r for r in bl if r["missed"]]
                per_game.append({
                    "id": g["id"], "ts": g.get("createdAt", 0), "speed": g.get("speed", "?"),
                    "clock": g.get("clock"), "color": color, "moves": len(rows),
                    "mean_div": statistics.mean(divs), "opt": sum(d >= 100 for d in divs),
                    "pess": sum(d <= -100 for d in divs), "blunders": len(bl), "missed": len(missed),
                })
                print(f"  [{gi}/{len(losses)}] {g['id']} {g.get('speed', '?')} {color} "
                      f"moves={len(rows)} mean_div={per_game[-1]['mean_div']:+.0f} "
                      f"blunders={len(bl)} missed={len(missed)}", flush=True)
    finally:
        rc.quit()
        sf.quit()

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    json_out = Path(args.json_out) if args.json_out else GAMEDIR / f"analysis_{stamp}.jsonl"
    json_out.write_text("".join(json.dumps(r) + "\n" for r in all_rows), encoding="utf-8")

    # ---------- report ----------
    L = []
    L.append("# RookChessBot lost games - engine readings vs Stockfish")
    L.append("")
    L.append(f"- snapshot: `{snap.name}`  |  analyses: {stamp} UTC")
    L.append(f"- engine: `{args.engine}` (net `{net_hash(args.engine)}`) @{args.movetime} ms, Threads {args.threads}")
    L.append(f"- reference: Stockfish 16 @depth {args.sf_depth}, Threads 1")
    L.append("- all differences are from the **bot's perspective**: `div = rc - sf` (>0 = engine more optimistic than SF); "
             "`sf_drop`/`rc_drop` = loss in cp across the played move.")
    L.append("")
    L.append("## Per game")
    L.append("")
    L.append("| game | date UTC | speed | TC | bot color | bot moves | mean div | opt>=100 | pess<=-100 | SF blunders | missed |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for p in per_game:
        clk = p["clock"] or {}
        tc = f"{clk.get('initial', '?')}+{clk.get('increment', '?')}"
        L.append(f"| {p['id']} | {fmt_ts(p['ts'])} | {p['speed']} | {tc} | {p['color']} | {p['moves']} | "
                 f"{p['mean_div']:+.0f} | {p['opt']} | {p['pess']} | {p['blunders']} | {p['missed']} |")

    L.append("")
    L.append("## Aggregates by phase")
    L.append("")
    L.append("| phase | moves | mean div | median |div| | opt>=100 | pess<=-100 | SF blunders (>=150) | engine saw (>=100) | missed (<60) |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for ph in ("opening", "middlegame", "endgame"):
        rr = [r for r in all_rows if r["phase"] == ph]
        if not rr:
            continue
        bl = [r for r in rr if r["sf_drop"] >= 150]
        L.append(f"| {ph} | {len(rr)} | {statistics.mean(r['div'] for r in rr):+.0f} | "
                 f"{statistics.median(abs(r['div']) for r in rr):.0f} | "
                 f"{sum(r['div'] >= 100 for r in rr)} | {sum(r['div'] <= -100 for r in rr)} | "
                 f"{len(bl)} | {sum(r['rc_drop'] >= 100 for r in bl)} | {sum(r['missed'] for r in bl)} |")
    if all_rows:
        bl = [r for r in all_rows if r["sf_drop"] >= 150]
        L.append("")
        L.append(f"**Overall:** {len(all_rows)} bot moves, mean div {statistics.mean(r['div'] for r in all_rows):+.0f} cp, "
                 f"mean |div| {statistics.mean(abs(r['div']) for r in all_rows):.0f} cp; "
                 f"{len(bl)} SF-blunders (>=150 cp), engine saw {sum(r['rc_drop'] >= 100 for r in bl)}, "
                 f"missed {sum(r['missed'] for r in bl)}.")

    def rowline(r):
        return (f"| {r['game']} | {r['fullmove']}. {r['san']} | {r['phase']} | {r['div']:+.0f} | "
                f"{r['rc_before']:+d} | {r['sf_before']:+d} | {r['sf_drop']:+.0f} | {r['rc_drop']:+.0f} | "
                f"`{r['rc_top'] or '-'}` / `{r['sf_top'] or '-'}` | `{r['fen']}` |")

    L.append("")
    L.append("## Top blind spots - engine more optimistic than SF about the bot's position")
    L.append("")
    L.append("| game | move | phase | div | rc | sf | sf_drop | rc_drop | rc_top / sf_top | fen |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for r in sorted(all_rows, key=lambda r: -r["div"])[:12]:
        L.append(rowline(r))

    L.append("")
    L.append("## Top missed blunders - SF says the played move lost >=150 cp, engine's own eval saw <60 cp")
    L.append("")
    L.append("| game | move | phase | div | rc | sf | sf_drop | rc_drop | rc_top / sf_top | fen |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for r in sorted((r for r in all_rows if r["missed"]), key=lambda r: -r["sf_drop"])[:12]:
        L.append(rowline(r))

    report = Path(args.report) if args.report else REPORT_DIR / "bot_loss_report.md"
    report.write_text("\n".join(L) + "\n", encoding="utf-8")
    latest_copy = REPORT_DIR / f"bot_loss_report_{stamp}.md"
    if report.resolve() != latest_copy.resolve():
        latest_copy.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"wrote {json_out} ({len(all_rows)} rows) and {report}")


if __name__ == "__main__":
    main()
